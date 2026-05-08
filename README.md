# LLM Inference Engine — Production-Grade Serving System

A ground-up implementation of a production-inspired LLM inference engine in PyTorch. Built to deeply understand *why* systems like vLLM, TGI, and TensorRT-LLM make the architectural decisions they do — by building each optimization from scratch, measuring its isolated impact, and composing them into a full serving stack.

Each optimization layer is implemented incrementally with benchmarks at every checkpoint, creating a quantified understanding of what matters and by how much in LLM inference.

---

## Performance Headline Numbers

| Optimization       | Metric                        | Baseline   | Optimized    | Gain        |
|--------------------|-------------------------------|------------|--------------|-------------|
| KV Cache           | Decode latency (1K tokens)    | —          | 2.22×        | **−55%**    |
| KV Cache           | Self CUDA time                | 121.9 ms   | 65.1 ms      | **−47%**    |
| Batched Inference  | Throughput (bs=512 vs bs=1)   | 155 tok/s  | 18,346 tok/s | **118×**    |
| Paged KV Cache     | VRAM usage (bs=256)           | 28,183 MB  | 3,220 MB     | **8.7×**    |
| Serving Stack      | System throughput (c=64)      | 165 tok/s  | 1,840 tok/s  | **11.1×**   |

**Hardware:** NVIDIA A100 80GB PCIe · GPT-2 124M · fp32 · greedy decoding  
**Test suite:** 122 tests across 15 modules

---

## Why This Exists

Production LLM serving systems are 100K+ line codebases that mix C++, CUDA, and Python across multiple abstraction layers. Reading vLLM's source code shows *what* they do — but not *why* each decision was made or how much each optimization actually contributes.

This project answers those questions by building the inference stack from scratch, one layer at a time:

```
Transformer Forward Pass
        ↓
    KV Cache                 ← eliminate O(n²) recomputation
        ↓
  Batched Inference          ← saturate GPU compute
        ↓
Continuous Batching          ← eliminate idle GPU slots
        ↓
  Paged KV Cache             ← block-level memory management
        ↓
   Async Serving             ← production HTTP serving layer
        ↓
   Load Testing              ← end-to-end benchmarks under concurrency
```

Each layer builds on the previous one. Benchmarks at each checkpoint quantify isolated impact. The result is a complete, working inference server with a deep understanding of every tradeoff baked in.

---

## System Architecture

### Component Stack

```
┌─────────────────────────────────────────────────────────┐
│                     HTTP Layer                          │
│  FastAPI  ·  POST /generate  ·  GET /health             │
│  Semaphore (max_concurrent_requests)  ·  Timeout guard  │
└────────────────────────┬────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────┐
│                   Serving Layer                         │
│  Router (sync / async)  ·  RequestHandler               │
│  Validates prompt → tokenizes → creates Request object  │
└────────────────────────┬────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────┐
│                  Scheduling Layer                       │
│  ContinuousBatchingScheduler                            │
│  RequestQueue (FIFO deque)  ·  Request state machine    │
│  PENDING → RUNNING → FINISHED                           │
│  Fills empty batch slots each decode step               │
└────────────────────────┬────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────┐
│                  Inference Layer                        │
│  InferenceEngine  ·  generator()  ·  greedy_sampler()   │
│  Autoregressive loop: forward → logits → sample → append│
└────────────────────────┬────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────┐
│                    Model Layer                          │
│  nn.Module: forward(input_ids, position_ids,            │
│                     kv_cache, padding_mask)             │
│  ┌──────────────────────────────────────────┐           │
│  │  GPT-2 124M  (current)                   │           │
│  │  Embedding → 12× TransformerBlock → Head │           │
│  └──────────────────────────────────────────┘           │
│  Pluggable: Mistral, Falcon — same interface            │
└────────────────────────┬────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────┐
│                    Cache Layer                          │
│  KVCache (simple)  ·  ContinuousKVCache (per-slot)      │
│  PagedKVCache + BlockTable + MemoryAllocator            │
│  Unified interface: update_cache(layer_idx, k, v)       │
└─────────────────────────────────────────────────────────┘
```

### Request Lifecycle

**Synchronous path:**
```
Client → POST /generate
       → acquire semaphore (503 if at capacity)
       → RequestHandler: tokenize → build Request
       → scheduler.add_request() → scheduler.step()
       → InferenceEngine: forward() → sample() → loop
       → scheduler.complete_request() → free blocks
       → release semaphore
       → JSON response → Client
```

**Async path (continuous batching):**
```
Client → POST /generate
       → enqueue Request → return Future
       ↓
Background generation loop (running continuously):
  scheduler.step()         ← fill batch slots from queue
  engine.generate(batch)   ← batch all active requests together
  scheduler.complete()     ← evict finished, fill vacated slots
       ↓
Future resolved → response returned to waiting client
```

---

## Implementation Deep Dive

### 1. Custom GPT-2 Transformer

Built the full GPT-2 124M forward pass from scratch — embedding layer, 12 transformer blocks (multi-head self-attention + feedforward), causal masking, and a language model head. Weights loaded directly from OpenAI checkpoints with shape validation across all 160 parameters.

The model satisfies a clean interface contract:

```python
class LLM(nn.Module):
    def forward(self,
                input_ids: torch.Tensor,           # [B, T]
                position_ids: torch.Tensor,        # [B, T]
                kv_cache: KVCache | None,
                padding_mask: torch.Tensor | None  # [B, T]
    ) -> torch.Tensor:                             # logits [B, T, vocab_size]
```

This interface is the contract the inference layer depends on — any model (Mistral, Falcon, etc.) plugs in here without touching the layers above.

### 2. KV Cache

**The problem:** Autoregressive generation recomputes attention over the entire sequence at every step. For a sequence of length `n`, this is O(n²) work per token, meaning decode latency grows quadratically with sequence length.

**The fix:** Cache the Key and Value projections from each layer after they're computed. On the next decode step, retrieve cached K/V and append only the new token's K/V — reducing the attention computation to O(n) per step.

**Implementation:** Pre-allocated tensors of shape `(B, n_heads, max_seq_len, head_dim)` per layer. During decode, the cache grows one column at a time.

**Measured impact:** Latency improvement scales with sequence length — as expected:

| Prompt Length | Baseline | KV Cache | Speedup   |
|---------------|----------|----------|-----------|
| 64 tokens     | 0.277s   | 0.277s   | 1.00×     |
| 256 tokens    | 0.396s   | 0.279s   | 1.42×     |
| 512 tokens    | 0.625s   | 0.286s   | **2.19×** |

The kernel dispatch also changes: without KV cache, the dominant kernel is `sgemm` (matrix × matrix). With cache, it shifts to `gemv` (matrix × vector) — a 47% reduction in self CUDA time.

### 3. Batched Inference

**The problem:** At batch size 1, GPU utilization is below 5% — the GPU is almost entirely idle. Compute is not the bottleneck; parallelism is.

**The fix:** Process multiple sequences simultaneously. Batch the forward pass across `B` sequences — the same compute cost, but `B×` the output.

**Measured impact:** This is the single largest optimization in the entire stack by a wide margin:

| Batch Size | Tok/s        | Speedup vs bs=1 | Peak VRAM  |
|------------|--------------|-----------------|------------|
| 1          | 155 tok/s    | 1×              | 643 MB     |
| 8          | 1,138 tok/s  | 7.3×            | 1,399 MB   |
| 128        | 11,368 tok/s | 73.3×           | 14,359 MB  |
| 512        | 18,346 tok/s | **118.3×**      | 55,831 MB  |

118× is not a cherry-picked number — it reflects the fundamental reality that GPU throughput is gated on parallelism, not raw compute.

### 4. Continuous Batching

**The problem:** Static batching waits for all requests in a batch to finish before starting new ones. Since sequences finish at different lengths, the GPU idles waiting for the longest sequence to complete.

**The fix:** Iteration-level scheduling. After each decode step, check for finished sequences, evict them, and immediately fill the vacant slot with the next waiting request. The batch stays full at all times.

**Implementation:** `ContinuousBatchingScheduler` manages a `RequestQueue` (FIFO deque) and per-slot `ContinuousKVCache`. Each request moves through states: `PENDING → RUNNING → FINISHED`. On completion, `reset_slot()` clears the KV cache entry and the slot is reused.

### 5. Paged KV Cache

**The problem:** Static KV cache pre-allocates `max_seq_len` memory per sequence at request start, regardless of actual length. At batch 256, this wastes 28GB — most of it unused reserved memory that prevents other sequences from running.

**The fix:** Manage KV memory in fixed-size blocks (analogous to OS virtual memory pages). Allocate blocks on-demand as sequences grow. A block table maps logical sequence positions to physical block addresses.

```
Logical sequence:  [tok0, tok1, tok2, tok3, tok4, tok5, tok6, tok7]
                    ↕ block table mapping
Physical blocks:   [Block 4: tok0-tok3] [Block 11: tok4-tok7]
```

**Key components:**
- `MemoryAllocator` — maintains a free-list of available blocks, allocates and frees on demand
- `BlockTable` — per-sequence mapping of logical block index → physical block ID
- `PagedKVCache` — block pool tensor `(num_blocks, n_heads, block_size, head_dim)`
- `PagedCacheContext` — adapter that makes paged cache duck-type compatible with simple `KVCache`, requiring zero changes to the model layer

**Measured memory impact:**

| Batch Size | Standard VRAM | Paged VRAM | Savings   |
|------------|---------------|------------|-----------|
| 1          | 643 MB        | 2,681 MB   | —         |
| 16         | 2,263 MB      | 2,712 MB   | —         |
| **32**     | **3,991 MB**  | **2,747 MB** | **1.5×** |
| 64         | 7,447 MB      | 2,814 MB   | **2.6×**  |
| 256        | 28,183 MB     | 3,220 MB   | **8.7×**  |
| 1024       | OOM           | ~3,800 MB  | ∞         |

Paged memory stays nearly flat as batch size grows because it only allocates blocks for tokens that actually exist. Standard allocation grows linearly and OOMs at batch 1024.

**Crossover:** Paged cache has overhead at small batch sizes (block metadata + Python-level scatter/gather). The crossover point is batch ~24–32. Below that, contiguous allocation is more efficient.

### 6. Paged KV Cache vs PagedAttention

This project implements paged *memory management*, not PagedAttention:

|                  | This Project (Paged KV Cache)                           | vLLM (PagedAttention)                                                      |
|------------------|---------------------------------------------------------|----------------------------------------------------------------------------|
| **What**         | Memory management layer — KV stored in fixed blocks     | Fused CUDA attention kernel operating directly on non-contiguous blocks    |
| **Analogy**      | OS virtual memory (page tables)                         | OS virtual memory + hardware TLB                                           |
| **Overhead**     | ~1.4–1.8× throughput cost (Python scatter/gather)       | Zero overhead — fused kernel eliminates the scatter/gather entirely        |
| **Reference**    | OS virtual memory concepts                              | [PagedAttention paper](https://arxiv.org/abs/2309.06180) (Kwon et al.)     |

The gap is the Python gather bottleneck. Production systems close it with a custom Triton/CUDA kernel that computes attention directly on non-contiguous block memory.

### 7. Async Serving Layer

Built on FastAPI with full backpressure and timeout handling:

- **`asyncio.Semaphore`** — hard cap on concurrent requests; returns HTTP 503 when full
- **`asyncio.wait_for`** — per-request timeout; returns HTTP 504 on breach
- **Background generation loop** — runs the continuous batching scheduler continuously, resolving per-request `asyncio.Future` objects on completion
- **`psutil` + `pynvml`** — real-time CPU and GPU utilization tracking exposed via `/health`

**Serving throughput under concurrent load (c=64):**

| Prompt Type | Standard (bs=1) | Paged (batched) | Speedup   |
|-------------|-----------------|-----------------|-----------|
| Short       | 165 tok/s       | 1,840 tok/s     | **11.1×** |
| Medium      | 166 tok/s       | 1,749 tok/s     | **10.5×** |
| Long        | 167 tok/s       | 1,582 tok/s     | **9.5×**  |

**p95 latency under load:**

| Concurrency | Standard p95 | Paged p95 | Improvement |
|:-----------:|:------------:|:---------:|:-----------:|
| 1           | 0.32s        | 0.46s     | 0.7×        |
| 8           | 2.42s        | 0.52s     | **4.7×**    |
| 32          | 9.66s        | 1.10s     | **8.8×**    |
| 64          | 19.37s       | 1.73s     | **11.2×**   |
| 128         | 36.66s       | 3.80s     | **9.6×**    |

Standard serving serializes requests at batch size 1 — throughput flatlines regardless of concurrency. The paged async path maintains sub-2s p95 latency up to 64 concurrent users.

---

## Key Findings

1. **Batching is the dominant optimization by orders of magnitude.** 118× from bs=1 → bs=512. Everything else is secondary. GPU utilization at bs=1 is below 5%; batching saturates it.

2. **KV cache gain is sequence-length-dependent.** At 200 tokens: 1.02×. At 1000 tokens: 2.22×. The optimization only pays off when recomputation cost dominates over memory bandwidth for the new token.

3. **Paged memory only wins above batch ~32.** Below that, block metadata overhead and Python scatter/gather cost more than they save. The crossover is a real architectural consideration, not a footnote.

4. **Python scatter/gather is the paged cache throughput bottleneck.** ~1.4–1.8× throughput overhead vs contiguous allocation. This is the exact gap PagedAttention's fused CUDA kernel was designed to eliminate.

5. **Paged memory is nearly batch-size-invariant.** 2,681 MB at bs=1 → 3,220 MB at bs=256. Standard grows linearly and OOMs at bs=1024. Paged survives.

6. **Long prompts don't significantly hurt paged serving.** 9.5× throughput at long sequences vs 11.1× at short. Vectorized cache block updates scale well with sequence length.

7. **KV cache changes GPU kernel dispatch.** Baseline is `sgemm`-dominated (full Q×K matrix product). With cache, it shifts to `gemv` (query vector × K matrix) — reflecting the fundamental O(n²) → O(n) reduction.

---

## Failure Analysis

| What Broke | Root Cause | Lesson |
|---|---|---|
| Paged cache slower than contiguous at small batch | Block metadata + Python scatter/gather dominates when fragmentation isn't a problem | Measure the crossover point; don't assume paging always wins |
| Standard cache OOM at batch 1024, paged survives | Contiguous pre-allocates `max_seq_len` per sequence; paged allocates on demand | Pre-allocation trades memory for simplicity — only viable at small scale |
| Standard serving throughput flat under all concurrency levels | All requests serialized at bs=1 — no batching in the standard path | Batching is not optional for serving; sequential decode wastes GPU at any concurrency |

---

## Project Structure

```
src/llm_engine/
├── model/
│   ├── GPT2/          # attention.py, block.py, feedforward.py, conv.py, transformer.py
│   └── __init__.py    # load_model() — dispatches by model_family
├── inference/
│   ├── inference_engine.py   # orchestrates forward pass + KV cache
│   ├── generator.py          # autoregressive token generation loop
│   └── sampler.py            # greedy / top-k / top-p sampling
├── cache/
│   ├── kv_cache.py                # simple pre-allocated KV cache
│   ├── continuous_kv_cache.py     # per-slot cache with reset_slot()
│   ├── paged_kv_cache.py          # block pool + scatter/gather
│   ├── memory_allocator.py        # free-list block allocator
│   ├── block_table.py             # logical → physical block mapping
│   └── paged_cache_context.py     # duck-type adapter for model interface
├── scheduler/
│   ├── continuous_batching.py     # iteration-level scheduler
│   ├── batch_scheduler.py         # static batch scheduler
│   ├── request.py                 # Request + state machine
│   └── request_queue.py           # FIFO deque with priority support
├── serving/
│   ├── api_server.py              # FastAPI app, semaphore, timeout
│   ├── router.py                  # sync/async routing + background loop
│   ├── request_handler.py         # tokenize → Request construction
│   └── client.py                  # HTTP client for load testing
├── tokenizer/
│   └── tokenizer.py               # HuggingFace tokenizer wrapper
├── config/
│   └── config_loader.py           # YAML config loader
└── utils/
    ├── weight_loader.py            # OpenAI checkpoint loading + validation
    ├── profiler.py                 # torch.profiler integration
    └── gpu_monitor.py             # pynvml GPU utilization tracking
```

---

## Quick Start

```bash
# Environment setup
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Start the inference server
PYTHONPATH=. python scripts/run_server.py

# Send a generation request
curl -X POST http://127.0.0.1:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "The meaning of life is", "max_tokens": 50}'

# Check server health + GPU utilization
curl http://127.0.0.1:8000/health
```

```bash
# Run all benchmarks
PYTHONPATH=. python benchmarks/latency/latency_benchmark.py
PYTHONPATH=. python benchmarks/throughput/throughput_benchmark.py
PYTHONPATH=. python benchmarks/throughput/batched_kv_cache_benchmark.py
PYTHONPATH=. python benchmarks/throughput/paged_kv_cache_benchmark.py
PYTHONPATH=. python benchmarks/serving/load_test_benchmark.py

# Run test suite (122 tests, 15 files)
PYTHONPATH=src python -m pytest tests/ -v
```

---

## Configuration

Three YAML files under `configs/`:

| File | Key Fields | Purpose |
|------|------------|---------|
| `model_config.yaml` | `model_family`, `model_variant`, `model_dir`, `max_seq_len`, `device`, `dtype` | Which model to load and where |
| `scheduler_config.yaml` | `max_batch_size`, `max_tokens_per_batch`, `scheduling_policy` | Batch size limits, scheduling strategy |
| `server_config.yaml` | `host`, `port`, `timeout`, `max_concurrent_requests` | Uvicorn bind address, concurrency limits |

---

## Adding a New Model

The model layer is fully pluggable. To add a new architecture:

1. Create `src/llm_engine/model/<Family>/transformer.py` implementing the `LLM` interface
2. Update `load_model()` in `src/llm_engine/model/__init__.py` to dispatch on `model_family`
3. Add a `configs/model_config.yaml` variant (e.g. `model_family: "mistral"`)
4. Place weights under `assets/models/<family>/<variant>/`

No changes required to the serving, scheduling, inference, or cache layers.

---

## Roadmap

- **Mistral 7B** — RoPE, grouped-query attention (GQA), RMSNorm, SwiGLU (architecture scaffolding already in place)
- **Speculative decoding** — GPT-2 small as draft model, GPT-2 medium as verifier
- **Prefix caching** — reuse KV blocks across requests sharing a common system prompt
- **Triton FlashAttention + PagedAttention kernels** — close the Python scatter/gather overhead gap
- **Memory-aware admission control** — block budget check before admitting requests to the scheduler

---

## Documentation

| Document | Description |
|----------|-------------|
| [architecture.md](docs/concepts/architecture.md) | Full system architecture — component diagram, data flow, source map |
| [caching.md](docs/concepts/caching.md) | KV cache variants — standard, continuous, paged — with memory comparison |
| [design_decisions.md](docs/concepts/design_decisions.md) | Key design tradeoffs with rationale and production system comparisons |
| [paged_kv_cache.md](docs/concepts/paged_kv_cache.md) | Paged KV cache deep dive — allocator, block table, adapter pattern |
| [scheduling.md](docs/concepts/scheduling.md) | Continuous batching scheduler design |
| [serving_layer.md](docs/concepts/serving_layer.md) | Serving architecture — HTTP → Router → Scheduler → Engine |

Benchmark writeups: [baseline](docs/benchmark/baseline_benchmark.md) · [kv_cache](docs/benchmark/kv_cache_benchmark.md) · [batched](docs/benchmark/batched_kv_cache_benchmark.md) · [continuous_batching](docs/benchmark/continuous_batching_benchmark.md) · [paged_cache](docs/benchmark/paged_kv_cache_benchmark.md) · [load_test](docs/benchmark/load_test_benchmark.md)

---

## Hardware

| | |
|---|---|
| GPU | NVIDIA A100 80GB PCIe |
| Peak TFLOPS (fp32) | 19.5 |
| PyTorch | 2.4.0+cu121 |
| Python | 3.10.18 |

---

## License

MIT — see [LICENSE](LICENSE) for details.
