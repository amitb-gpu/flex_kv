# FlexKV: Adaptive Multi-Precision PagedAttention Engine

[![PyTorch](https://img.shields.io/badge/PyTorch-2.x_Nightly-EE4C2C?logo=pytorch)](https://pytorch.org/)
[![Triton](https://img.shields.io/badge/Triton-Custom_Kernels-000000?logo=nvidia)](https://github.com/triton-lang/triton)
[![CUDA](https://img.shields.io/badge/CUDA-12.8%2B%20%2F%20sm__120-76B900?logo=nvidia)](https://developer.nvidia.com/cuda-toolkit)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**FlexKV** is a lightweight LLM inference memory engine for long-context decoding. It combines **paged KV-cache allocation**, **dynamic block-level precision tiering**, **fused Triton attention kernels**, and **prefix-aware block reuse** to make better use of limited GPU memory.

The core idea is simple: **precision is a runtime property of each KV block, not a single dtype choice for the entire cache**. Recent and policy-selected blocks remain in BF16/FP16, while older historical blocks can be demoted to FP8 and read directly by the decode kernel without first materializing the full cache back into BF16.

> **Current RTX 5090 microbenchmark:** at 4K and 8K context, FlexKV's mixed BF16+FP8 decode throughput is within approximately **0.2%** of the BF16-only paged path in the reported measurements.

---

## 💥 The Problem: The KV-Cache Memory Wall

Autoregressive decoding reuses Key and Value tensors for all previously processed tokens. At long context lengths, that KV cache becomes a first-order GPU-memory constraint.

Three problems compound as serving load grows:

1. **KV memory scales with context and concurrency.** Large models at tens of thousands of tokens can consume many gigabytes of KV memory per active request, depending on model architecture and KV-head configuration.
2. **Contiguous allocation is a poor fit for dynamic workloads.** Requests arrive with different context lengths, generate for different durations, and terminate unpredictably. Reserving large contiguous regions wastes capacity and makes allocation increasingly fragile.
3. **Uniform quantization forces a cache-wide trade-off.** Storing every KV block in FP8 or INT4 reduces memory consumption, but it also removes the option to retain selected recent or otherwise important blocks at higher precision.

FlexKV targets the third problem without giving up the benefits of paged allocation.

---

## ⚡ Architecture

FlexKV implements a **dual-tier dynamic KV-cache architecture**:

```text
                      +-----------------------+
                      | Sequence Token Stream |
                      +-----------------------+
                                  |
                +-----------------+-----------------+
                |                                   |
                v                                   v
     +-----------------------+           +-----------------------+
     |    Hot Tier (BF16)    |           |    Cold Tier (FP8)    |
     | Recent / Kept Blocks  |           |  Historical Blocks    |
     +-----------------------+           +-----------------------+
                |                                   |
                +-----------------+-----------------+
                                  |
                                  v
                  +-------------------------------+
                  | Logical-to-Physical Page Table|
                  +-------------------------------+
                                  |
                                  v
                  +-------------------------------+
                  | Fused Triton Decode Kernel    |
                  | - Online Softmax              |
                  | - Inline FP8 Dequantization   |
                  +-------------------------------+
```

### Core Architecture Principles

- **Paged Memory Virtualization**  
  GPU KV memory is divided into fixed-size physical blocks (for example, 16 tokens per block). Logical sequence blocks map to non-contiguous physical pages, eliminating external fragmentation **within the managed KV block pool**.

- **Asymmetric Multi-Precision Tiering**  
  - **Hot Pool — BF16/FP16:** recent or policy-selected blocks remain at higher precision.
  - **Cold Pool — FP8 (`e4m3fn`):** historical blocks can be demoted to FP8 with per-head/per-block scale factors. A demoted BF16 payload requires roughly half the storage bytes in FP8 before scale and metadata overhead.

- **Runtime Block Demotion**  
  Precision can change as a sequence grows. Older blocks move from the hot tier to the cold tier instead of forcing the entire active sequence to use one KV-cache dtype.

- **Fused Mixed-Tier Decode**  
  The Triton decode path reads paged KV blocks and performs FP8 dequantization inline during attention, avoiding a full-cache BF16 materialization pass in global memory.

- **Radix Tree Prefix Caching**  
  Hierarchical prompt-block hashing enables physical block reuse across requests with shared prefixes, reducing redundant prefill work for repeated system prompts and multi-turn agent workflows.

---

## 🔎 What FlexKV Does Differently

Paged allocation, KV quantization, and prefix caching are individually established serving techniques. FlexKV focuses on their **runtime composition**:

1. **BF16 and FP8 blocks can coexist inside the same active sequence.**
2. **Block precision changes dynamically as the sequence evolves.**
3. **The decode path consumes the mixed-precision paged cache directly.**
4. **Prefix reuse operates at the physical-block layer rather than requiring a separate full-cache copy.**

The intended result is a cache that spends higher-precision bytes selectively instead of applying one precision policy uniformly to every token.

### Block Lifecycle

```text
ALLOCATE
   |
   v
HOT / BF16
   |
   |  block ages beyond hot-window policy
   v
QUANTIZE / DEMOTE
   |
   v
COLD / FP8
   |
   +----> reusable through prefix cache
   |
   +----> released when no longer referenced
```

---

## 📊 Performance Benchmarks — NVIDIA GeForce RTX 5090

Current measurements cover single-token decode iterations at batch size 16, with 128-dimensional heads.

| Context Length | Mode | Latency (ms) | Throughput (tok/s) | Peak VRAM (MB) |
| ---: | --- | ---: | ---: | ---: |
| **1,024** | Naive PyTorch Unpaged | 0.10 | 159,391.2 | 162.1 |
| **1,024** | Paged (BF16 Only) | 0.13 | 126,456.4 | 160.3 |
| **1,024** | **FlexKV (BF16 + FP8)** | **0.13** | **127,071.2** | **224.4** |
| **4,096** | Naive PyTorch Unpaged | 0.35 | 45,516.1 | 552.1 |
| **4,096** | Paged (BF16 Only) | 0.49 | 32,752.8 | 544.3 |
| **4,096** | **FlexKV (BF16 + FP8)** | **0.49** | **32,784.5** | **800.8** |
| **8,192** | Naive PyTorch Unpaged | 0.68 | 23,509.9 | 1,072.1 |
| **8,192** | Paged (BF16 Only) | 0.97 | 16,506.2 | 1,056.3 |
| **8,192** | **FlexKV (BF16 + FP8)** | **0.97** | **16,474.0** | **1,569.3** |

### What These Numbers Show

- At **4K context**, FlexKV throughput is effectively identical to the BF16-only paged path in the reported measurement.
- At **8K context**, FlexKV remains within approximately **0.2%** of BF16-only paged throughput.
- The current microbenchmark therefore suggests that inline mixed-tier handling does **not introduce a material decode-throughput penalty** at these tested context lengths.

### Important Memory-Measurement Note

The ~50% figure associated with BF16 → FP8 refers to the **storage size of demoted KV payload data**, not to the end-to-end process peak shown above.

FlexKV's architecture maintains separate pre-allocated hot and cold pools, so the current **Peak VRAM** column is not a direct fixed-budget capacity measurement. In fact, the reported FlexKV peak is higher than the BF16-only paged baseline in this microbenchmark.

A stronger capacity benchmark should measure, at a fixed GPU-memory budget:

- maximum resident KV tokens,
- maximum simultaneous 16K / 32K / 64K sequences,
- effective KV bytes per resident token,
- scheduler utilization and block-tail waste,
- P50/P95 inter-token latency under continuous batching.

That benchmark is the direct test of FlexKV's memory-capacity advantage.

---

## 🌟 Key Features

| Feature | Description | Benefit |
| --- | --- | --- |
| **Virtual Paged Allocator** | Non-contiguous block allocation with logical-to-physical translation through `BlockTable`. | Removes external fragmentation inside the managed KV block pool. |
| **Dynamic Tier Demotion** | Scheduler moves eligible historical blocks from the hot BF16 pool to the cold FP8 pool. | Increases storage density for demoted historical KV data. |
| **Fused Triton Decode** | Inline FP8 dequantization during online-softmax attention. | Avoids full-cache BF16 re-materialization in global memory. |
| **Radix Tree Prefix Caching** | Hierarchical prompt-block hashing and reuse across requests. | Avoids redundant prefill work for shared prefixes. |
| **Blackwell Ready** | Tested on **NVIDIA GeForce RTX 5090 (`sm_120`)**; architecture also targets Hopper (`sm_90`). | Supports CUDA 12.8+ / PyTorch Nightly development environments. |

---

## 🎯 Ideal Use Cases

FlexKV is aimed at workloads where KV memory capacity or bandwidth constrains serving:

1. **Long-Context RAG & Document QA**  
   Workloads with 16K–128K+ contexts where older blocks are candidates for lower-precision storage while recent blocks remain at higher precision.

2. **Multi-Turn Agentic Workflows**  
   Repeated system prompts and growing conversation histories that can benefit from both prefix reuse and historical-block demotion.

3. **Memory-Constrained GPU Serving**  
   Medium-to-large model serving on 16 GB–32 GB GPUs such as RTX 4090 / RTX 5090 / L4-class hardware, where KV capacity can limit concurrency.

---

## 🛠️ Installation & Setup

### Prerequisites

- **OS:** Linux (Ubuntu 22.04 / 24.04 / 26.04 or WSL2)
- **GPU:** NVIDIA Ampere (`sm_80`), Ada Lovelace (`sm_89`), Hopper (`sm_90`), or Blackwell (`sm_120`)
- **Python:** `>= 3.11`
- **CUDA Toolkit:** `>= 12.4`  
  CUDA 12.8+ is recommended for Blackwell / RTX 5090 development.

### Quick Setup

1. **Clone the repository**

   ```bash
   git clone https://github.com/amitb-gpu/flex_kv.git
   cd flex_kv
   ```

2. **Create a Conda environment**

   ```bash
   conda create -n flexkv python=3.11 -y
   conda activate flexkv
   ```

3. **Install PyTorch and dependencies**

   For CUDA 12.8+ / Blackwell RTX 5090:

   ```bash
   pip install --pre torch \
     --index-url https://download.pytorch.org/whl/nightly/cu128 \
     --force-reinstall

   pip install triton pytest
   ```

   For standard CUDA 12.4 environments:

   ```bash
   pip install torch \
     --index-url https://download.pytorch.org/whl/cu124

   pip install triton pytest
   ```

4. **Install FlexKV in editable mode**

   ```bash
   pip install -e .
   ```

---

## 🚀 Quickstart & Benchmarks

Run the end-to-end continuous batching demo:

```bash
python scripts/run_demo.py
```

Run the throughput and VRAM benchmark suite:

```bash
python benchmarks/benchmark_throughput.py
```

---

## 💻 Code Usage Example

```python
import torch

from flex_kv.memory.block_allocator import BlockAllocator
from flex_kv.memory.kv_pool import KVPool
from flex_kv.engine.sequence import Sequence
from flex_kv.engine.scheduler import Scheduler
from flex_kv.kernels.paged_attention import paged_attention_decode

# 1. Initialize dual-tier physical allocators
block_size = 16
hot_allocator = BlockAllocator(num_blocks=64, block_size=block_size)
cold_allocator = BlockAllocator(num_blocks=64, block_size=block_size)

# 2. Allocate the GPU KV memory pools
kv_pool = KVPool(
    num_hot_blocks=64,
    num_cold_blocks=64,
    num_kv_heads=16,
    head_dim=128,
    block_size=block_size,
    device="cuda",
)

# 3. Keep the newest two blocks hot; older eligible blocks can be demoted
scheduler = Scheduler(
    hot_allocator=hot_allocator,
    cold_allocator=cold_allocator,
    kv_pool=kv_pool,
    max_hot_blocks_per_seq=2,
)

# 4. Queue a request
seq = Sequence(
    seq_id=0,
    prompt_token_ids=list(range(128)),
    max_tokens=32,
)
scheduler.add_sequence(seq)

active_batch, _ = scheduler.schedule()

query = torch.randn(
    (1, 16, 128),
    dtype=torch.float16,
    device="cuda",
)
block_table = torch.tensor(
    [seq.logical_block_table],
    dtype=torch.int32,
    device="cuda",
)
seq_lens = torch.tensor(
    [seq.total_tokens],
    dtype=torch.int32,
    device="cuda",
)

# 5. Execute the paged attention path
output = paged_attention_decode(
    query=query,
    k_cache=kv_pool.hot_k_cache,
    v_cache=kv_pool.hot_v_cache,
    block_tables=block_table,
    seq_lens=seq_lens,
)
```

---

## 🧪 Testing & Validation

FlexKV includes unit tests covering:

- physical block allocation and page mapping,
- FP8 block quantization,
- sequence scheduling and tier transitions,
- Radix Tree prefix-cache behavior,
- Triton-kernel numerical correctness against PyTorch reference attention.

Run the complete test suite:

```bash
pytest tests/
```

### Validation Scope

The current README reports **systems/kernel microbenchmarks**. Model-level long-context quality and fixed-VRAM concurrency are separate validation questions and should be measured explicitly rather than inferred from datatype size alone.

High-value next validation targets include:

- BF16 vs uniform FP8 vs FlexKV long-context retrieval quality,
- numerical error / cosine similarity against the BF16 reference path,
- hot-window-size ablations,
- fixed-memory maximum-concurrency tests,
- bursty allocation/free stress tests for fragmentation behavior.

---

## 📂 Directory Layout

```text
flex_kv/
├── src/
│   └── flex_kv/
│       ├── memory/
│       │   ├── block_allocator.py   # Physical block allocator and ref counting
│       │   ├── kv_pool.py           # Pre-allocated Hot (BF16) / Cold (FP8) pools
│       │   └── radix_tree.py        # Prompt-prefix Radix Tree
│       ├── kernels/
│       │   ├── triton_paged_attn.py # Fused Triton PagedAttention kernel
│       │   └── paged_attention.py   # Python launcher API
│       ├── engine/
│       │   ├── sequence.py          # Sequence metadata / logical page mapping
│       │   └── scheduler.py         # Continuous batching / tier demotion
│       └── utils/
├── benchmarks/                      # Performance and memory benchmarks
├── scripts/
│   └── run_demo.py                  # End-to-end demo
├── tests/                           # Numerical and behavioral tests
├── pyproject.toml
└── README.md
```

---

## 🗺️ Roadmap

- [ ] **Fixed-VRAM Capacity Benchmark** — quantify maximum resident tokens and concurrent long-context sequences.
- [ ] **Long-Context Quality Evaluation** — compare BF16, uniform FP8, and FlexKV across retrieval/reasoning workloads.
- [ ] **Hot-Window Ablation** — measure accuracy, capacity, and latency as the number of retained BF16 blocks changes.
- [ ] **Fragmentation Stress Benchmark** — exercise bursty request lengths and random completion order.
- [ ] **INT4 Block-Wise Quantization** — add a sub-byte cold-storage tier.
- [ ] **Speculative Decoding Support** — integrate draft-model token proposals with the paged scheduler.

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).
