# 4. Single-Node Generation (Decode) Throughput: Qwen4-35B-A3B (MLX & Splash + DFlash2)

## What Is Apple MLX and How Does It Compare to Standard Runtimes (Ollama / llama.cpp)?

Apple **MLX** is an open-source array and machine learning framework designed by Apple specifically for Apple Silicon's unified memory architecture (and executed via inference engines such as `mlx-lm`, `mlx-vlm`, and `incoai/splash`). Unlike traditional GPU frameworks that assume separate CPU host RAM and discrete GPU VRAM connected over a PCIe bus, MLX builds a lazy, dynamically fused computation graph directly over Apple Silicon's shared physical memory pool—allowing the CPU, GPU, and Neural Engine to read and write the exact same tensor buffers with zero memory copies.

By contrast, standard cross-platform local LLM runtimes—most notably **Ollama** (which wraps `llama.cpp` inside a background Go HTTP daemon and uses the GGUF file format)—are engineered first for broad hardware portability across NVIDIA CUDA, AMD ROCm, Intel, and Apple Metal backends. While Ollama excels at one-command setup and cross-OS compatibility, its generic hardware abstraction layer and discrete-GPU buffer model leave meaningful memory bandwidth on the table on M-series Macs:

![Ollama vs. Native Apple MLX](assets/images/image9.jpg)

| Architectural Dimension | Standard Cross-Platform Runtimes (Ollama / llama.cpp) | Native Apple MLX Framework (mlx-lm / Splash) | Practical Impact on Qwen4-35B-A3B |
| :--- | :--- | :--- | :--- |
| **Memory Model & Data Copies** | Discrete-GPU abstraction (GGUF blocks) with host/device buffer management and daemon serialization overhead. | **Zero-copy unified memory arrays:** Tensors live in contiguous, aligned unified RAM accessed directly via Metal DMA. | Eliminates redundant buffer copies and daemon IPC overhead on every forward pass. |
| **Graph Execution & Kernel Fusion** | Eager operator dispatch using generic cross-platform Metal compute shaders. | **Lazy evaluation & dynamic operator fusion:** Compiles multi-op subgraphs into custom fused Metal kernels. | Reduces memory round-trips across MoE routing, layer norms, and attention projections. |
| **Effective Memory Bus Utilization** | Typically **~55–65%** of theoretical Apple Silicon bus bandwidth during autoregressive decode. | **Typically ~75–85%+** of theoretical bus bandwidth (and higher effective throughput when paired with DFlash2 speculation). | Native MLX extracts **~20–35% higher base decode speed** than Ollama on identical Mac Studio hardware before speculation is even enabled. |
| **Speculative Decoding & MoE Support** | Basic draft-model speculation; slower adoption of custom per-layer n-gram tables and fused MoE kernels. | First-class support for **MXFP4 / 4-bit MLX** quants, SSD n-gram offloading (`--ple-memory`), and **Splash + DFlash2** 8-token parallel verification. | Unlocks the **240–305+ tok/s** decode speeds on M5 Max that make deep reasoning traces practical. |
| **Primary Strength** | Turnkey cross-platform packaging (Linux, Windows, macOS) and simple CLI/REST model management. | Maximum Apple Silicon hardware saturation, lowest token latency, and native Thunderbolt 5 RDMA clustering (Exo). | Use Ollama for quick cross-platform prototyping; use **MLX / Splash** for dedicated Apple Silicon production inference. |

## Overview Of How Qwen4-35B-A3B Is Impacted By MLX & Splash + DFlash2

Standard MLX executes inference sequentially: for every single token generated, the hardware must perform a complete memory-bandwidth-bound forward pass across active MoE expert weights and per-layer n-gram tables. In contrast, **Splash + DFlash2** fundamentally decouples candidate drafting from verification. By combining custom fused Metal kernels tailored for zero-copy Apple Silicon unified memory with a lightweight 8-token speculative drafter, Splash verifies entire token candidates in parallel forward passes, dramatically cutting down the total number of memory transfers required per output token.

![Splash + DFlash2 Unified Memory Pipeline](assets/images/image4.jpg)

This architectural shift translates directly into real-world developer responsiveness. In typical local coding and reasoning workflows (such as within OpenCode), Qwen4-35B-A3B frequently produces dense reasoning chains requiring 3,000–6,000 thinking tokens before emitting final code. Under standard sequential MLX decoding, this produces a noticeable 35–45 second blocking delay; running Splash + DFlash2 collapses that latency to an interactive 12–20 second burst as accepted tokens are verified in parallel batches.

![Standard MLX vs. Splash + DFlash2 Developer Workflow](assets/images/image3.jpg)

## Key Variables Governing Decode Throughput

To translate that architecture into concrete token generation speeds (tok/s) for **Qwen4-35B-A3B** (4-bit MLX / MXFP4 weights, ~30–32 GB total with the ~11.5–12.8 GB per-layer n-gram table), two hardware and runtime variables govern the math across Apple Silicon tiers:

1. **Memory Residency & SSD Streaming:** Qwen4-35B-A3B activates ~3.8B parameters per token (~2.2–2.5 GB of active weight reads per forward pass at 4-bit), plus per-layer n-gram lookups. On **32GB**, you must stream both the n-gram table and experts/KV cache aggressively (`--ple-memory auto` / `--expert-memory`), whereas **64GB+** holds the entire model and n-gram table resident in unified memory (`--ple-memory off --expert-memory off`).
2. **Engine Overhead & Speculation:**
   - **Standard MLX (`mlx-lm` / `mlx-vlm`):** Single-token decode without DFlash2 speculation, bound almost linearly by memory bandwidth (typically achieving ~70–80% effective bus utilization).
   - **Splash (`incoai/splash` 1.7.6+ with DFlash2):** Pairs custom Metal kernels with the **DFlash2** 8-token speculative drafter, yielding roughly **1.6× to 2.2×** higher effective decode throughput depending on prompt predictability (code/structured text hits the top of the range; open-ended prose sits lower).

## Estimated & Benchmarked Qwen4-35B-A3B Decode Throughput (4-bit MLX, Short Context)

Effective decode throughput across the table below hinges on the interplay between those two factors: available memory bus bandwidth (scaling from 170 GB/s on base silicon up to 1.2 TB/s on M5 Ultra) and unified memory capacity to keep the ~11.5–12.8 GB n-gram lookup table pinned in RAM rather than suffering severe PCIe SSD paging penalties during parallel verification sweeps.

*Note: Ranges below reflect single-lane autoregressive token generation (decode) throughput at short-to-moderate context (under 8K tokens), strictly measuring speed after prefill (TTFT) completes.*

| Tier & Hardware | Memory Bus | Memory Residency Mode | Standard MLX (mlx-lm / mlx-vlm) | Splash + DFlash2 (auto / default) | Splash + DFlash2 (`--verify-rows all` / code burst) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **32GB — Mac mini (M6)** (12-core CPU / 12-core GPU) | **170 GB/s** | **Tight / SSD-Streamed** (~19–21 GB resident + SSD n-gram paging; macOS swap pressure) | ~32 – 42 tok/s | ~55 – 75 tok/s | ~70 – 85 tok/s |
| **64GB — Mac mini (M5 Pro)** (18-core CPU / 20-core GPU) | **307 GB/s** | **Full Resident** (~32 GB weights + n-gram in RAM; ~20 GB left for KV/OS) | ~75 – 90 tok/s | **~145 – 165 tok/s** *(measured ~161–165 tok/s resident; ~145–155 tok/s w/ SSD n-grams)* | ~175 – 200 tok/s |
| **64GB — Mac Studio (M5 Max)** (18-core CPU / 40-core GPU) | **614 GB/s** | **Full Resident** (~32 GB weights + n-gram in RAM; ~20 GB left for KV/OS) | **~135 – 155 tok/s** *(measured ~141 tok/s)* | **~220 – 250 tok/s** *(measured ~242 tok/s)* | **~275 – 305 tok/s** *(measured ~305 tok/s)* |
| **96GB — Mac Studio (M5 Ultra)** (30-core or 36-core CPU / 64-core or 80-core GPU) | **1.2 TB/s (1,228.8 GB/s)** | **Full Resident + Huge KV** (~32 GB resident; ~50+ GB available for 256K+ context) | **~195 – 220 tok/s** *(measured ~204 tok/s)* | ~310 – 360 tok/s | ~380 – 430 tok/s |
| **128GB — Mac Studio (M5 Max)** (18-core CPU / 40-core GPU) | **614 GB/s** | **Full Resident + Multi-Lane KV** (~48–56 GB typical; holds four 240K lanes) | **~140 – 160 tok/s** *(measured ~152–178 tok/s)* | **~225 – 255 tok/s** *(measured ~242 tok/s)* | **~280 – 310 tok/s** *(measured ~305 tok/s)* |

## How the Numbers Scale & Practical Takeaways

- **Why 32GB M6 hits a wall:** Even though 170 GB/s theoretically supports ~50 tok/s of raw active-parameter reads, a 32GB Mac only exposes ~21–24 GB of wired GPU memory by default. Because Qwen4-35B-A3B is ~30–32 GB on disk, the M6 must continuously stream the ~11.5 GB n-gram table (and potentially cold expert shards) over the PCIe SSD bus on every token, shaving ~25–35% off theoretical bus speed.
- **The 64GB M5 Max Studio inflection point:** Moving from the 64GB M5 Pro Mac mini (307 GB/s) to the 64GB M5 Max Mac Studio (614 GB/s) jumps Splash + DFlash2 speed from **~161 tok/s** to **~242–305 tok/s**. At ~250+ tok/s, Qwen4's heavy `xhigh` reasoning traces (which often burn 3,000–6,000 thinking tokens before emitting code) finish in **12–20 seconds** instead of 35–45 seconds.
- **64GB vs. 128GB on the M5 Max Studio:** Both tiers share the exact same **614 GB/s** memory bus and **40-core GPU**, so single-turn generation speed is identical (~242–305 tok/s). Paying for 128GB does not make single-request decode faster—it buys headroom to keep the n-gram table pinned in RAM (`--ple-memory off`, worth ~15–18% over SSD streaming) while simultaneously holding multiple 128K–256K context sessions in OpenCode without KV cache eviction.
- **96GB M5 Ultra vs. 128GB M5 Max:** On the 96GB M5 Ultra, doubling the bus to **1.2 TB/s** pushes Splash + DFlash2 well past **310–400 tok/s** for single requests while still leaving ~50+ GB of RAM free after pinning the entire model and n-gram table—making it strictly faster than the 128GB M5 Max for Qwen4-35B-A3B unless you run four simultaneous 240K-token context lanes or want to load an 8-bit (MXFP8 / oQ8) quant (~40–45 GB) alongside large context caches.
- **Deep-Context Scaling (240K Tokens):** At deep context lengths around **240K tokens**, KV cache reads reduce effective Splash + DFlash2 throughput by roughly **35–45%**—dropping the M5 Max from ~242–305 tok/s down to **~157–168 tok/s**, and the M5 Ultra from ~340–400 tok/s down to **~220–250 tok/s**.

## Quick-Start: Launching Splash + DFlash2 for OpenCode & Local Agents

The `incoai/splash` inference server exposes a local OpenAI-compatible HTTP endpoint that tools like OpenCode can connect to directly (e.g., at `http://127.0.0.1:8080/v1`).

**For 64GB+ Macs (Full-Resident Weights & N-Gram Table):**

```bash
splash serve mlx-community/Qwen4-35B-A3B-4bit \
  --ple-memory off --expert-memory off \
  --speculative-drafter dflash2 --host 127.0.0.1 --port 8080
```

**For 32GB M6 Mac mini (SSD-Streamed N-Gram Table):**

```bash
splash serve mlx-community/Qwen4-35B-A3B-4bit \
  --ple-memory auto --expert-memory auto \
  --speculative-drafter dflash2 --host 127.0.0.1 --port 8080
```

Adding `--verify-rows all` maximizes burst throughput on structured code generation.

![Deep-Context <8K vs. 240K Throughput Impact](assets/images/image21.jpg)
