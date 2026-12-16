# 14. Multi-User & Concurrent Agent Scaling on Non-Mac Platforms (DGX Spark, AMD Strix Halo & Workstation GPUs)

Section 5 established two core concurrency laws on Apple Silicon: (1) **Amortized weight reads vs. linear KV cache growth**, and (2) **MoE expert-routing saturation + speculative-decoding batching falloff** at 4+ concurrent agents. Applying that same methodology to **NVIDIA DGX Spark**, **AMD Strix Halo**, and **discrete workstation GPUs**—across both **1–16 concurrent agents** and **200K–1M ultra-long context windows**—shows where narrow unified-memory buses plateau and where high-bandwidth GDDR7 or pooled RDMA clusters pull ahead.

---

## 1. Non-Mac Concurrency Scaling on Qwen4-35B-A3B (1 to 5 Agents)

On **Qwen4-35B-A3B** (~18.5–32 GB weights; ~2.0–3.2 GB KV per 16K–32K lane; ~18–20 GB KV per 240K lane), platforms with narrower memory buses (**DGX Spark at 273 GB/s** and **AMD Strix Halo at ~256 GB/s**) behave just like Section 5's **64GB Mac mini M5 Pro (307 GB/s)**: as concurrency climbs to 3–5 agents, different agents activate different routed experts on every step while speculative decoding (`DFlash2` / `MTP`) loses batching efficiency. Aggregate throughput plateaus past 3 agents, and **per-user answer speed** drops sharply (~1/N):

![Non-Mac Concurrency Scaling: Qwen4-35B-A3B (1 to 5 Agents)](assets/images/image37.jpg)

| Platform & Memory Tier | Memory Bus & Free KV | Prefill Rate (64K TTFT) | 1 Agent | 2 Agents | 3 Agents | 4 Agents | 5 Agents & Scaling Bottleneck |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1× NVIDIA DGX Spark (128GB)** (GB10, 1 PFLOP FP4) | **273 GB/s** (~80+ GB free KV) | **~6,000 tok/s** (~11 s) | **~85 tok/s** (85 / agent) | **~98 tok/s** (49 / agent) | **~106 tok/s** (35 / agent) | **~110 tok/s** (28 / agent) | **~108 tok/s** (22 / agent) — **Bandwidth-bound, capacity-rich:** Holds **4× 240K lanes** with zero KV eviction and crushes prefill stalls, but 273 GB/s bus + fading speculative decode cap aggregate output past 3 agents. |
| **1× AMD Strix Halo (128GB)** (Ryzen AI Max+ 395) | **~256 GB/s** (~80+ GB free KV) | **~1,200 tok/s** (~53 s) | **~72 tok/s** (72 / agent) | **~82 tok/s** (41 / agent) | **~88 tok/s** (29 / agent) | **~91 tok/s** (23 / agent) | **~89 tok/s** (18 / agent) — **Capacity-rich, prefill-slow:** Holds **4× 240K lanes**, but ~256 GB/s bus drops per-agent speed below 20 tok/s at 5 agents while 64K cold prompts stall active lanes for ~53 s. |
| **1× RTX 5090 Workstation (32GB)** (EXL3 4bpw + PHOTON v3) | **1,792 GB/s** (~11 GB free KV) | **~11,500 tok/s** (~5.5 s) | **~310 tok/s** (310 / agent) | **~345 tok/s** (173 / agent) | **~368 tok/s** (123 / agent) | **~382 tok/s** (96 / agent @ 16K) | **~375 tok/s** (75 / agent @ 16K) — **Hard 32GB VRAM wall:** Fast for 1–4 short 16K agents, but **0× 240K lanes** fit in VRAM (1× 128K lane max before host-RAM KV spill collapses speed). |
| **1× RTX PRO 6000 Blackwell (96GB)** (ECC GDDR7, PCIe 5.0) | **1,792 GB/s** (~74 GB free KV) | **~11,000 tok/s** (~5.8 s) | **~335 tok/s** (335 / agent) | **~440 tok/s** (220 / agent) | **~530 tok/s** (177 / agent) | **~590 tok/s** (148 / agent) | **~620 tok/s** (124 / agent) — **Single-node concurrency champion:** Holds **3–4× 240K lanes** simultaneously at ~124–148 tok/s per agent with sub-6 s prefill spikes. |

---

## 2. Long-Context Scaling (200K, 400K & 1M Tokens) & Price/Performance on Qwen4-35B-A3B

Mirroring Section 8's ultra-long-context analysis on Mac, **Qwen4-35B-A3B's** linear KV growth (~18 GB at 200K, ~36 GB at 400K, ~85–90 GB at 1M) creates an immediate split between **prefill speed** and **decode cost efficiency**:

![Non-Mac Long-Context Prefill TTFT (32K–1M) & Price/Performance: Qwen4-35B-A3B](assets/images/image38.jpg)

| Context Tier | Qwen4 KV Footprint | `1× RTX 5090 32GB` (~$3.5K) | `1× RTX PRO 6000 96GB` (~$11K) | `1× DGX Spark 128GB` (~$6.5K) | `1× AMD Strix Halo 128GB` (~$3K) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **200K Tokens** | ~18 GB | ❌ **OOM** (18.5 GiB weights + 18 GB KV > 32 GB VRAM) | ✅ **~19 s TTFT** (~56 GB KV free; holds 3× 200K lanes) | ✅ **~34 s TTFT** (~62 GB KV free; holds 4× 200K lanes, ~85 tok/s 1-user) | ✅ **~165 s TTFT** (~62 GB KV free; slow 1.2K tok/s prefill) |
| **400K Tokens** | ~36 GB | ❌ **OOM** | ✅ **~38 s TTFT** (~38 GB KV free; holds 2× 400K lanes) | ✅ **~68 s TTFT** (~44 GB KV free; holds 2× 400K lanes) | ⚠️ **~330+ s TTFT** (resident, but >5 min cold wait) |
| **1M Tokens** | ~85–90 GB | ❌ **OOM** | ❌ **OOM** (18.5 GiB + ~88 GB KV > 96 GB VRAM unless quantized KV) | ✅ **~170 s TTFT** (Only single-node non-Mac box that holds full 1M resident) | ⚠️ **~830+ s TTFT** (~14 min cold wait; ~25–30 tok/s w/ KV pressure) |

* **Prefill vs. Answer Speed Trade-off:** `1× RTX 5090` leads short-context price/performance (**~89–109 tok/s per $1K** at 16K), but fails past 128K. `1× DGX Spark` is the **only single-node non-Mac system** capable of a resident **1M-token Qwen4 session (~170 s cold TTFT)**, though its 273 GB/s bus yields just **~13–17 tok/s per $1K** in decode—roughly one-fifth the decode cost efficiency of a `$5,499` **96GB M5 Ultra Mac Studio (~62–93 tok/s per $1K)**.

---

## 3. Clustered Non-Mac Concurrency on DeepSeek-V4.1-Flash-1214 (1 to 16 Agents & 1M Context)

Because **DeepSeek-V4.1-Flash-1214** compresses its global KV cache to **890 bytes/token** (**~0.21 GB per 240K lane**, **<1 GB at 1M tokens**), 3–4× Spark and 3–4× RTX PRO 6000 clusters are **never KV-capacity-bound**—even at **16 concurrent 240K agents** (~3.4 GB total KV). Instead, per-user speed drops ~1/N while **non-speculative FP4 tensor batching** lifts aggregate output across 8–16 streams:

![Clustered DeepSeek-V4.1-Flash-1214 Concurrency & Price/Performance (1 to 16 Agents)](assets/images/image39.jpg)

| Non-Mac Cluster Config | Interconnect & 1M Ctx Status | Prefill Rate (200K / 1M TTFT) | 1 Agent | 2 Agents | 4 Agents | 8 Agents | 16 Agents & Bottleneck |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **4× AMD Strix Halo** (512GB pooled, 1,024 GB/s) | **USB4 / 10GbE TCP** (1M fits; high latency) | **~800 tok/s** (~250 s / ~1,250 s) | **~24 tok/s** (24 / agent) | **~31 tok/s** (16 / agent) | **~40 tok/s** (9 / agent) | **~48 tok/s** (5 / agent) | **~52 tok/s** (3 / agent) — **TCP/IP all-reduce wall:** 5–30 ms sync penalty per layer across 40 layers cripples interactive concurrency. |
| **3× NVIDIA DGX Spark** (384GB pooled, 819 GB/s) | **200GbE ConnectX-7 RDMA** (~256K max; tight at 1M) | **~2,000 tok/s** (~100 s @ 200K; tight @ 1M) | **~45 tok/s** (45 / agent) | **~68 tok/s** (34 / agent) | **~85 tok/s** (21 / agent) | **~105 tok/s** (12 / agent) | **~115 tok/s** (7 / agent) — **Measured MiaAI-Lab anchor:** 75–85 tok/s aggregate at 2–4 streams; 384 GB limits ultra-long headroom. |
| **4× NVIDIA DGX Spark** (512GB pooled, 1,092 GB/s) | **200GbE ConnectX-7 RDMA** (**Verified 1M ctx**) | **4,900–8,663 tok/s** (~30 s / ~145 s) | **88–91** prose / **187** code | **~156 tok/s** (78 / agent) | **~232 tok/s** (58 / agent) | **~336 tok/s** (42 / agent) | **343–514 tok/s** *(measured @ 16 streams; 21–32 / agent)* — **Batch & prefill crossover:** Matches `2× 256GB M5 Ultra` (~16.9 vs. ~15.3 tok/s/$K) at 16 agents. |
| **3–4× RTX PRO 6000 Blackwell** (288–384GB + DDR5) | **PCIe 5.0 ×16** + DDR5 Engram (**1M ctx**) | **~11,500 tok/s** (~17 s / ~87 s) | **~200 tok/s** (200 / agent) | **~320 tok/s** (160 / agent) | **~450 tok/s** (112 / agent) | **~560 tok/s** (70 / agent) | **~680 tok/s** (42 / agent) — **Fastest overall:** MoE + KV stay in 5.4–7.2 TB/s GDDR7 while DDR5 serves Engram lookups. |
