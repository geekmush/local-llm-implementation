# 14. Multi-User & Concurrent Agent Scaling on Non-Mac Platforms (DGX Spark, AMD Strix Halo & Workstation GPUs)

Section 5 analyzed how **1, 2, 3, and 4+ concurrent users or IDE agents** scale on Apple Silicon. Applying the same continuous-batching framework—**amortized weight reads vs. linear KV cache growth** and **bandwidth walls vs. capacity walls**—to **NVIDIA DGX Spark**, **AMD Strix Halo**, and **discrete workstation GPUs** reveals sharp crossovers between single-agent speed, 240K deep-context capacity, and prefill contention.

---

## 1. Non-Mac Concurrency Scaling on Qwen4-35B-A3B (1 to 4+ Agents)

When serving **Qwen4-35B-A3B** (4-bit / EXL3 4bpw, ~18.5–32 GB weights; ~2.0–3.2 GB KV per 16K–32K lane; ~18–20 GB KV per 240K lane) under continuous batching, non-Mac platforms split into three distinct behavioral profiles:

![Non-Mac Concurrency Scaling: Qwen4-35B-A3B (1 to 4+ Agents)](assets/images/image37.jpg)

| Platform & Memory Tier | Memory Bus & Free KV Headroom | 1 Agent (Single Lane) | 2 Concurrent Agents | 3 Concurrent Agents | 4 Concurrent Agents | 5+ Agents & 240K Context Limit |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1× NVIDIA DGX Spark (128GB)** (GB10, 1 PFLOP FP4) | **273 GB/s** (~80+ GB free KV) | **~85 tok/s** (~85 / agent) | **~108 tok/s** (~54 / agent) | **~128 tok/s** (~43 / agent) | **~145 tok/s** (~36 / agent) | **Bandwidth-bound, capacity-rich:** Holds **4× 240K lanes** with zero KV eviction and crushes prefill stalls (~5K–7K tok/s), but 273 GB/s bus drops per-agent decode below ~30 tok/s at 5+ agents. |
| **1× AMD Strix Halo (128GB)** (Ryzen AI Max+ 395) | **~256 GB/s** (~80+ GB free KV) | **~72 tok/s** (~72 / agent) | **~90 tok/s** (~45 / agent) | **~106 tok/s** (~35 / agent) | **~120 tok/s** (~30 / agent) | **Capacity-rich, prefill-slow:** Holds **4× 240K lanes**, but ~256 GB/s bus and ~1.2K tok/s prefill make 64K+ cold prompts stall other active agents for ~45–55 s. |
| **1× RTX 5090 Workstation (32GB)** (EXL3 4bpw + PHOTON v3) | **1,792 GB/s** (~11 GB free KV) | **~310 tok/s** (~310 / agent) | **~345 tok/s** (~173 / agent) | **~370 tok/s** (~123 / agent) | **~390 tok/s** (~98 / agent @ 16K) | **Hard 32GB VRAM wall:** Fast for 1–4 short 16K agents, but **0× 240K lanes** fit in VRAM (1× 128K lane max before host-RAM KV spill collapses speed). |
| **1× RTX PRO 6000 Blackwell (96GB)** (ECC GDDR7, PCIe 5.0) | **1,792 GB/s** (~74 GB free KV) | **~335 tok/s** (~335 / agent) | **~440 tok/s** (~220 / agent) | **~530 tok/s** (~177 / agent) | **~600 tok/s** (~150 / agent) | **Single-node concurrency champion:** Holds **3–4× 240K lanes** simultaneously while delivering ~150 tok/s per agent and ~10K+ tok/s prefill (~4–6 s for 64K spikes). |

### Key Takeaways for Qwen4-35B-A3B Concurrency
* **DGX Spark vs. Mac Studio (`128GB M5 Max` / `96GB M5 Ultra`):** A single 128GB DGX Spark matches the **128GB M5 Max** on 240K context capacity (4 full lanes) at roughly half the price of a 96GB Ultra (~$5.9K–$6.9K), but its 273 GB/s memory bus yields **~36 tok/s per agent** at 4 concurrent agents versus **~80 tok/s** on 128GB M5 Max and **~123 tok/s** on 96GB M5 Ultra. Where the Spark wins is **prefill isolation**: a 64K cold prompt clears in ~9–12 s on Spark vs. ~21 s on M5 Max.
* **The 32GB Consumer GPU Trap (`RTX 5090`):** Despite 1,792 GB/s GDDR7 bandwidth, 18.5 GiB of EXL3 weights leaves only ~11 GB for KV cache. It is blazing fast for 1–4 short-context (8K–16K) coding agents, yet immediately hits a VRAM wall on 2+ deep-repository (128K–240K) agents.
* **Workstation Dominance (`RTX PRO 6000 96GB`):** Combining 1,792 GB/s bandwidth with ~74 GB of free KV headroom allows a single RTX PRO 6000 (~$10K–$12K) to outperform even the 96GB M5 Ultra across 4 concurrent agents (~150 vs. ~123 tok/s per agent) with half the prefill stall time.

---

## 2. Clustered Non-Mac Concurrency on DeepSeek-V4.1-Flash-1214 (1 to 16 Agents)

Unlike Qwen4-35B-A3B (~18–20 GB KV per 240K lane), **DeepSeek-V4.1-Flash-1214** compresses its global KV cache via CSA2 + FP4 to **890 bytes/token**—just **~0.21 GB per 240K-token agent** (~90× smaller than Qwen4). Consequently, multi-agent scaling on 3–4× Spark or 3–4× RTX PRO 6000 clusters is **never KV-capacity-bound**; it is governed by **MoE expert-routing saturation** (6 of 384 routed experts active per token, approaching dense reads across 8–16 agents) and **cluster interconnect RDMA latency**:

![Clustered DeepSeek-V4.1-Flash-1214 Concurrency (1 to 16 Agents)](assets/images/image38.jpg)

| Non-Mac Cluster Config | Interconnect & KV Headroom | 1 Agent | 2 Concurrent Agents | 4 Concurrent Agents | 8–16 Concurrent Agents | Scaling Bottleneck & Practicality |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **4× AMD Strix Halo** (512GB pooled, 1,024 GB/s) | **USB4 / 10GbE TCP** (No RDMA; ~180+ GB free) | **18–30 tok/s** (~18–30 / agent) | **~24–38 tok/s** (~12–19 / agent) | **~32–48 tok/s** (~8–12 / agent) | **~40–60 tok/s** (~3–7 / agent) | **TCP/IP all-reduce penalty:** Lack of hardware RDMA adds ~5–30 ms of sync latency per layer across 40 layers; only viable for async background batching. |
| **3× NVIDIA DGX Spark** (384GB pooled, 819 GB/s) | **200GbE ConnectX-7 RDMA** (~32K practical ctx) | **38–51 tok/s** (~38–51 / agent) | **~62–75 tok/s** (~31–38 / agent) | **~75–95 tok/s** (~19–24 / agent) | **~95–120 tok/s** (~8–15 / agent) | **Capacity-tight for 1M:** Measured MiaAI-Lab anchor shows 75–85 tok/s aggregate at 2–4 streams; 384 GB leaves modest headroom for long bursts. |
| **4× NVIDIA DGX Spark** (512GB pooled, 1,092 GB/s) | **200GbE ConnectX-7 RDMA** (Verified 1M ctx) | **88–91 tok/s** prose / **187** code | **~150–175 tok/s** (~75–88 / agent) | **~220–270 tok/s** (~55–68 / agent) | **343–514 tok/s** *(measured @ 16 streams; 21–32/agent)* | **Batched throughput winner:** Holds 16+ simultaneous 240K agents (~3.4 GB total KV) while 4,900–8,663 tok/s prefill keeps multi-agent queues moving. |
| **3–4× RTX PRO 6000 Blackwell** (288–384GB VRAM + DDR5) | **PCIe 5.0 ×16** + DDR5 Engram offload | **~150–250 tok/s** *(est.)* | **~260–380 tok/s** (~130–190 / agent) | **~380–520 tok/s** (~95–130 / agent) | **~450–650+ tok/s** (~56–81 / agent @ 8) | **Highest single & team velocity:** MoE weights + KV stay in 5.4–7.2 TB/s GDDR7 while host DDR5 serves Engram lookups; 8K–15K+ tok/s prefill. |

### Crossover Point: `4× DGX Spark` vs. `2× 256GB M5 Ultra` Under Concurrency
* **1–2 Concurrent Agents:** A **2× 256GB M5 Ultra Mac Studio ($21,598)** wins single-stream prose (~110 vs. ~88 tok/s) thanks to its 2.46 TB/s aggregate memory bus.
* **4–16 Concurrent Agents + Heavy Prefill:** **4× DGX Sparks (~$23.4K–$27.8K)** pull ahead whenever multiple coding agents submit simultaneous 50K–200K prompts. With **4,900–8,663 tok/s** cold prefill and **343–514 tok/s** measured 16-stream aggregate output, Blackwell's FP4 tensor cores absorb dense batched MoE reads far more gracefully than Apple Silicon under heavy multi-agent queue pressure.
