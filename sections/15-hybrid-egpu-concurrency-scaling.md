# 15. Multi-User & Concurrent Agent Scaling on Hybrid Clusters & eGPU Solutions

Combining heterogeneous hardware—such as **NVIDIA DGX Spark (Prefill) + Apple Mac Studio (Decode)** via EXO 1.0 P/D disaggregation, or **external GPUs (eGPUs)** over Thunderbolt 4/5 and OCuLink—changes multi-agent concurrency in two opposing ways: it **eliminates prefill head-of-line blocking** for active decode lanes, while introducing **Ethernet KV bridge saturation** and **VRAM capacity ceilings**.

---

## 1. Hybrid P/D & eGPU Concurrency on Qwen4-35B-A3B (1 to 5 Agents)

In a homogeneous single-node Mac deployment (Section 5), if Agent A submits a 64K-token repository diff while Agents B, C, and D are actively streaming responses, Agent A's compute-bound prefill pass stalls active decode for ~11–21 seconds. **Prefill/Decode (P/D) disaggregation** isolates cold prompts onto the DGX Spark (~6,000 tok/s prefill) while keeping the Mac Studio's 614–1,228.8 GB/s memory bus 100% dedicated to decode:

![Hybrid P/D & eGPU Concurrency Scaling: Qwen4-35B-A3B (Under 64K Prefill Spikes)](assets/images/image40.jpg)

| Mixed / eGPU Configuration (`Qwen4-35B-A3B`) | Bottleneck & KV Link | Prefill Rate (64K TTFT) | 1 Agent | 2 Agents | 3 Agents | 4 Agents | 5 Agents & Concurrency Limit |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Linux OCuLink RTX PRO 6000 (96GB)** (~\$16.2K, 600W open dock) | PCIe 4.0 ×4 (~7.5 GB/s); **~75 GB free VRAM** | **~13,500 tok/s** (~4.7 s) | **~335 tok/s** (335 / agent) | **~440 tok/s** (220 / agent) | **~530 tok/s** (177 / agent) | **~590 tok/s** (148 / agent) | **~620 tok/s** (124 / agent) — **Fastest single-GPU eGPU:** 1,792 GB/s GDDR7 + 96 GB VRAM handles 4–5 parallel 200K+ lanes, but costs more than **2× 96GB M5 Ultras**. |
| **Tier A2: 1× DGX Spark + 1× 96GB M5 Ultra** (~\$12.4K) | 10GbE / 25GbE KV bridge; **~50+ GB Studio KV** | **~6,000 tok/s** (~11 s; zero decode stall) | **~335 tok/s** (335 / agent) | **~425 tok/s** (213 / agent) | **~468 tok/s** (156 / agent) | **~492 tok/s** (123 / agent) | **~512 tok/s** (102 / agent) — **Best mixed Qwen4 team setup:** Sustains ~45% higher per-agent speed than a standalone M5 Ultra during 64K cold-prompt bursts. |
| **Linux TB5/OCuLink RTX PRO 5000 (48GB)** (~\$7.9K, 300W) | TB5 (6.5 GB/s) / OCuLink; **~27 GB free VRAM** | **~9,500 tok/s** (~6.7 s) | **~260 tok/s** (260 / agent) | **~305 tok/s** (153 / agent) | **~338 tok/s** (113 / agent) | **~360 tok/s** (90 / agent) | **~375 tok/s** (75 / agent) — **Cleanest closed-enclosure eGPU:** 300W TDP fits sealed TB4/TB5 docks and clears the 32GB wall up to 200K context. |
| **Linux OCuLink RTX 5090 (32GB)** (~\$3.5K, 575W open dock) | PCIe 4.0 ×4 (~7.5 GB/s); **~11 GB free VRAM** | **~10,500 tok/s** (~6.1 s) | **~285 tok/s** (285 / agent) | **~325 tok/s** (163 / agent) | **~352 tok/s** (117 / agent) | **~365 tok/s** (91 / agent @ 16K) | **~330 tok/s** (66 / agent) — **Hard 32GB VRAM cliff:** Fast at 1–4 short 16K lanes, then spills KV across OCuLink past ~11 GB total KV. |
| **Tier A1: 1× DGX Spark + 1× 64GB M5 Max** (~\$10.7K) | 10GbE KV bridge; **~20 GB Studio KV** | **~6,000 tok/s** (~11 s; zero decode stall) | **~242 tok/s** (242 / agent) | **~280 tok/s** (140 / agent) | **~302 tok/s** (101 / agent) | **~315 tok/s** (79 / agent @ 16K) | **~320 tok/s** (64 / agent @ 16K) — **Decode-capacity capped:** Prefill isolation works well for short lanes, but 64GB M5 Max caps deep context at **1× 240K lane**. |
| **Linux TB5/OCuLink RTX A6000 (48GB, Used)** (~\$5.1K, 300W) | TB5 / OCuLink; **~27 GB free VRAM** | **~5,500 tok/s** (~11.6 s) | **~165 tok/s** (165 / agent) | **~195 tok/s** (98 / agent) | **~215 tok/s** (72 / agent) | **~230 tok/s** (58 / agent) | **~240 tok/s** (48 / agent) — **Budget 48GB eGPU:** Pre-owned Ampere cards unlock 200K context for ~\$5.1K, but 768 GB/s bus trails RTX 5090 & M5 Ultra. |
| **macOS TB4 / TB5 eGPU (32–96 GB Direct to Mac)** | TB4 (4 GB/s) / TB5 (6.5 GB/s); **No CUDA / TinyGPU** | ❌ **Blocked** | ❌ **Blocked** | ❌ **Blocked** | ❌ **Blocked** | ❌ **Blocked** | ❌ **Unusable:** macOS lacks CUDA, `ExLlamaV3`, and an MLX KV handoff regardless of VRAM or TB4 vs. TB5. |

---

## 2. Long-Context Scaling (200K–1M Tokens), Ethernet Saturation & Price/Performance

Under multi-agent concurrency at **200K, 400K, and 1M tokens**, a single **10GbE link (~1.2 GB/s)** becomes the secondary bottleneck for **Qwen4-35B-A3B**: if 4 agents simultaneously finish 32K–64K prefills (~12–25 GB combined KV), 10GbE queues for ~10–21 seconds, making a **Thunderbolt-to-25GbE NIC (~3.0 GB/s)** worthwhile on Tier A2. Meanwhile, stepping up to **48 GB–96 GB workstation eGPUs** unlocks **200K–400K context** on Linux, but December 2026 GPU pricing (~\$7.9K–\$16.2K) cuts **Price-to-Performance (`tok/s per $1,000`)** down to **~21–48 tok/s per \$1K**—well below a standalone **96GB M5 Ultra (\$5,499; ~56–63 tok/s per \$1K)**:

![Hybrid P/D Long-Context TTFT (32K–1M) & Price/Performance: Qwen4-35B-A3B](assets/images/image41.jpg)

| Context Tier (`Qwen4-35B-A3B`) | KV Payload & Transfer | `Tier A2: 1× Spark + 96GB Ultra` (\$12.4K, 25GbE) | `RTX PRO 5000 48GB` (~\$7.9K) / `RTX A6000 48GB` (~\$5.1K) | `RTX PRO 6000 96GB` (~\$16.2K) | `RTX 5090 32GB` (~\$3.5K) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **200K Tokens** | ~18 GB KV (~6 s @ 25GbE, pipelined) | ✅ **~35 s TTFT** — ~56 GB free Studio KV holds parallel lanes | ✅ **~24 s** (`PRO 5000`) / **~42 s** (`A6000`) — Tight (~27 GB free VRAM; 1 deep lane) | ✅ **~19 s TTFT** — ~75 GB free VRAM holds 3–4× 200K lanes | ❌ **OOM** (18.5 GiB + 18 GB > 32 GB) |
| **400K Tokens** | ~36 GB KV (~12 s @ 25GbE, pipelined) | ✅ **~70 s TTFT** — ~38 GB free Studio KV holds 1× 400K + short agents | ❌ **OOM** (54.5 GB > 48 GB VRAM) | ✅ **~38 s TTFT** — ~39 GB free VRAM holds 1× 400K + short agents | ❌ **OOM** |
| **1M Tokens** | ~88 GB KV (~30 s @ 25GbE) | ⚠️ **~175 s TTFT** (Requires quantized KV or `128GB Max` / `2× 64GB Max` decode node) | ❌ **OOM** | ❌ **OOM** (~106.5 GB > 96 GB VRAM) | ❌ **OOM** |

---

## 3. Mixed Platform & eGPU Concurrency on DeepSeek-V4.1-Flash-1214 (1 to 8 Agents & 1M Context)

For **DeepSeek-V4.1-Flash-1214**, **890 B/tok** FP4 KV means **8 concurrent 128K prefills** total **<1 GB** (<0.8 s on 10GbE), so Ethernet never saturates. However, comparing **per-user answer speed** and **tok/s per $1,000** against a homogeneous **2× 256GB M5 Ultra (\$21,598)** shows why neither hybrid Spark + Studio pairs nor eGPUs make sense for DeepSeek:

![Mixed Platform & eGPU Concurrency vs. Price/Performance: DeepSeek-V4.1-Flash-1214](assets/images/image42.jpg)

| Mixed / eGPU Config (`DeepSeek-V4.1`) | 200K / 1M Cold TTFT | 1 Agent | 2 Agents | 4 Agents | 8 Agents | Price/Perf & Practicality |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Tier B2: 2× Sparks + 2× 256GB Ultra** (\$35.5K, *Experimental*) | **~66 s / ~265 s** (~3K/s prefill; <0.8 s KV) | **~130 tok/s** (130 / agent) | **~180 tok/s** (90 / agent) | **~230 tok/s** (58 / agent) | **~280 tok/s** (35 / agent) | **~3.7–7.9 tok/s per \$1K** — Matches `2× 256GB Ultra` speed at 2–8 agents, but costs ~\$14K more and lacks a turnkey CUDA↔Metal CSA2 KV bridge. |
| **Tier B1: 2× Sparks + 1× 512GB Ultra** (\$36.2K, *Experimental*) | **~66 s / ~265 s** (~3K/s prefill; <0.8 s KV) | **~68 tok/s** (68 / agent) | **~105 tok/s** (53 / agent) | **~145 tok/s** (36 / agent) | **~185 tok/s** (23 / agent) | **~1.9–5.1 tok/s per \$1K** — Single Ultra SSD-Engram limits decode; **homogeneous `2× 256GB Ultra` (\$21.6K)** delivers ~1.7× better tok/s per \$1K. |
| **Any eGPU (TB4 / TB5 / OCuLink)** (RTX 3090 / 5090 / PRO 6000) | **>1,000 s** (Weight-streaming) | **~2–8 tok/s** (2–8 / agent) | **~4–6 tok/s** (2–3 / agent) | **~3–4 tok/s** (~1 / agent) | **~2 tok/s** (<1 / agent) | **~0.3–1.4 tok/s per \$1K** — Streaming ~140–260 GB over 4–7.5 GB/s cables starves every agent regardless of transport. |

### Practical Summary
* **Use Hybrid P/D (`1× Spark + 1× 96GB M5 Ultra`) for Qwen4-35B-A3B** only if you already own both machines and run 2–4 concurrent coding agents with frequent 64K–400K cold prompts (add a **25GbE** link if 4+ agents burst together).
* **Use Homogeneous Clusters for DeepSeek-V4.1-Flash-1214:** **2× 256GB M5 Ultra (\$21,598)** or **4× DGX Sparks (~\$23.4K–\$27.8K)** beat hybrid pairs on cost, simplicity, and price-to-performance—while eGPUs fail multi-agent DeepSeek concurrency over every transport.
