# 15. Multi-User & Concurrent Agent Scaling on Hybrid Clusters & eGPU Solutions

Combining heterogeneous hardware—such as **NVIDIA DGX Spark (Prefill) + Apple Mac Studio (Decode)** via EXO 1.0 P/D disaggregation, or **external GPUs (eGPUs)** over Thunderbolt 4/5 and OCuLink—changes multi-agent concurrency in two opposing ways: it **eliminates prefill head-of-line blocking** for active decode lanes, while introducing **cross-link KV saturation** and **VRAM capacity ceilings**.

---

## 1. How Hybrid P/D Eliminates Prefill Head-of-Line Blocking

In a homogeneous single-node deployment (Section 5), if Agent A submits a 64K-token repository diff while Agents B, C, and D are actively streaming responses, Agent A's compute-bound prefill pass monopolizes the GPU—stalling decode for all three other agents for ~11–21 seconds. **Prefill/Decode (P/D) disaggregation** isolates those workloads onto separate machines:

![How Hybrid P/D Eliminates Prefill Head-of-Line Blocking](assets/images/image39.jpg)

1. **Zero Decode Freeze on the Mac Studio:** The DGX Spark absorbs Agent A's 64K prompt at **5,000–7,000 tok/s** (~9–11 s) while the Mac Studio keeps streaming tokens to Agents B, C, and D at full memory bandwidth (**~140–156 tok/s per agent** on 96GB M5 Ultra).
2. **The 10GbE KV Bridge Saturation Point (Qwen4-35B-A3B):** A single 10GbE link (~1.2 GB/s) handles 1–2 concurrent 32K Qwen4 KV handoffs cleanly inside the prefill window. However, if **4 agents simultaneously finish 32K–64K prefills** (~12–25 GB combined KV cache), 10GbE saturates for **~10–21 seconds**—creating a network tail queue unless the Mac Studio is upgraded with a Thunderbolt-to-25GbE NIC (~3.0 GB/s).
3. **Why DeepSeek-V4.1-Flash-1214 Never Saturates 10GbE:** At **890 bytes/token** (FP4 CSA2 KV), even **8 concurrent 128K-token DeepSeek prefills** total **<1 GB** of KV state—crossing 10GbE in **<0.8 seconds**. Its blocker under concurrency is software, not Ethernet: no turnkey runtime currently bridges DeepSeek's CUDA and Metal CSA2 KV formats.

---

## 2. Mixed Platform & eGPU Concurrency Matrix (1 to 4+ Agents)

![Mixed Platform & eGPU Concurrency Matrix (1 to 4+ Agents)](assets/images/image40.jpg)

| Mixed / eGPU Configuration & Model | Bottleneck & KV Link | 1 Agent | 2 Concurrent Agents | 4 Concurrent Agents | 5+ Agents & 240K Context Limit |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Tier A1: 1× DGX Spark + 1× 64GB M5 Max** (`Qwen4-35B-A3B`, ~\$10.7K) | 10GbE KV bridge; **~20 GB Studio KV** | **~242 tok/s** (Zero stall; ~6 s 32K TTFT) | **~280 tok/s** (~140 / agent) | **~315 tok/s** (~79 / agent @ 16K) | **Capacity-capped on decode node:** Prefill isolation works well for 1–4 short lanes, but 64GB M5 Max still caps deep context at **1× 240K lane**. |
| **Tier A2: 1× DGX Spark + 1× 96GB M5 Ultra** (`Qwen4-35B-A3B`, ~\$12.4K) | 10GbE / 25GbE KV bridge; **~50+ GB Studio KV** | **~335 tok/s** (Zero stall; ~6 s 32K TTFT) | **~425 tok/s** (~213 / agent) | **~492 tok/s** (~123 / agent) | **Best mixed Qwen4 team setup:** Holds **2–3× 240K lanes** while Spark absorbs heavy cold prompts; add 25GbE if 4+ agents burst 64K prompts together. |
| **Tier B1/B2: 2× Sparks + 1× 512GB or 2× 256GB Ultra** (`DeepSeek-V4.1`, ~\$35.5K–\$36.2K) | 10GbE (<0.8 s @ 8× 128K); **Experimental CUDA↔Metal** | **57–152 tok/s** | **~100–190 tok/s** (~50–95 / agent) | **~160–240 tok/s** (~40–60 / agent) | **Impractical vs. homogeneous:** Holds 8+ 240K lanes easily, but lacks turnkey CSA2 bridge and costs ~\$14K more than **2× 256GB M5 Ultra (\$21.6K)**. |
| **Linux OCuLink eGPU (RTX 5090 32GB) + Mac Studio P/D** (`Qwen4-35B-A3B`) | OCuLink (7.5 GB/s) + 10GbE; **32GB eGPU wall** | **~242–335 tok/s** (~8.7K–14K/s prefill) | **~280–425 tok/s** (~140–213 / agent) | **~315–492 tok/s** *(prefill-queued past 32GB)* | **Requires Linux/Win host:** macOS lacks OCuLink/CUDA. 32GB VRAM caps batched prefill at ~3–4 short 16K lanes or 1× 128K lane. |
| **Standalone Linux OCuLink eGPU (RTX 5090 32GB)** (`Qwen4-35B-A3B`, no Mac) | PCIe 4.0 ×4 (~7.5 GB/s); **~11 GB free VRAM** | **~270–300 tok/s** (~270–300 / agent) | **~310–340 tok/s** (~155–170 / agent) | **~340–380 tok/s** (~85–95 / agent @ 16K) | **Hard VRAM cliff:** 18.5 GiB EXL3 weights leave ~11 GB for KV; 240K contexts spill across OCuLink and collapse throughput. |
| **macOS TB4 / TB5 eGPU (RTX 5090 / 3090 Direct to Mac)** (`Qwen4` or `DeepSeek`) | TB4 (4 GB/s) / TB5 (6.5 GB/s); **No CUDA / TinyGPU only** | ❌ **Blocked** (`Qwen4` P/D) / **~2–8 tok/s** (`DeepSeek`) | ❌ **Unusable** | ❌ **Unusable** (<1–2 tok/s) | **Fails across all transports:** Neither TB4, TB5, nor OCuLink enables multi-agent eGPU acceleration on macOS. |

---

## 3. Practical Concurrency Recommendations for Mixed & eGPU Setups

* **When Mixed Spark + Mac Studio Makes Sense:** If you already own **1× DGX Spark** and **1× 96GB M5 Ultra Mac Studio**, running **EXO 1.0 P/D disaggregation** for **Qwen4-35B-A3B** gives a 2–4 agent team the best of both worlds—1.2 TB/s decode velocity with zero prefill head-of-line stalls. Upgrade the Mac Studio side to **25GbE** if 4+ agents regularly submit 64K+ cold prompts simultaneously.
* **When to Avoid Mixed Hardware:** Do not buy a hybrid Spark + Studio cluster from scratch for **DeepSeek-V4.1-Flash-1214**, and do not buy an **eGPU enclosure** expecting multi-agent scaling on macOS. For dedicated DeepSeek multi-agent serving, **2× 256GB M5 Ultra (\$21,598)** or **4× DGX Sparks (~\$23.4K–\$27.8K)** are faster, cheaper, and require zero custom cross-vendor KV bridging; if you already own mixed boxes, dedicate the secondary machine to **RAG indexing, embeddings, and reranking**.
