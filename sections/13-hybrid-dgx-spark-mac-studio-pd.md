# 13. Hybrid Disaggregated Clusters: Combining NVIDIA DGX Spark (Prefill) + Apple Mac Studio (Decode)

Sections 6–12 evaluate homogeneous Apple Silicon clusters and standalone non-Mac servers. A third architectural pattern—**Prefill/Decode (P/D) Disaggregation**—combines **one or more NVIDIA DGX Sparks** for compute-bound prompt ingestion (prefill) with **one or more Apple Mac Studios** for memory-bandwidth-bound token generation (decode), bridged over standard Ethernet.

**Bottom Line:** Hybrid P/D disaggregation (pioneered by **EXO 1.0**) works well today for **Qwen4-35B-A3B** using **1× DGX Spark + 1× Mac Studio** (~$10.7K–$12.4K). For **DeepSeek-V4.1-Flash-1214**, weight-residency math forces at least **2× DGX Sparks (256 GB pooled) + 1× 512GB M5 Ultra (or 2× 256GB M5 Ultra)** (~$33.3K–$36.2K), and no turnkey runtime currently bridges DeepSeek-V4.1-Flash-1214's custom CSA2 FP4 KV cache between CUDA and Apple Metal—making homogeneous 2× 256GB M5 Ultra or 4× DGX Spark clusters more practical unless you already own mixed hardware.

---

## Network Topology & Physical Server Sizing

In a heterogeneous P/D cluster, each platform uses its native high-speed fabric internally while communicating across vendors over Ethernet:

![Hybrid DGX Spark + Mac Studio Prefill/Decode Disaggregation Architecture](assets/images/image34.jpg)

1. **Intra-Spark Fabric (200GbE ConnectX-7 RDMA):** When using 2+ DGX Sparks for prefill, link them directly with passive **QSFP112 DAC cables** (200 Gbps / ~25 GB/s per link, zero switch required).
2. **Intra-Studio Fabric (Thunderbolt 5 RDMA):** When using 2+ Mac Studios for decode, link them directly via **Thunderbolt 5** cables (80/120 Gbps / ~10 GB/s) with `rdma_ctl enable` active under Exo.
3. **Cross-Platform KV Bridge (10GbE / 25GbE Ethernet):** Every Mac Studio includes built-in **10Gb Ethernet (RJ45)**. Connect the Mac Studio(s) and DGX Spark(s) through a **10GbE switch** (~1.2 GB/s sustained; using a USB-C/QSFP-to-10GbE adapter on the Spark if its ConnectX-7 ports are occupied) or upgrade the Mac Studio side with a Thunderbolt-to-25GbE NIC (~3.0 GB/s) for ultra-long Qwen4 contexts.
   * **Layer-by-Layer Pipelining:** Rather than waiting for the entire prompt to finish prefilling before sending the KV cache, EXO streams Layer $L$'s KV tensors over 10GbE while the Spark computes Layer $L+1$, hiding most network transfer latency behind prefill compute.
   * **Why DeepSeek-V4.1-Flash-1214 Transfers Instantly:** Because CSA2 + FP4 KV compresses DeepSeek's global cache to **890 bytes/token** (<1 GB at 1M tokens), even a full 1M-token KV handoff crosses **10GbE in <0.9 seconds** (versus ~75 seconds for Qwen4-35B-A3B's ~88 GB 1M-token KV cache).

### Physical Footprint, Power & Rack Sizing

| Hybrid Cluster Tier | Hardware Bill of Materials | Combined Memory | Desk / Rack Footprint | Typical Wall Power |
| :--- | :--- | :--- | :--- | :--- |
| **Tier A: Qwen4-35B-A3B Hybrid** | **1× DGX Spark (128GB)** + **1× Mac Studio (64GB M5 Max or 96GB M5 Ultra)** + 10GbE Switch | 192–224 GB total (separate pools) | Two compact desktop cubes (Spark: 150×150×50.5 mm; Studio: 197×197×95 mm) | **~180–260 W** combined |
| **Tier B1: DeepSeek Hybrid (Single Ultra)** | **2× DGX Spark (256GB pooled)** + **1× 512GB M5 Ultra Mac Studio** + 10GbE Switch | 256 GB Prefill + 512 GB Decode | Fits on a single **2U rack shelf** or 24" desk corner | **~320–450 W** combined |
| **Tier B2: DeepSeek Hybrid (Dual Ultra)** | **2× DGX Spark (256GB pooled)** + **2× 256GB M5 Ultra Mac Studio** + 10GbE Switch | 256 GB Prefill + 512 GB Decode | Fits across a **2U–3U shelf** with whisper-quiet acoustics | **~400–550 W** combined |

---

## Performance Estimates: Qwen4-35B-A3B vs. DeepSeek-V4.1-Flash-1214

### 1. Running Qwen4-35B-A3B on Tier A (`1× DGX Spark + 1× Mac Studio`)

Because Qwen4-35B-A3B (~32 GB 4-bit) fits comfortably inside both a single 128GB DGX Spark and a 64GB+ Mac Studio, P/D disaggregation pairs Blackwell's ~1 PFLOP FP4 tensor cores with Apple Silicon's 614–1,228.8 GB/s memory bus:

* **Prefill & Cold TTFT (on DGX Spark):** ~**5,000–7,000 tok/s** prompt ingestion (~5–6 s cold TTFT at 32K tokens; ~20–25 s at 128K tokens)—roughly **~2× faster** than a 64GB M5 Max alone.
* **10GbE KV Handoff Overhead:** At 32K tokens (~3.2 GB KV), pipelined 10GbE transfer overlaps cleanly inside the ~5–6 s prefill window (~0.5–1.0 s tail latency). At 128K–200K tokens (~12–18 GB KV), 10GbE (~1.2 GB/s) adds ~4–8 s of trailing transfer unless upgraded to 25GbE.
* **Decode Throughput (on Mac Studio via Splash + DFlash2):** **242–305 tok/s** on 64GB M5 Max or **310–400+ tok/s** on 96GB M5 Ultra—yielding ~2× faster end-to-end turn completion on heavy cold-prompt coding tasks.

### 2. Running DeepSeek-V4.1-Flash-1214 on Tier B (`2× DGX Sparks + 1–2× Mac Studio`)

A single 128GB DGX Spark cannot hold DeepSeek-V4.1-Flash-1214's ~140–160 GB 20-layer Causal Encoder, so **2× DGX Sparks (256 GB pooled)** are the minimum prefill front-end, paired with a **512GB M5 Ultra** (or **2× 256GB M5 Ultra**) decode back-end:

* **Prefill & Cold TTFT (on 2× DGX Sparks):** ~**2,500–3,500 tok/s** (~10–13 s cold TTFT at 32K tokens; ~38–50 s at 128K tokens).
* **10GbE KV Handoff Overhead:** **<0.1 s at 32K** and **<0.9 s at 1M tokens** (890 B/tok FP4 KV), making 10GbE completely non-bottlenecking.
* **Decode Throughput (on Mac Studio):** **57–79 tok/s** on 1× 512GB M5 Ultra (SSD Engram) or **~110–152 tok/s** on 2× 256GB M5 Ultra (Full-Resident).

| Hybrid Setup & Model | Est. Total Cost | Prefill Rate (Spark) | KV Transfer (10GbE, 128K Ctx) | Cold TTFT (32K / 128K) | Decode Speed (Mac Studio) | Software & Practicality Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1× Spark + 1× 64GB M5 Max** (`Qwen4-35B-A3B`) | ~\$10,749 | ~5,000–7,000 tok/s | ~10 s (pipelined; ~3–5 s tail) | **~6 s / ~25 s** | **242–305 tok/s** | **Viable (EXO 1.0 P/D)**; ideal if you already own both boxes. |
| **1× Spark + 1× 96GB M5 Ultra** (`Qwen4-35B-A3B`) | ~\$12,449 | ~5,000–7,000 tok/s | ~10 s (pipelined; ~3–5 s tail) | **~6 s / ~25 s** | **310–400+ tok/s** | **Viable (EXO 1.0 P/D)**; fastest single-stream Qwen4 hybrid. |
| **2× Sparks + 1× 512GB M5 Ultra** (`DeepSeek-V4.1-Flash-1214`) | ~\$36,199 | ~2,500–3,500 tok/s | **<0.15 s** (890 B/tok) | **~11 s / ~42 s** | **57–79 tok/s** | **Experimental / Custom:** No turnkey CUDA↔Metal CSA2 FP4 KV bridge yet. |
| **2× Sparks + 2× 256GB M5 Ultra** (`DeepSeek-V4.1-Flash-1214`) | ~\$35,498 | ~2,500–3,500 tok/s | **<0.15 s** (890 B/tok) | **~11 s / ~42 s** | **~110–152 tok/s** | **Experimental / Custom:** Homogeneous 2× 256GB Ultra (\$21.6K) or 4× Spark (~\$27.8K) is simpler and cheaper. |

![Hybrid P/D Throughput vs. Cost: Prefill & Decode Comparison](assets/images/image35.jpg)

## Can an External GPU (eGPU) Replace a DGX Spark for Prefill Duties?

A natural follow-up is whether an external GPU—ranging from consumer cards like an **RTX 5090 (32 GB)** to high-VRAM workstation GPUs (**48 GB–96 GB**)—can serve as the prefill front-end for a Mac Studio instead of a DGX Spark, and whether faster transports (**Thunderbolt 4** vs. **Thunderbolt 5** vs. **OCuLink**) change the outcome.

![External GPU (eGPU) Prefill Reality Check: TB4 vs. TB5 vs. OCuLink](assets/images/image36.jpg)

| Transport Interface | Real-World Payload Bandwidth | macOS Support | Effect on DeepSeek-V4.1-Flash-1214 Prefill | Effect on Qwen4-35B-A3B Prefill |
| :--- | :--- | :--- | :--- | :--- |
| **Thunderbolt 4 / USB4** (PCIe 3.0 ×4) | **~3.5–4.0 GB/s** | Native | ❌ Fails (~140–160 GB encoder spills over cable; <100–200 tok/s) | Fits in 32–96 GB (0 weight spill); ~0.9 s KV transfer @ 32K |
| **Thunderbolt 5** (PCIe 4.0 ×4) | **~5.5–6.5 GB/s** | Native | ❌ Fails (~140–160 GB encoder spills over cable; <150–250 tok/s) | Fits in 32–96 GB (0 weight spill); ~0.5 s KV transfer @ 32K |
| **OCuLink** (PCIe 4.0 ×4 native) | **~7.0–7.5 GB/s** | **None** (Linux/Win only) | ❌ Fails (even 96GB RTX PRO 6000 spills 140–160 GB encoder) | Fits in 32–96 GB; ~0.4 s KV transfer (if hosted on Linux) |

### High-VRAM (>32 GB) eGPU Options & December 2026 Pricing

Stepping up from 32 GB to **48 GB–96 GB workstation GPUs** eliminates the 32 GB KV-cache cliff on Qwen4-35B-A3B (unlocking 200K–400K context on Linux), but introduces **enclosure power limits** and steep **price/performance trade-offs** compared to Apple Silicon:

| eGPU Card & Memory | Est. Card / Total Rig Cost (w/ ~\$600 Dock+PSU) | TDP & Enclosure Fit | Qwen4 Max Context & Prefill | DeepSeek-V4.1 Status & Value Verdict |
| :--- | :--- | :--- | :--- | :--- |
| **RTX 5090 (32 GB GDDR7)** *(Baseline)* | ~\$2,900 / **~\$3,500** | 575 W (Open dock + ATX PSU) | **16K–128K max** (~10.5K tok/s) | ❌ Fails; best short-context `tok/s per $1K`, OOMs at 200K. |
| **RTX PRO 5000 Blackwell (48 GB ECC)** | \$7,200–\$7,450 / **~\$7,800–\$8,050** | **300 W** (Fits closed TB4/TB5 dock) | **200K max** (~9.5K tok/s) | ❌ Fails; cleanest 48GB closed-box eGPU, but **\$2.3K–\$2.6K more** than a 96GB M5 Ultra. |
| **RTX A6000 (48 GB GDDR6, Pre-Owned)** | ~\$4,500–\$5,770 / **~\$5,100** | **300 W** (Fits closed TB4/TB5 dock) | **200K max** (~5.5K tok/s) | ❌ Fails; cheapest 48GB option, but 768 GB/s bus trails RTX 5090 & M5 Ultra. |
| **RTX PRO 6000 Blackwell (96 GB ECC)** | \$15,249–\$16,000 / **~\$15,850–\$16,600** | **600 W** (Open OCuLink dock + 850W+ PSU) | **400K max** (~13.5K tok/s) | ❌ Fails; costs more than **2× 96GB M5 Ultras (\$10,998)** while still spilling DeepSeek. |

*(The **RTX 6000 Ada 48GB** at ~\$7,000–\$9,540+ is superseded by the RTX PRO 5000 Blackwell at similar cost, while the **AMD Radeon PRO W7900 48GB** at ~\$3,999 is Linux ROCm-only with weaker prefill.)*

* **Why Even 96 GB Doesn't Save eGPUs on DeepSeek-V4.1-Flash-1214:** Even on a **96GB RTX PRO 6000** over native OCuLink (~7.5 GB/s), DeepSeek's ~140–160 GB 20-layer Causal Encoder cannot fit in VRAM. Streaming weights across the link on every forward pass drops prefill below **100–250 tok/s**—roughly **10× slower** than an M5 Ultra Mac Studio's internal GPU (~2,200 tok/s).
* **Why macOS Blocks eGPU Prefill on Qwen4-35B-A3B:** Unlike DeepSeek, Qwen4-35B-A3B's **18.5 GiB EXL3 4bpw + PHOTON v3** payload fits inside 32–96 GB VRAM, so zero weights cross the cable during prefill. However, **macOS cannot run CUDA, `ExLlamaV3`, or `PHOTON v3`**—leaving a Mac-attached eGPU stuck on TinyGPU (`DEV=NV`), which lacks both fused prefill kernels and a KV handoff into MLX/Splash. To use any 32–96 GB eGPU for Qwen4 prefill (~5.5K–13.5K tok/s), it must be attached to a **Linux/Windows host** (via OCuLink or TB5) and pass its KV cache over 10GbE, incurring the same cross-vendor KV-translation hurdle as a DGX Spark.

## Practical Recommendation: When to Go Hybrid vs. Homogeneous

* **Don't buy a hybrid cluster from scratch for DeepSeek-V4.1-Flash-1214:** Spending **~\$35.5K** on 2× Sparks + 2× 256GB Ultras costs ~\$14K more than **2× 256GB M5 Ultras (\$21,598)** and ~\$8K more than **4× DGX Sparks (~\$23.4K–\$27.8K)**, while introducing cross-vendor CUDA/Metal KV-serialization complexity.
* **Best Use of Existing Mixed Hardware:** If your lab already owns a **DGX Spark** and a **Mac Studio**, use **EXO 1.0 P/D disaggregation** for **Qwen4-35B-A3B** (or standard 8B–70B models), or dedicate the Spark to **RAG document indexing, embedding, and reranking** while keeping the Mac Studio as a pure, high-bandwidth decode appliance.
