# 5. Single-Node Multi-User Concurrency Scaling (1, 2, 3, and 4+ Concurrent Users)

When serving **Qwen4-35B-A3B** (4-bit MLX / MXFP4, ~32 GB resident footprint with pinned n-gram tables) to multiple simultaneous developers or agentic IDE lanes (such as OpenCode), inference shifts from pure single-stream decode to continuous batching. Two fundamental hardware mechanics govern how performance scales across 1, 2, 3, and 4+ concurrent users:

1. **Amortized Weight Reads vs. Linear KV Cache Growth:** Model weights (~32 GB) are loaded once in unified memory and read once per batched forward pass across active users, yielding a **15–30% aggregate throughput gain** as concurrency moves from 1 to 4 users. However, each active session maintains an independent **KV cache** whose RAM footprint scales linearly with sequence length (~2.0–3.2 GB per 16K–32K context session, or ~16–20 GB per deep 240K-token context lane).
2. **Capacity Walls vs. Bandwidth Walls:** Once active model weights plus concurrent KV caches exceed available wired GPU memory (~75–85% of total system RAM on macOS), the runtime must either evict and recompute KV caches or page to the SSD—causing per-user throughput to drop precipitously even on high-bandwidth silicon.

## Architectural & Memory Allocation Impact Across Concurrent Users

In a batched Splash + DFlash2 deployment, incoming user requests enter a continuous batching scheduler that groups candidate token verifications together. While sharing the ~32 GB base weights boosts total system tokens per second, per-user decode speed divides across active lanes (roughly Aggregate tok/s ÷ Active Users), and each additional user consumes another slice of unified memory headroom.

![Multi-User Concurrency Scaling](assets/images/image14.jpg)

On **64GB** systems (~52 GB usable GPU memory), ~32 GB is consumed immediately by the model and n-gram table, leaving ~20 GB for all concurrent KV caches combined—enough for 1–2 deep-context users or 3–4 short-context (<16K) users before hitting KV eviction. By contrast, **96GB** (~82 GB usable) and **128GB** (~112 GB usable) Mac Studios eliminate capacity thrashing and allow multiple heavy reasoning or 240K-token lanes to run simultaneously without evicting context.

![Multi-User Local LLM Concurrency Memory Allocation](assets/images/image18.jpg)

## Concurrent User Throughput & Capacity Matrix (Qwen4-35B-A3B, Splash + DFlash2)

*Note: Values show **Aggregate System tok/s** with **(Per-User tok/s)** in parentheses at moderate context (~16K–32K tokens per user, with 1-user baselines reflecting the midpoints of Section 4's default Splash + DFlash2 decode ranges), alongside deep-context (240K) concurrency limits.*

![Single-Node Concurrency Scaling Matrix](assets/images/image30.jpg)

| Hardware & RAM Tier | Memory Bus | 1 User (Single Lane) | 2 Concurrent Users | 3 Concurrent Users | 4 Concurrent Users | 5+ Concurrent Users & Scaling Bottleneck |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **32GB — Mac mini (M6)** (12-core CPU / 12-core GPU) | **170 GB/s** | **~65 tok/s** (~65 / user) | **~72 tok/s** (~36 / user) | **~25–35 tok/s** *(SSD swap / KV thrash)* | **Unusable / OOM** *(Severe swap)* | **Hard RAM wall at 2 users:** ~21–24 GB wired GPU limit already forces SSD n-gram paging for 1 user; 3+ users exhaust RAM. |
| **64GB — Mac mini (M5 Pro)** (18-core CPU / 20-core GPU) | **307 GB/s** | **~155 tok/s** (~155 / user) | **~172 tok/s** (~86 / user) | **~183 tok/s** (~61 / user) | **~188 tok/s** (~47 / user) | **Bandwidth-bound:** Fits 4 moderate-context users (~20 GB KV headroom), but 307 GB/s bus caps per-user speed below ~40 tok/s at 5+ users (and only holds 1 lane at 240K context). |
| **64GB — Mac Studio (M5 Max)** (18-core CPU / 40-core GPU) | **614 GB/s** | **~242 tok/s** (~242 / user) | **~280 tok/s** (~140 / user) | **~302 tok/s** (~101 / user) | **~315 tok/s** (~79 / user) | **Capacity-bound under heavy context:** 614 GB/s bus keeps 4 short/medium users snappy (~79 tok/s each), but 3–4 users at 128K–240K context trigger KV eviction. |
| **96GB — Mac Studio (M5 Ultra)** (30-core or 36-core CPU / 64-core or 80-core GPU) | **1.2 TB/s** (1,228.8 GB/s) | **~335 tok/s** (~335 / user) | **~425 tok/s** (~213 / user) | **~468 tok/s** (~156 / user) | **~492 tok/s** (~123 / user) | **Sweet spot for 2–4 active users:** 1.2 TB/s dual-die bus delivers >120 tok/s per user even with 4 active users, and ~50+ GB free RAM holds two full 240K context lanes comfortably (or three with wired-memory limit tuning). |
| **128GB — Mac Studio (M5 Max)** (18-core CPU / 40-core GPU) | **614 GB/s** | **~242 tok/s** (~242 / user) | **~282 tok/s** (~141 / user) | **~305 tok/s** (~102 / user) | **~318 tok/s** (~80 / user) | **Capacity champion for 4–8+ users:** Identical bus speed to 64GB M5 Max, but ~80 GB of KV headroom holds four simultaneous 240K lanes (or 8+ moderate lanes) with zero KV eviction. |

## Practical Concurrency Takeaways by Team Size & Workload

- **1 to 2 Users (Single Developer + Background Agent):** The **64GB Mac Studio (M5 Max)** is the price-to-performance sweet spot. Even with two active lanes running simultaneously (e.g., interactive coding plus a background sub-agent), each lane sustains **~140 tok/s**—fast enough to clear 4,000-token reasoning traces in under 30 seconds without hitting the ~20 GB KV ceiling.
- **3 to 4 Active Users (High-Velocity Reasoning):** The **96GB Mac Studio (M5 Ultra)** pulls decisively ahead. Because its **1.2 TB/s** memory bus is twice as wide as the M5 Max, 3 concurrent users still receive **~156 tok/s each** and 4 concurrent users receive **~123 tok/s each**—matching single-user M5 Max responsiveness across an entire small team while keeping ~50+ GB free for long context windows.
- **4+ Concurrent Users with Massive Contexts (128K–240K Tokens per User):** If your team regularly runs 4 or more simultaneous sessions with full repository context (240K tokens per lane, consuming ~18–20 GB of KV cache each), the **128GB Mac Studio (M5 Max)** is the minimum configuration that avoids KV cache eviction and recomputation stalls. On a 96GB Ultra, 4 full 240K lanes (~80 GB KV + ~32 GB weights = ~112 GB) exceed physical RAM and force cache eviction, whereas the 128GB M5 Max holds all four lanes resident in memory.
- **Scaling Beyond 4 Users (5–8+ Users):** Beyond 4 concurrent users on a single Mac Studio, MoE expert activation approaches dense-model reads per batch step because different users route to different experts on every forward pass. At 6–8 concurrent users, aggregate throughput plateaus around **~330–350 tok/s** on M5 Max (~45–55 tok/s per user) and **~520–560 tok/s** on M5 Ultra (~65–90 tok/s per user), making the **M5 Ultra** essential if you want sub-minute turnaround times for 5+ simultaneous users.
- **Prefill Contention (Head-of-Line Blocking):** Beyond decode bandwidth sharing, multi-user deployments must manage prefill scheduling. When one developer submits a large cold prompt (e.g., 64K–128K tokens of code diffs), that single compute-intensive prefill pass monopolizes GPU execution units and can temporarily stall active token generation for other users (spiking TTFT) unless the serving framework implements chunked prefill or active prompt prefix caching.
- **Unlocking Wired GPU Memory (`iogpu.wired_limit_mb`):** On 64GB, 96GB, and 128GB Mac Studios, raising macOS's default wired GPU ceiling to ~85–90% of unified RAM via `sudo sysctl iogpu.wired_limit_mb=55296` (64GB), `86016` (96GB), or `114688` (128GB) prevents premature KV cache eviction under multi-user or 240K+ workloads. Because `sysctl` resets on reboot, persist it with a `LaunchDaemon` at `/Library/LaunchDaemons/com.local.iogpu-wired-limit.plist` (example for 128GB; replace `114688` with `55296` or `86016` as needed):

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN"
  "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>com.local.iogpu-wired-limit</string>
  <key>ProgramArguments</key>
  <array>
    <string>/usr/sbin/sysctl</string>
    <string>iogpu.wired_limit_mb=114688</string>
  </array>
  <key>RunAtLoad</key><true/>
</dict>
</plist>
```
