# 7. Multi-User Concurrent Scaling on a 2-Node Cluster

Clustering two identical units changes multi-user scaling dynamics depending on whether the cluster runs **sharded parallelism** (splitting a single large model or deep KV pool across both nodes via Exo RDMA) or **replicated load-balanced routing** (running an independent resident copy of Qwen4-35B-A3B on each node for 64GB+ tiers while pooling KV capacity).

## How a 2-Node Cluster Expands Concurrency & KV Cache Headroom

- **Breaking the 32GB Single-Node Wall (`2× 32GB Mac mini M6`):** A single 32GB M6 Mac mini cannot hold Qwen4-35B-A3B (~32 GB) without constant SSD n-gram paging and crashes under 3+ users. Pooling two 32GB M6 minis into **64GB of combined RAM** finally keeps the full model resident across both nodes over Thunderbolt 4—allowing 2–3 concurrent users to run without SSD swap thrashing, though Thunderbolt 4's lack of RDMA limits aggregate speed to **~105–115 tok/s** (~35–45 tok/s per user).
- **Eliminating KV Eviction on 64GB Systems (`2× 64GB M5 Pro` & `2× 64GB M5 Max`):** On a single 64GB machine, ~32 GB of weights leaves only ~20 GB for KV caches, triggering cache eviction once 3–4 developers open deep repository contexts. Across two 64GB nodes (~104 GB usable GPU RAM), distributed KV storage expands to **~64–68 GB**—comfortably supporting **4–6 concurrent developers** at **~75–85 tok/s per user** on 2× M5 Max without recomputation stalls.
- **High-Velocity Team Serving (`2× 96GB M5 Ultra` & `2× 128GB M5 Max`):** Pairing two **96GB M5 Ultra** units yields **192 GB of unified memory** and **2.4 TB/s** of aggregate memory bandwidth over Thunderbolt 5 RDMA, sustaining **~680–740 aggregate tok/s** (~105–120 tok/s per user across **6–8 simultaneous developers**). Meanwhile, pairing two **128GB M5 Max** units creates a massive **256 GB memory pool** (~170 GB available for KV caches), accommodating **8+ concurrent users** with full 240K-token context lanes per developer.

![2-Node Thunderbolt Clusters](assets/images/image29.jpg)

## 2-Node Cluster Concurrency & Capacity Matrix (Qwen4-35B-A3B, Splash + DFlash2 / Exo)

*Note: Values show **Aggregate Cluster tok/s** with **(Per-User tok/s)** in parentheses at moderate context (~16K–32K tokens per user).*

![2-Node Multi-User Concurrency Scaling](assets/images/image11.jpg)

| 2-Node Cluster Config | Interconnect & Mode | 2 Concurrent Users | 4 Concurrent Users | 6 Concurrent Users | 8 Concurrent Users | Cluster Sweet Spot & Scaling Limit |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **2× Mac mini (32GB M6)** (64GB Pooled / 340 GB/s) | TB4 Pipeline / Sharded (No RDMA) | **~102 tok/s** (~51 / user) | **~110 tok/s** (~37 / user @ 3 users; tight at 4) | *KV / RAM Exhausted* | *OOM / Swap* | **Unlocks resident 35B execution:** Eliminates single-node SSD paging for 2–3 light-context users; caps out at 3–4 users due to ~22 GB distributed KV ceiling. |
| **2× Mac mini (64GB M5 Pro)** (128GB Pooled / 614 GB/s) | TB5 + RDMA (Tensor / Replicated) | **~240 tok/s** (~120 / user) | **~280 tok/s** (~70 / user) | **~300 tok/s** (~50 / user) | **~310 tok/s** (~39 / user) | **Entry multi-user team cluster:** ~64 GB distributed KV holds 4–6 active developers smoothly; bandwidth-limited past 6 users. |
| **2× Mac Studio (64GB M5 Max)** (128GB Pooled / 1,228 GB/s) | TB5 + RDMA (Tensor / Replicated) | **~390 tok/s** (~195 / user) | **~450 tok/s** (~113 / user) | **~490 tok/s** (~82 / user) | **~510 tok/s** (~64 / user) | **Best price-to-performance team cluster:** Doubles single-Studio KV headroom (~68 GB) while delivering >110 tok/s per user for a 4-developer squad. |
| **2× Mac Studio (96GB M5 Ultra)** (192GB Pooled / 2.4 TB/s) | TB5 + RDMA (Tensor / Replicated) | **~580 tok/s** (~290 / user) | **~670 tok/s** (~168 / user) | **~720 tok/s** (~120 / user) | **~750 tok/s** (~94 / user) | **Maximum velocity for 6–8 active users:** Maintains ~120 tok/s per user even with 6 concurrent reasoning lanes and ~110 GB distributed KV headroom. |
| **2× Mac Studio (128GB M5 Max)** (256GB Pooled / 1,228 GB/s) | TB5 + RDMA (Tensor / Replicated) | **~395 tok/s** (~198 / user) | **~460 tok/s** (~115 / user) | **~495 tok/s** (~83 / user) | **~515 tok/s** (~64 / user) | **Deep-context team powerhouse:** ~170 GB distributed KV holds up to eight simultaneous 240K-token repository sessions with zero KV eviction. |

## Key Takeaways for Deploying a 2-Node Cluster

- **Single High-Spec Node vs. 2-Node Cluster:** Before buying two lower-tier Macs, compare total cost against a single higher-tier Mac Studio. For instance, **2× 64GB M5 Pro Mac minis ($6,398 w/ 1TB SSD per node)** cost slightly more than a single **96GB M5 Ultra Mac Studio ($5,499)**—and the single M5 Ultra delivers **1.2 TB/s** local bus speed without any cross-cable latency, making a single Ultra faster for 1–4 users unless you specifically need 128GB of total RAM.
- **When a 2-Node Cluster Wins:** Clustering two identical Studios (`2× 64GB M5 Max`, `2× 96GB M5 Ultra`, or `2× 128GB M5 Max`) over **Thunderbolt 5 with Exo RDMA** becomes compelling when serving **5–8+ concurrent developers**, when every developer requires **128K–240K repository context windows** simultaneously, or when you want to step up from Qwen4-35B-A3B to 100B–235B+ parameter models across the same hardware.
