# 1. Understanding Qwen4-35B-A3B: Dense Models vs. Mixture-of-Experts (MoE)

Before examining token-generation benchmarks across Apple Silicon tiers, it is helpful to understand the architecture of **Qwen4-35B-A3B** and why a **35-billion-parameter** Mixture-of-Experts (MoE) model runs dramatically faster on unified memory than a smaller **27-billion-parameter** dense model like **Qwen3.8-27B**. (Note: Detailed hardware specifications, memory bus configurations, and 1TB-normalized U.S. retail pricing referenced throughout Sections 3–8 are compiled in Section 9 and Section 10.)

## What Is Qwen4-35B-A3B?

**Qwen4-35B-A3B** is a sparse **Mixture-of-Experts (MoE)** language model engineered for high-efficiency reasoning, coding, and agentic tool use. Its naming convention highlights its two defining structural numbers:

- **35B (Total Parameters):** The complete model contains roughly 35 billion total learned parameters across its attention layers, routed feed-forward experts, shared expert modules, and a per-layer n-gram lookup table (~11.5–12.8 GB). At 4-bit quantization (MXFP4 / 4-bit MLX), the entire package occupies **~30–32 GB** on disk and in unified memory.
- **A3B (~3.8B Active Parameters per Token):** During each forward pass, only a small subset of those weights—roughly **3.8 billion parameters** (~2.2–2.5 GB of active weight reads at 4-bit)—is actually activated and read across the memory bus to compute the next token.

## What Mixture-of-Experts (MoE) Means & How It Works

In a traditional **dense** Transformer (such as **Qwen3.8-27B**), every single token passes through the exact same monolithic feed-forward network (FFN) layers. Because autoregressive token generation on Apple Silicon is bottlenecked by memory bandwidth, generating one token requires streaming **100% of the model's weights** from unified memory into the GPU compute cores.

A **Mixture-of-Experts (MoE)** architecture replaces each single monolithic FFN layer with a pool of smaller, specialized sub-networks called **experts**, coordinated by a lightweight **gating router network**:

1. **Token Routing (Top-K Gating):** As each token's hidden state enters an MoE layer, a learned router scores every available expert and selects only the **top-k** most relevant experts for that specific token (e.g., routing syntax tokens to code-oriented experts and natural-language tokens to prose/reasoning experts).
2. **Always-On Shared Expert & Per-Layer N-Gram Table:** Alongside the sparsely routed experts, Qwen4-35B-A3B pairs an **always-on shared expert** (capturing common linguistic structure across all tokens) with a **per-layer n-gram lookup table** that provides fast contextual priors without expanding active matrix-multiply compute.
3. **Sparse Execution & Weighted Summation:** Only the selected top-k experts, the shared expert, and the relevant n-gram entries are fetched from memory and executed; their outputs are combined via a weighted sum using the router's gating probabilities, while the remaining ~89% of expert weights sit completely untouched in RAM for that step.

![MoE Transformer Layer Architecture](assets/images/image12.jpg)

## Dense (Qwen3.8-27B) vs. Sparse MoE (Qwen4-35B-A3B) on Apple Silicon

![Dense vs. Sparse MoE on Apple Silicon](assets/images/image24.jpg)

| Architectural Dimension | Dense Model (Qwen3.8-27B) | Sparse MoE Model (Qwen4-35B-A3B) | Practical Impact on Mac mini & Mac Studio |
| :--- | :--- | :--- | :--- |
| **Total Parameter Count** | **27B** | **35B** (+ per-layer n-gram table) | Qwen4-35B stores 30% more total knowledge capacity than Qwen3.8-27B. |
| **4-Bit Memory Footprint** | **~16–18 GB** | **~30–32 GB** (weights + n-gram table) | Qwen3.8-27B fits inside a 32GB Mac mini; Qwen4-35B requires 64GB+ to stay fully resident without SSD paging. |
| **Active Parameters / Token** | **27B (100% of weights)** | **~3.8B (~11% of weights)** | Qwen4 reads ~7× less weight data per token across the memory bus. |
| **Primary Hardware Bottleneck** | **Memory Bus Bandwidth** (every token reads all 27B weights) | **Unified Memory Capacity** (must hold all 35B weights + n-gram table in RAM) | On a 614 GB/s M5 Max, Qwen4-35B decodes roughly **5×–6× faster** than Qwen3.8-27B in single-stream inference. |
| **Multi-User Batching Behavior** | **Compute/Bandwidth Saturated Early** (weights already 100% read for 1 user) | **Gradual Expert Union Growth** (multiple users activate different experts per batch step) | MoE maintains much higher per-user tok/s across 2–4 concurrent users before saturating the memory bus. |

### Key Takeaways for Sizing Hardware

- **Why Qwen4-35B Beats Smaller Dense Models in Speed:** Even though Qwen4-35B has more total parameters than Qwen3.8-27B, its **~3.8B active footprint** means the GPU only transfers ~2.2–2.5 GB of weights per token instead of ~15–16 GB—turning a sluggish ~20–25 tok/s dense decode into **140+ tok/s** (Standard MLX) and **240–305 tok/s** (Splash + DFlash2) on an M5 Max.
- **Why RAM Capacity Still Matters:** Because the router can pick *any* expert on the very next token, all ~30–32 GB of Qwen4-35B's weights and n-gram tables must remain resident in unified memory. This is why **64GB** is the practical floor for full-speed Qwen4-35B execution, whereas a 32GB Mac mini is forced to page the n-gram table over the SSD.
