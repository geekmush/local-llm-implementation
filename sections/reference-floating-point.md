# Reference: Floating-Point Formats Explained (FP32 vs. FP16 vs. BF16)

Both **FP16** and **BF16** occupy **16 bits (2 bytes)** of memory per parameter, meaning they consume identical RAM and memory bandwidth. They differ solely in how they allocate those 16 bits between **exponent bits** (which dictate dynamic range, or how large or small a number can be represented) and **mantissa/fraction bits** (which dictate decimal precision):

- **FP16 (IEEE Half-Precision Floating Point — 1 sign, 5 exponent, 10 mantissa bits):** Allocates 10 bits to the mantissa, preserving higher decimal precision. However, its narrow 5-bit exponent limits the maximum representable value to **65,504** (and flushes tiny gradients below ~6 × 10⁻⁸ to zero). During backpropagation across deep transformer layers, accumulated matrix multiplications frequently exceed 65,504, causing catastrophic numerical overflow (`Inf` / `NaN` loss spikes) unless delicate loss-scaling algorithms are configured.
- **BF16 (Brain Floating Point 16 — 1 sign, 8 exponent, 7 mantissa bits):** Developed by Google Brain specifically for deep learning and neural network training. BF16 keeps the **exact same 8 exponent bits as full 32-bit FP32**, matching its vast dynamic range up to **~3.4 × 10³⁸** by trimming 3 bits of decimal precision from the mantissa (7 bits instead of 10). Because neural network weights and gradients tolerate slightly coarser rounding far better than exponent clipping, BF16 delivers the 2-byte footprint and compute throughput of 16-bit math with the overflow immunity of FP32—and converts losslessly and trivially to/from FP32 by simply truncating or zero-padding the lower 16 bits.

| Format | Total Bits | Exponent Bits (Range) | Mantissa Bits (Precision) | Max Representable Value | Primary Role in Local AI & Training |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **FP32 (Single Precision)** | 32-bit | 8 bits | 23 bits | ~3.4 × 10³⁸ | Optimizer master weights & high-precision accumulation |
| **FP16 (IEEE Half Precision)** | 16-bit | 5 bits | 10 bits | 65,504 | Fast inference & legacy GPUs (prone to gradient overflow in training) |
| **BF16 (Brain Floating Point)** | 16-bit | 8 bits | 7 bits | ~3.4 × 10³⁸ | Modern LLM training, LoRA adapters & universal safetensors interchange |
