# Appendix C: Side Exercise — Training & Fine-Tuning Open-Weight Models Locally (Process, Portability & Mistake Recovery)

While Sections 1 through 10 evaluated local inference—the process of executing an already-trained model like Qwen4-35B-A3B to generate answers—engineering teams frequently ask whether local hardware can also be used to teach, adapt, or fine-tune models on proprietary codebases and internal workflows.

To understand the hardware demands of training, consider a simple analogy: **Inference** is like an engineer reading a finished reference manual to answer technical questions. The manual is read-only; it requires enough memory to open the book (model weights) and hold working notes (KV cache), streaming data strictly in one direction from memory into GPU compute. **Training**, by contrast, is like actively writing, testing, and revising that manual through rigorous examination. The model generates answers, grades its errors against ground truth, calculates mathematical blame across every neural layer, and writes adjustments back to memory. Because the system must maintain multiple mathematical intermediate states simultaneously, training introduces memory and compute profiles that differ fundamentally from pure inference.

## 1. What "Training a Model" Actually Means & Involves (Plain-English Breakdown with Examples)

The phrase "model training" spans four distinct operational tiers, each addressing a different stage of learning and requiring dramatically different compute budgets:

- **From-Scratch Pre-Training (Building the Brain from Zero):** Feeding trillions of tokens of raw internet text, literature, encyclopedias, and source code into an untrained neural network with randomized weights. At this stage, the model learns grammar, syntax, world knowledge, and logical patterns. *Example:* Training a blank 35B MoE foundation model like Qwen4-35B-A3B from zero requires thousands of datacenter GPUs (NVIDIA H100/B200 clusters) running continuously for weeks or months, consuming petabytes of data and millions of dollars in electricity. It cannot be performed on consumer or desktop hardware.
- **Continued Pre-Training (CPT — Deep Domain Immersion):** Taking a completed foundation model and immersing it in billions of tokens of specialized, unstructured text. The model absorbs extensive domain terminology, jargon, and stylistic patterns without structured instructions. *Example:* Feeding Qwen4-35B-A3B an organization's entire 20-year legal contract archive, medical literature corpus, or private internal wiki so it instinctively grasps obscure internal nomenclature before task training begins.
- **Supervised Fine-Tuning (SFT — Teaching Specific Behavior & Formats):** Training an existing pre-trained model on structured `(Prompt -> Ideal Response)` pairs to teach it how to behave as an assistant, adhere to rigid output schemas, or follow internal coding standards. *Example:* Feeding 5,000 paired examples of internal infrastructure change requests mapped to exact, validated Terraform and Kubernetes YAML manifests. After SFT, the model outputs correct enterprise manifests directly, eliminating multi-paragraph prompting and repetitive schema enforcement.
- **Preference & Reasoning Reinforcement Learning (DPO / GRPO — Teaching Judgment):** Direct Preference Optimization (DPO) and Group Relative Policy Optimization (GRPO) align model behavior by comparing candidate completions. Instead of showing only one ideal response, the model evaluates multiple candidate outputs against human rankings or automated unit test verifiers. *Example:* In agentic coding, the model produces 8 candidate bug fixes for a GitHub issue; an automated sandbox compiles each and runs the test suite. GRPO updates the model's reasoning parameters to favor thinking paths that lead to passing code, reinforcing rigorous self-checking habits.

### Plain-English Mechanics of a Single Training Step

Every iterative training update consists of four continuous mathematical stages:

1. **Forward Pass (Making a Guess):** The model processes a training sample (e.g., prompt: `"List production pods: "`) and predicts probability distributions for the next token across its vocabulary. It might assign 60% probability to `"kubectl"`, 25% to `"docker"`, and 15% to other tokens.
2. **Loss Calculation (Grading the Error):** The loss function compares the model's predicted probability against the ground-truth target (`"kubectl get pods -n prod"`). A higher error produces a higher scalar loss score, penalizing bad confidence.
3. **Backward Pass (Backpropagation / Assigning Blame):** Calculus (the chain rule) traces backward through every layer from the loss score to determine how much each individual weight contributed to the mistake. This produces a **gradient** vector for every active parameter indicating the direction and magnitude of adjustment required.
4. **Optimizer Update (Nudging the Weights):** An optimizer (such as AdamW) applies these gradients to modify the weights. To ensure stable convergence, AdamW tracks two historical metrics for every parameter: running momentum (moving average of gradients) and variance (squared gradients). Tracking these states requires 8 additional bytes per parameter in FP32.

This dynamic explains why **full-parameter training** requires roughly **16–20 bytes per parameter** (weights: 2–4 bytes; gradients: 2–4 bytes; optimizer states: 8–12 bytes; plus activation memory). For a 35B model, full training demands 600–700+ GB of memory, making it impossible on a single desktop node. However, Parameter-Efficient Fine-Tuning (PEFT) makes local fine-tuning practical by avoiding updates to all 35B parameters:

- **LoRA (Low-Rank Adaptation):** Freezes the pre-trained base model weights (typically in 16-bit BF16/FP16) and injects small, trainable low-rank matrix pairs ($A$ and $B$, whose product $\Delta W = B \times A$ represents the learned weight adjustment) alongside the frozen layers.
- **QLoRA (Quantized Low-Rank Adaptation):** Applies the exact same LoRA adapter technique on top of a **4-bit quantized** base model (such as 4-bit MLX or NF4/MXFP4), dequantizing weights on the fly during forward and backward passes while keeping the trainable LoRA adapters and optimizer states in higher precision (BF16/FP32). Because only ~0.1% to 1% of parameters are trainable, gradients and optimizer states require just ~4–8 GB of RAM—bringing total memory down to **~36–48 GB**, which fits comfortably on a 64GB or 128GB Mac Studio.
- **Local Fine-Tuning Runtimes (`mlx-lm` & Unsloth):** On Apple Silicon, **`mlx-lm`** (Apple's native MLX language-model library) provides built-in `mlx_lm.lora` and `mlx_lm.fuse` commands to run QLoRA/LoRA fine-tuning directly in unified memory with zero-copy Metal kernels. On external NVIDIA GPUs, **Unsloth** is an open-source CUDA fine-tuning framework that uses custom Triton kernels and manual backpropagation to cut NVIDIA VRAM usage by ~60–70% and accelerate LoRA/QLoRA training by ~2× on single-GPU setups.

![Local Training Regimes & Memory Footprint](assets/images/image16.jpg)

| Training Regime | Memory Footprint (35B Model) | Plain-English Analogy | Local Apple Silicon (64GB–128GB / 2× TB5) | External RTX 3090/5090 vs. Cloud GPU Clusters |
| :--- | :--- | :--- | :--- | :--- |
| **Pre-Training (From Scratch)** | **~600–800+ GB** (FP16 weights + FP32 optimizer + activations) | Raising an infant from birth to adulthood; teaching basic speech, logic, and reading. | **Completely Infeasible** (exceeds all single-node and desktop cluster memory and compute capacities). | Infeasible on single RTX GPUs. Mandates 64–512× H100/B200 enterprise cloud superclusters. |
| **Continued Pre-Training (CPT)** | **~250–500 GB** (requires updating full or deep transformer layers) | Immersing an adult engineer in thousands of foreign legal textbooks for a year. | **Impractical locally** (theoretically fits 2× 256GB Studios, but bandwidth limits make multi-billion token runs take months). | Requires multi-node 8× H100/A100 cloud clusters; RTX 3090/5090 lack VRAM capacity. |
| **Full-Parameter SFT / GRPO** | **~450–700 GB** (FP16 base + full AdamW states across 35B parameters) | Retraining every single synapse in a professional's brain for a new specialized job. | **Infeasible locally** (requires multi-node datacenter VRAM for full AdamW optimizer state tracking). | Requires 4× to 8× 80GB H100/A100 datacenter nodes using DeepSpeed ZeRO-3 or FSDP. |
| **QLoRA / LoRA (PEFT)** | **~36–48 GB** (4-bit base weights frozen + ~0.5–2 GB trainable adapter states) | Giving a trained senior engineer a customized team reference handbook and style guide. | **Optimal Sweet Spot:** Runs smoothly on 64GB M5 Max, 96GB M5 Ultra, and 128GB M5 Max Studios via native `mlx-lm`. | Fits 24GB RTX 3090 / 32GB RTX 5090 using **Unsloth** 4-bit; also runs on entry cloud (1× A10G/L40S). |

## 2. What the End-to-End Training Process Looks Like Locally

Running a production QLoRA fine-tune locally on a 64GB/128GB Mac Studio (via Apple MLX) or an external NVIDIA workstation (via **Unsloth**) follows four structured steps:

- **Step 1 — Data Preparation & Formatting (`train.jsonl` & `valid.jsonl`):** Training data must be formatted as JSON Lines matching the model's native chat template (Qwen ChatML format). Each line contains a `messages` array defining `system`, `user`, and `assistant` roles. Curate 1,000 to 10,000 high-quality, deduplicated examples and reserve 5–10% in a separate `valid.jsonl` file to monitor generalization.
- **Step 2 — Hardware & Memory Hyperparameter Configuration:** Because training maintains intermediate forward activations to compute gradients during the backward pass, hyperparameters must be configured to prevent out-of-memory (OOM) faults:
  - **Batch Size & Gradient Accumulation:** Set per-device micro-batch size to `batch_size = 1` or `2` and simulate larger batches using gradient accumulation (`grad_accum = 8` or `16`), achieving an effective batch size of 16–32 samples without ballooning activation RAM.
  - **LoRA Rank & Alpha:** Set adapter rank to `r = 16` or `32` and scaling alpha to `alpha = 32` or `64` (maintaining a 2:1 ratio). Target the attention projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`) and router gates.
  - **Sequence Length & Gradient Checkpointing:** Set `max_seq_length = 4096` or `8192`. Always enable gradient checkpointing (`--grad-checkpoint`), which discards intermediate activations during the forward pass and recomputes them on the fly during backpropagation—trading ~20% compute overhead to slash activation RAM by ~60%.
- **Step 3 — Launching the Run & Monitoring Live Loss Curves:** On Apple Silicon, launch execution via `mlx_lm.lora`:

```bash
python3 -m mlx_lm.lora \
  --model mlx-community/Qwen4-35B-A3B-4bit \
  --train --data ./dataset_dir \
  --batch-size 1 --lora-layers 16 \
  --iters 1000 --learning-rate 1e-4 \
  --steps-per-eval 50 --save-every 100 \
  --grad-checkpoint --adapter-path ./qwen4_adapters
```

During execution, monitor three critical metrics: **Training Loss** (should decline steadily from ~2.5–3.0 toward ~0.8–1.1), **Validation Loss** (evaluated on held-out data; must decline alongside training loss), and **Peak Wired GPU RAM** (using `sudo powermetrics --samplers gpu_power` to ensure memory stays within safe macOS wired thresholds).

- **Step 4 — Local Evaluation Before Deployment:** Never deploy an adapter directly to production without testing. Run automated inference evaluations on 50–100 held-out prompts and evaluate syntactic correctness using test suites or schema validators to verify the model has not lost general reasoning.

![End-to-End Local QLoRA Fine-Tuning Workflow](assets/images/image7.jpg)

## 3. How Training Results Are Saved & Ported to Another Machine

When training finishes, the model artifacts can be packaged and distributed across environments in two distinct forms:

- **Standalone Adapter Checkpoint (`adapters.safetensors` + `adapter_config.json`):** Contains solely the low-rank delta matrices, occupying only **~150 MB to 800 MB** on disk. This compact footprint makes adapters trivial to commit to Git LFS or share across machines. At runtime, the base engine loads the unmodified 4-bit model and layers the adapter dynamically: `mlx_lm.generate --model ... --adapter-path ./qwen4_adapters`.
- **Fused & Quantized Standalone Model (~30–32 GB):** For maximum inference throughput, the trained LoRA adapter matrices can be merged permanently into the base model weights using `mlx_lm.fuse`. Fusing adds the adapter deltas directly into the base weight tensors. Once fused, the resulting model runs with zero runtime mathematical overhead, restoring full compatibility with high-speed speculation engines like **Splash + DFlash2** (240–305 tok/s on M5 Max).

### Cross-Machine & Cross-Runtime Portability Pathways

- **Mac-to-Mac Transfer (e.g., 128GB M5 Max Studio -> 64GB M5 Max Studio or 2-Node TB5 Cluster):** Because all Apple Silicon Macs share the unified memory MLX architecture, you can copy the fused model directory or the standalone `adapters.safetensors` folder directly via Thunderbolt target disk mode, SMB, or `rsync`. It runs immediately without format translation.
- **Apple Silicon MLX to NVIDIA CUDA / Linux (The Hugging Face `safetensors` Bridge):** To export an MLX-trained model to a Linux/Windows workstation (such as an RTX 3090/5090 rig running ExLlamaV3, vLLM, or Ollama), export the fused weights into unquantized **Hugging Face BF16 safetensors** (using `mlx_lm.fuse --de-quantize`). The resulting standard BF16 safetensors repository serves as the universal interchange format. From BF16, any destination runtime can quantize directly into its native format: **EXL3 4bpw** for ExLlamaV3/HyperFold, **GGUF** for Ollama/llama.cpp, or **AWQ/GPTQ** for vLLM.
- **Critical Quantization Portability Rules & Dynamic Loading vs. Fusion:**
  - **Dynamic Runtime Adapter Loading (`adapters.safetensors`):** A LoRA/QLoRA adapter is a lightweight delta ($\Delta W$) trained against a specific base model's weight geometry and layer naming. When loading dynamically at runtime without fusing (`--adapter-path`), the adapter should be paired with the **same base checkpoint and quantization build** (or an identically structured checkpoint from the same model family) so quantization group sizes and scaling factors match cleanly; applying a raw 4-bit-trained adapter directly onto a differently quantized build (e.g., 3-bit or a different quantizer's grouping) can cause subtle scaling drift or degraded quality.
  - **Cross-Quantization & Cross-Platform Portability via Fusion (`mlx_lm.fuse --de-quantize`):** However, you are **not permanently locked** to that single 4-bit build! By fusing the LoRA deltas into unquantized **Hugging Face BF16 `safetensors`** (`mlx_lm.fuse --de-quantize`), the learned adjustments become permanent standard floating-point weights—allowing you to re-quantize that customized model into **any** target precision or runtime format (e.g., 4-bit MLX, 6-bit/8-bit MLX, EXL3 4bpw for CUDA, or GGUF Q4_K_M/Q5_K_M for Ollama/llama.cpp). Always bundle the exact `tokenizer.json`, `tokenizer_config.json`, and `chat_template.jinja` files alongside the weights to preserve template alignment.

![Cross-Platform Adapter & Model Portability](assets/images/image1.jpg)

## 4. How Mistakes in Training Are Detected & Rectified

When fine-tuning goes wrong, the failure usually stems from one of four common issues. Each can be diagnosed and fixed systematically:

- **Overfitting / Memorization (Model Parrots Data & Fails to Generalize):**
  - **Observable Symptoms:** Training loss drops near zero (<0.2), while validation loss begins climbing steeply. During inference, the model repeats training examples verbatim and struggles with rephrased prompts.
  - **Remediation Action:** Roll back to an earlier checkpoint before the validation divergence occurred (e.g., checkpoint iteration 400 instead of 2000). Reduce training duration to 1–2 epochs, increase weight decay (0.02–0.05), add LoRA dropout (0.05), or mix 20–30% general instruction data into the dataset.
- **Catastrophic Forgetting (Model Adopts Format but Loses Core Reasoning):**
  - **Observable Symptoms:** The model outputs the new formatting cleanly, but its general coding ability degrades and multi-step reasoning traces fail.
  - **Remediation Action:** Lower the learning rate (e.g., reduce from `1e-4` down to `2e-5`), lower the LoRA scaling ratio (`alpha / rank`), restrict adapter modules solely to attention projections rather than touching MoE router gates, and blend in general coding replay data.
- **Loss Spikes & Numerical Divergence (NaN Gradients):**
  - **Observable Symptoms:** The loss curve suddenly spikes from ~1.1 to 8.0+ or outputs `NaN`, causing the model to generate repetitive gibberish or empty strings.
  - **Remediation Action:** Discard the corrupted run and resume from the last stable checkpoint prior to the spike. Enable gradient clipping (`max_grad_norm = 1.0`), add 50–100 warmup steps, train using BF16 rather than FP16 to prevent dynamic range overflow, and inspect the training batch at the failure step for corrupted, empty, or anomalously long records.
- **Chat Template & Loss Masking Mismatch (Garbage-In, Garbage-Out):**
  - **Observable Symptoms:** The fine-tuned model outputs formatting tokens (like `<|im_end|>` or `<|im_start|>`) into normal text, repeats the user prompt instead of answering, or ignores system instructions.
  - **Remediation Action:** Ensure your preprocessing script applies the model's exact Jinja template with proper end-of-turn delimiter tokens. Enable prompt loss masking (`mask_prompt = true`) so the loss is computed solely over the assistant's answers rather than penalizing or memorizing user prompt text.

| Failure Mode | Observable Symptom | Root Cause | Exact Remediation / Rollback Action |
| :--- | :--- | :--- | :--- |
| **Overfitting** | Validation loss increases while training loss drops; memorizes training examples verbatim. | Too many epochs, learning rate too high, or dataset too small without regularization. | Revert to checkpoint before validation loss climbed; reduce epochs; increase weight decay to 0.05; add LoRA dropout. |
| **Catastrophic Forgetting** | Follows new style but loses general coding and multi-step reasoning abilities. | LoRA rank/alpha too high, updating all MoE layers, or lack of general replay data. | Lower learning rate to `2e-5`; reduce LoRA alpha; target only attention projections; mix in 20% general instruction data. |
| **Loss Spikes & NaN** | Loss suddenly jumps to 8+ or `NaN`; model generates repetitive garbage or empty text. | Corrupt training record, numerical overflow in FP16, or excessive learning rate. | Resume from last checkpoint before spike; enable gradient clipping (1.0); use BF16; clean out outlier sequences. |
| **Template Mismatch** | Model emits raw control tokens, repeats input prompts, or ignores system instructions. | Training without chat template, missing EOS tokens, or missing prompt loss masking. | Tokenize with native chat template; enable prompt masking (train on assistant tokens only); verify EOS tokens. |
| **Out of Memory (OOM)** | Process terminated by macOS kernel jetsam / CUDA OOM error during forward/backward pass. | Batch size too large, sequence length unconstrained, or gradient checkpointing disabled. | Set `batch_size=1` and `grad_accum=16`; enable `--grad-checkpoint`; cap `max_seq_length` to 4096–8192 tokens. |
