# Appendix D: Side Exercise — Cross-Platform Deployment & Build Support (Linux & Windows vs. macOS)

While the primary hardware sizing analysis in Sections 1 through 10 targets Apple Silicon unified memory (`macOS` + `MLX` / `Splash + DFlash2`), engineering teams frequently maintain heterogeneous environments—pairing Apple Silicon workstations with Linux GPU servers, Windows desktops, or CI/CD pipelines. This appendix consolidates the cross-platform runtime matrix, model interchange rules, and documentation build toolchain across macOS, Linux, and Windows.

## 1. Cross-Platform Inference & Fine-Tuning Runtime Matrix

Each operating system and GPU architecture relies on a distinct optimal inference and fine-tuning stack for **Qwen4-35B-A3B**:

| Platform & Accelerator | Recommended Inference Stack | Speculative / Prefill Acceleration | Local QLoRA Fine-Tuning | Key Architectural Trade-Off |
| :--- | :--- | :--- | :--- | :--- |
| **macOS (Apple Silicon M5/M6)** | `incoai/splash` or `mlx-lm` (`MLX` 4-bit / `MXFP4`) | **Splash + DFlash2** (8-token parallel verification) | `mlx_lm.lora` + `mlx_lm.fuse` | Zero-copy unified memory; requires **64GB+ RAM** to keep weights + n-gram table resident without SSD paging. |
| **Linux (NVIDIA CUDA — RTX 3090/5090+)** | `hyperfold-server` (`ExLlamaV3`) or `vLLM` | **EXL3 4bpw + HyperFold** (`PHOTON v3` 8× prefill + `DFly2` decode) | **Unsloth** (Triton kernels, ~60–70% VRAM savings) | Offloads ~11.5–12.8 GB n-gram table to host DRAM, fitting Qwen4-35B-A3B inside **24GB VRAM** (RTX 3090). |
| **Windows (NVIDIA CUDA / WSL2)** | `hyperfold-server` (`ExLlamaV3`) or `Ollama` (`GGUF`) | `PHOTON v3 + DFly2` (native CUDA) or basic draft-model speculation | **Unsloth** (native Windows or WSL2 Ubuntu) | Native CUDA matches Linux speeds; WSL2 adds minor host-RAM / PCIe overhead for n-gram table offloading. |
| **Cross-Platform Prototyping (All OSes)** | `Ollama` / `llama.cpp` (`GGUF`) | Standard draft-model speculation | Not applicable (inference-only) | Turnkey one-command setup and identical REST API across macOS, Linux, and Windows; leaves ~20–35% Apple Silicon bus bandwidth on the table vs. MLX. |

## 2. Weight & Checkpoint Interchange Across Operating Systems

To move a fine-tuned **Qwen4-35B-A3B** checkpoint between an Apple Silicon Mac Studio and a Linux/Windows CUDA workstation without quality degradation:

1. **Fuse and De-Quantize on macOS:** Merge your trained LoRA adapters back into standard unquantized **Hugging Face BF16 `safetensors`** (`mlx_lm.fuse --de-quantize`).
2. **Preserve Tokenizer & Template Files:** Always bundle `tokenizer.json`, `tokenizer_config.json`, and `chat_template.jinja` alongside the `safetensors` shards.
3. **Re-Quantize for the Target Runtime:**
   - **Apple Silicon:** Quantize to 4-bit MLX / `MXFP4` for `mlx-lm` or `Splash + DFlash2`.
   - **Linux / Windows CUDA:** Convert to **EXL3 4bpw** for `ExLlamaV3` / `hyperfold-server`, or **AWQ / GPTQ** for `vLLM`.
   - **Cross-Platform `llama.cpp` / Ollama:** Convert to **GGUF** (`Q4_K_M` or `Q5_K_M`).

## 3. Cross-Platform Documentation & PDF Build Toolchain (Linux & macOS)

This repository builds `build/local-llm-implementation.pdf` directly from the modular Markdown files in `sections/` using `scripts/build_pdf.sh` (or `make pdf`). The build pipeline is designed to run identically on **macOS** and **Linux** without requiring a full TeX Live installation:

- **Primary Engine (`pandoc` + `weasyprint` via `uv`):** Converts `sections/*.md` into styled HTML5 (`--math-method=mathml` + `styles/print.css`) and renders the PDF with `weasyprint` inside an isolated `uv` environment (using `--offline` cache when available, falling back to PyPI on first run).
- **Fallback Engines:** If `uv` is unavailable, `scripts/build_pdf.sh` automatically falls back to a system `weasyprint` binary, or to `pandoc` with `xelatex`, `lualatex`, or `pdflatex`.
- **Installing Prerequisites:**
  - **macOS:** `brew install pandoc uv`
  - **Ubuntu / Debian:** `sudo apt-get install pandoc && curl -LsSf https://astral.sh/uv/install.sh | sh`
  - **Fedora / RHEL / Arch:** `sudo dnf install pandoc` (or `sudo pacman -S pandoc`) plus `uv`.
