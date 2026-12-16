# Local LLM Implementation

Technical documentation and reference architecture for implementing, quantizing, and serving large language models locally (`Qwen4-35B-A3B` and `DeepSeek-V4.1-Flash-1214` on Apple Silicon, Thunderbolt 5 RDMA clusters, NVIDIA DGX Spark, eGPU comparisons, and local fine-tuning).

## Download PDF

The compiled PDF (`local-llm-implementation.pdf`) is published under **Releases** (automatically rebuilt on every push to `main` via `.github/workflows/release-pdf.yml`, keeping binary diffs out of Git history).

## Repository Structure

```text
.
├── Makefile
├── README.md
├── build/                     # Compiled PDF and intermediate build files (gitignored)
├── scripts/
│   └── build_pdf.sh           # Cross-platform (Linux & macOS) Markdown-to-PDF builder
├── sections/                  # Modular Markdown chapters, appendices, and references
│   ├── 00-overview.md
│   ├── ...
│   ├── appendix-a-mixed-hardware.md
│   ├── appendix-b-egpu-reality-check.md
│   ├── appendix-c-training-fine-tuning.md
│   └── reference-floating-point.md
├── src/                       # Legacy LaTeX starter files
└── styles/
    └── print.css              # Print stylesheet for HTML/WeasyPrint PDF output
```

## Building the PDF (Linux & macOS)

Requirements:
- `pandoc`
- Either `uv` (automatically runs `weasyprint`), `weasyprint` on `PATH`, or a TeX engine (`xelatex`, `lualatex`, or `pdflatex`)

Run either:

```bash
make pdf
```

or directly:

```bash
./scripts/build_pdf.sh
```

The compiled PDF will be written to `build/local-llm-implementation.pdf`.

To remove build artifacts:

```bash
make clean
```
