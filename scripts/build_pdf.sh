#!/usr/bin/env bash
set -euo pipefail

# Ensure common Homebrew / user-local tool paths are available in non-interactive shells
for dir in /opt/homebrew/bin /usr/local/bin "${HOME}/.local/bin" "${HOME}/.cargo/bin"; do
  if [[ -d "${dir}" ]] && [[ ":${PATH}:" != *":${dir}:"* ]]; then
    PATH="${dir}:${PATH}"
  fi
done
export PATH

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
SECTIONS_DIR="${ROOT_DIR}/sections"
BUILD_DIR="${ROOT_DIR}/build"
CSS_FILE="${ROOT_DIR}/styles/print.css"
OUTPUT_PDF="${BUILD_DIR}/local-llm-implementation.pdf"
COMBINED_MD="${BUILD_DIR}/combined.md"
TEMP_HTML="${BUILD_DIR}/combined.html"

if [[ ! -d "${SECTIONS_DIR}" ]]; then
  echo "Error: sections directory not found at ${SECTIONS_DIR}" >&2
  exit 1
fi

if ! command -v pandoc >/dev/null 2>&1; then
  echo "Error: pandoc is required but was not found on PATH." >&2
  echo "  macOS : brew install pandoc" >&2
  echo "  Linux : sudo apt-get install pandoc  (or your distro package manager)" >&2
  exit 1
fi

mkdir -p "${BUILD_DIR}"

# Assemble sections in deterministic order: 00..99, appendix-*, reference-*
SECTION_FILES=()
while IFS= read -r file; do
  SECTION_FILES+=("${file}")
done < <(find "${SECTIONS_DIR}" -maxdepth 1 -type f -name '[0-9][0-9]-*.md' | LC_ALL=C sort)

while IFS= read -r file; do
  SECTION_FILES+=("${file}")
done < <(find "${SECTIONS_DIR}" -maxdepth 1 -type f -name 'appendix-*.md' | LC_ALL=C sort)

while IFS= read -r file; do
  SECTION_FILES+=("${file}")
done < <(find "${SECTIONS_DIR}" -maxdepth 1 -type f -name 'reference-*.md' | LC_ALL=C sort)

if [[ ${#SECTION_FILES[@]} -eq 0 ]]; then
  echo "Error: no markdown files found in ${SECTIONS_DIR}" >&2
  exit 1
fi

: > "${COMBINED_MD}"
for i in "${!SECTION_FILES[@]}"; do
  if [[ ${i} -gt 0 ]]; then
    printf '\n\n' >> "${COMBINED_MD}"
  fi
  cat "${SECTION_FILES[${i}]}" >> "${COMBINED_MD}"
done

echo "Assembled ${#SECTION_FILES[@]} markdown files into ${COMBINED_MD}"

# Engine selection (cross-platform Linux & macOS):
# 1. pandoc -> HTML + CSS -> weasyprint via uv
# 2. pandoc -> HTML + CSS -> system weasyprint
# 3. pandoc -> xelatex / lualatex / pdflatex
if command -v uv >/dev/null 2>&1; then
  echo "Building PDF via pandoc + weasyprint (uv)..."
  pandoc "${COMBINED_MD}" -f markdown -t html5 -s --math-method=mathml --resource-path="${ROOT_DIR}" -c "${CSS_FILE}" -o "${TEMP_HTML}"
  if ! uv run --offline --with weasyprint python3 -c "import sys, weasyprint; weasyprint.HTML(sys.argv[1], base_url=sys.argv[3]).write_pdf(sys.argv[2])" "${TEMP_HTML}" "${OUTPUT_PDF}" "${ROOT_DIR}" 2>/dev/null; then
    uv run --with weasyprint python3 -c "import sys, weasyprint; weasyprint.HTML(sys.argv[1], base_url=sys.argv[3]).write_pdf(sys.argv[2])" "${TEMP_HTML}" "${OUTPUT_PDF}" "${ROOT_DIR}"
  fi
  rm -f "${TEMP_HTML}"
elif command -v weasyprint >/dev/null 2>&1; then
  echo "Building PDF via pandoc + weasyprint..."
  pandoc "${COMBINED_MD}" -f markdown -t html5 -s --math-method=mathml --resource-path="${ROOT_DIR}" -c "${CSS_FILE}" -o "${TEMP_HTML}"
  weasyprint "${TEMP_HTML}" "${OUTPUT_PDF}"
  rm -f "${TEMP_HTML}"
elif command -v xelatex >/dev/null 2>&1; then
  echo "Building PDF via pandoc + xelatex..."
  pandoc "${COMBINED_MD}" --pdf-engine=xelatex --resource-path="${ROOT_DIR}" -V geometry:margin=0.75in -o "${OUTPUT_PDF}"
elif command -v lualatex >/dev/null 2>&1; then
  echo "Building PDF via pandoc + lualatex..."
  pandoc "${COMBINED_MD}" --pdf-engine=lualatex --resource-path="${ROOT_DIR}" -V geometry:margin=0.75in -o "${OUTPUT_PDF}"
elif command -v pdflatex >/dev/null 2>&1; then
  echo "Building PDF via pandoc + pdflatex..."
  pandoc "${COMBINED_MD}" --pdf-engine=pdflatex --resource-path="${ROOT_DIR}" -V geometry:margin=0.75in -o "${OUTPUT_PDF}"
else
  echo "Error: No PDF backend found." >&2
  echo "Install uv (for automatic WeasyPrint) or a TeX engine (xelatex/lualatex/pdflatex):" >&2
  echo "  macOS/Linux (uv): curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
  exit 1
fi

echo "Built ${OUTPUT_PDF}"
