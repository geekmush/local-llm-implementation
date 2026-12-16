BUILD_DIR := build

.PHONY: all pdf clean check-tools

all: pdf

check-tools:
	@echo "Checking available build tools..."
	@echo "  pandoc     : $$(command -v pandoc || echo 'not found')"
	@echo "  uv         : $$(command -v uv || echo 'not found')"
	@echo "  weasyprint : $$(command -v weasyprint || echo 'not found')"
	@echo "  xelatex    : $$(command -v xelatex || echo 'not found')"
	@echo "  lualatex   : $$(command -v lualatex || echo 'not found')"
	@echo "  pdflatex   : $$(command -v pdflatex || echo 'not found')"

pdf:
	@bash ./scripts/build_pdf.sh

clean:
	rm -rf $(BUILD_DIR)
