# pdf-craft-cpu

A CLI tool that runs [pdf-craft](https://github.com/oomol-lab/pdf-craft) on **CPU-only machines** -- no CUDA or GPU required.

## What This Project Does

[pdf-craft](https://github.com/oomol-lab/pdf-craft) converts scanned-book PDFs into Markdown and EPUB using [DeepSeek OCR](https://github.com/deepseek-ai/DeepSeek-OCR). It handles tables, formulas, footnotes, images, and auto-generates table of contents. However, pdf-craft requires a CUDA-capable GPU for OCR inference.

**pdf-craft-cpu** removes that barrier by:

- Monkey-patching the OCR model loader to run DeepSeek OCR entirely in `float32` on CPU
- Wrapping all of pdf-craft's conversion features behind a simple CLI
- Automatically detecting whether CUDA is available -- GPU machines are unaffected

This lets you convert PDFs on laptops, CI servers, or any machine without a GPU.

## Installation

Requires Python 3.13+ and [Poppler](https://poppler.freedesktop.org/) for PDF parsing.

```shell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install pdf-craft>=1.0.11
pip install -e .
```

## Usage

### Convert PDF to Markdown

```shell
pdf-craft-cpu markdown input.pdf output.md
```

With options:

```shell
pdf-craft-cpu markdown input.pdf output.md \
  --assets-path images/ \
  --cache ./models \
  --ocr-size base \
  --includes-footnotes \
  --dpi 300
```

### Convert PDF to EPUB

```shell
pdf-craft-cpu epub input.pdf output.epub
```

With options:

```shell
pdf-craft-cpu epub input.pdf output.epub \
  --lang en \
  --book-title "My Book" \
  --book-authors "Author One" "Author Two" \
  --table-render html \
  --latex-render mathml \
  --includes-cover
```

## CLI Reference

### Shared Options (both commands)

| Flag | Description | Default |
|---|---|---|
| `pdf_path` | Input PDF file (positional) | required |
| `output_path` | Output file path (positional) | required |
| `--cache` | Model cache directory | system default |
| `--local-only` | Use only locally cached models | off |
| `--ocr-size` | OCR model size: `tiny`, `small`, `base`, `large`, `gundam` | `gundam` |
| `--dpi` | PDF render DPI | auto |
| `--max-page-size` | Max page image file size (bytes) | unlimited |
| `--max-ocr-tokens` | Total OCR token limit | unlimited |
| `--max-ocr-output-tokens` | OCR output token limit | unlimited |
| `--includes-cover` | Include cover page | off |
| `--includes-footnotes` | Include footnotes | off |
| `--ignore-pdf-errors` | Skip broken PDF pages | off |
| `--ignore-ocr-errors` | Skip OCR failures | off |
| `--generate-plot` | Save debug plot images | off |
| `--analysing-path` | Analysis cache directory | none |
| `--toc-llm-key` | LLM API key (requires all 4 LLM flags) | none |
| `--toc-llm-url` | LLM API endpoint URL | none |
| `--toc-llm-model` | LLM model name | none |
| `--toc-llm-encoding` | LLM token encoding name | none |
| `--toc-assumed` | Assume TOC pages exist | off |

### Markdown-specific

| Flag | Description |
|---|---|
| `--assets-path` | Directory for extracted images |

### EPUB-specific

| Flag | Description | Default |
|---|---|---|
| `--lang` | Book language (`zh`, `en`) | `zh` |
| `--table-render` | Table rendering: `html`, `clipping` | `html` |
| `--latex-render` | LaTeX rendering: `mathml`, `svg`, `clipping` | `mathml` |
| `--no-inline-latex` | Disable inline LaTeX | off |
| `--book-title` | Book title metadata | none |
| `--book-authors` | Book author(s) | none |

## How CPU Mode Works

On startup, `pdf-craft-cpu` checks for CUDA availability via PyTorch. If no GPU is found, it patches `pdf-craft`'s internal `PageExtractorNode` to use a custom `CPUDeepSeekOCRModel` that:

1. Loads the DeepSeek OCR model in `float32` (instead of `bfloat16`)
2. Converts all model parameters to `float32`
3. Forces CPU-safe generation settings (disables sampling, limits token output)

If CUDA **is** available, no patches are applied and pdf-craft runs with full GPU acceleration as normal.

## Performance Note

CPU inference is significantly slower than GPU. For best results on CPU:

- Use a smaller OCR model (`--ocr-size tiny` or `--ocr-size small`)
- Lower DPI (`--dpi 150`)
- Process shorter documents

## Acknowledgments

- [pdf-craft](https://github.com/oomol-lab/pdf-craft) by oomol-lab
- [DeepSeek OCR](https://github.com/deepseek-ai/DeepSeek-OCR)
- [doc-page-extractor](https://github.com/Moskize91/doc-page-extractor)

## License

This project is licensed under the MIT License. See the [LICENSE](./LICENSE) file for details.
