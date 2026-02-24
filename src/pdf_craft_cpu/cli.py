import argparse
import sys
from pathlib import Path


def run():
    parser = argparse.ArgumentParser(
        description="Convert PDF to Markdown or EPUB (CPU-compatible)",
    )
    sub = parser.add_subparsers(dest="command")
    sub.required = True

    shared = _build_shared_parser()

    md = sub.add_parser("markdown", parents=[shared], help="Convert PDF to Markdown")
    md.add_argument(
        "--assets-path", type=Path, default=None,
        help="Directory for extracted images",
    )

    epub = sub.add_parser("epub", parents=[shared], help="Convert PDF to EPUB")
    epub.add_argument("--lang", choices=["zh", "en"], default="zh", help="Book language (default: zh)")
    epub.add_argument(
        "--table-render", choices=["html", "clipping"], default="html",
        help="Table rendering method (default: html)",
    )
    epub.add_argument(
        "--latex-render", choices=["mathml", "svg", "clipping"], default="mathml",
        help="LaTeX rendering method (default: mathml)",
    )
    epub.add_argument("--no-inline-latex", action="store_true", help="Disable inline LaTeX")
    epub.add_argument("--book-title", default=None, help="Book title metadata")
    epub.add_argument("--book-authors", nargs="+", default=None, help="Book author(s)")

    args = parser.parse_args()

    if args.command == "markdown":
        _run_markdown(args)
    elif args.command == "epub":
        _run_epub(args)


def _build_shared_parser():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("pdf_path", type=Path, help="Input PDF file")
    p.add_argument("output_path", type=Path, help="Output file path")

    ocr = p.add_argument_group("OCR options")
    ocr.add_argument("--cache", type=Path, default=None, help="Model cache directory")
    ocr.add_argument("--local-only", action="store_true", help="Use only locally cached models")
    ocr.add_argument(
        "--ocr-size", choices=["tiny", "small", "base", "large", "gundam"],
        default="gundam", help="OCR model size (default: gundam)",
    )
    ocr.add_argument("--dpi", type=int, default=None, help="PDF render DPI")
    ocr.add_argument(
        "--max-page-size", type=int, default=None,
        help="Max page image file size in bytes",
    )
    ocr.add_argument("--max-ocr-tokens", type=int, default=None, help="Total OCR token limit")
    ocr.add_argument("--max-ocr-output-tokens", type=int, default=None, help="OCR output token limit")

    content = p.add_argument_group("content options")
    content.add_argument("--includes-cover", action="store_true", help="Include cover page")
    content.add_argument("--includes-footnotes", action="store_true", help="Include footnotes")

    err = p.add_argument_group("error handling")
    err.add_argument("--ignore-pdf-errors", action="store_true", help="Skip broken PDF pages")
    err.add_argument("--ignore-ocr-errors", action="store_true", help="Skip OCR failures")

    debug = p.add_argument_group("debug options")
    debug.add_argument("--generate-plot", action="store_true", help="Save debug plot images")
    debug.add_argument("--analysing-path", type=Path, default=None, help="Analysis cache directory")

    toc = p.add_argument_group("table of contents (requires all 4 LLM flags together)")
    toc.add_argument("--toc-llm-key", default=None, help="LLM API key")
    toc.add_argument("--toc-llm-url", default=None, help="LLM API endpoint URL")
    toc.add_argument("--toc-llm-model", default=None, help="LLM model name")
    toc.add_argument("--toc-llm-encoding", default=None, help="LLM token encoding name")
    toc.add_argument("--toc-assumed", action="store_true", help="Assume TOC exists")

    return p


def _build_toc_llm(args):
    fields = [args.toc_llm_key, args.toc_llm_url, args.toc_llm_model, args.toc_llm_encoding]
    provided = [f for f in fields if f is not None]
    if not provided:
        return None
    if len(provided) != 4:
        print(
            "Error: --toc-llm-key, --toc-llm-url, --toc-llm-model, and "
            "--toc-llm-encoding must all be provided together.",
            file=sys.stderr,
        )
        sys.exit(1)
    from pdf_craft import LLM

    return LLM(
        key=args.toc_llm_key,
        url=args.toc_llm_url,
        model=args.toc_llm_model,
        token_encoding=args.toc_llm_encoding,
    )


def _run_markdown(args):
    from pdf_craft import transform_markdown

    transform_markdown(
        pdf_path=args.pdf_path,
        markdown_path=args.output_path,
        markdown_assets_path=args.assets_path,
        models_cache_path=args.cache,
        local_only=args.local_only,
        ocr_size=args.ocr_size,
        dpi=args.dpi,
        max_page_image_file_size=args.max_page_size,
        includes_cover=args.includes_cover,
        includes_footnotes=args.includes_footnotes,
        ignore_pdf_errors=args.ignore_pdf_errors,
        ignore_ocr_errors=args.ignore_ocr_errors,
        generate_plot=args.generate_plot,
        analysing_path=args.analysing_path,
        max_ocr_tokens=args.max_ocr_tokens,
        max_ocr_output_tokens=args.max_ocr_output_tokens,
        toc_llm=_build_toc_llm(args),
        toc_assumed=args.toc_assumed,
    )


def _run_epub(args):
    from pdf_craft import transform_epub
    from epub_generator import TableRender, LaTeXRender

    table_map = {"html": TableRender.HTML, "clipping": TableRender.CLIPPING}
    latex_map = {
        "mathml": LaTeXRender.MATHML,
        "svg": LaTeXRender.SVG,
        "clipping": LaTeXRender.CLIPPING,
    }
    book_meta = _build_book_meta(args)

    transform_epub(
        pdf_path=args.pdf_path,
        epub_path=args.output_path,
        models_cache_path=args.cache,
        local_only=args.local_only,
        ocr_size=args.ocr_size,
        dpi=args.dpi,
        max_page_image_file_size=args.max_page_size,
        includes_cover=args.includes_cover,
        includes_footnotes=args.includes_footnotes,
        ignore_pdf_errors=args.ignore_pdf_errors,
        ignore_ocr_errors=args.ignore_ocr_errors,
        generate_plot=args.generate_plot,
        analysing_path=args.analysing_path,
        max_ocr_tokens=args.max_ocr_tokens,
        max_ocr_output_tokens=args.max_ocr_output_tokens,
        toc_llm=_build_toc_llm(args),
        toc_assumed=args.toc_assumed,
        lan=args.lang,
        table_render=table_map[args.table_render],
        latex_render=latex_map[args.latex_render],
        inline_latex=not args.no_inline_latex,
        book_meta=book_meta,
    )


def _build_book_meta(args):
    if not args.book_title and not args.book_authors:
        return None
    from epub_generator import BookMeta

    return BookMeta(
        title=args.book_title,
        authors=args.book_authors or [],
    )
