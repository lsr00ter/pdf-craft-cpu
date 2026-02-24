"""Monkey-patches for running pdf-craft on CPU when CUDA is unavailable."""

_patches_applied = False


def apply_cpu_patches() -> None:
    """Patch PageExtractorNode to use CPU model when no CUDA is available.

    Safe to call multiple times (idempotent). Skips patching if CUDA is
    available, so GPU machines are unaffected.
    """
    global _patches_applied
    if _patches_applied:
        return
    _patches_applied = True

    import torch

    if torch.cuda.is_available():
        return

    from pathlib import Path
    from pdf_craft.pdf.page_extractor import PageExtractorNode
    from doc_page_extractor import create_page_extractor_with_model
    from pdf_craft_cpu.cpu_model import CPUDeepSeekOCRModel

    _original_get = PageExtractorNode._get_page_extractor

    def _cpu_get_page_extractor(self):
        if not self._page_extractor:
            model = CPUDeepSeekOCRModel(
                model_path=self._model_path,
                local_only=self._local_only,
                enable_devices_numbers=self._enable_devices_numbers,
            )
            self._page_extractor = create_page_extractor_with_model(model)
        return self._page_extractor

    PageExtractorNode._get_page_extractor = _cpu_get_page_extractor
