from pathlib import Path
from typing import Iterable

from huggingface_hub import snapshot_download
from readerwriterlock import rwlock


_MODEL_NAME = "deepseek-ai/DeepSeek-OCR"


class CPUDeepSeekOCRModel:
    """DeepSeekOCRModel Protocol implementation for CPU (no CUDA)."""

    def __init__(
        self,
        model_path: Path | None,
        local_only: bool,
        enable_devices_numbers: Iterable[int] | None = None,
    ) -> None:
        if local_only and model_path is None:
            raise ValueError(
                "model_path must be provided when local_only is True"
            )
        self._rwlock = rwlock.RWLockFair()
        self._model_path = model_path
        self._local_only = local_only
        self._model = None
        self._tokenizer = None

    def download(self, revision: str | None) -> None:
        with self._rwlock.gen_wlock():
            snapshot_download(
                repo_id=_MODEL_NAME,
                repo_type="model",
                revision=revision,
                force_download=True,
                cache_dir=self._cache_dir(),
            )

    def load(self) -> None:
        self._ensure_models()

    def unload(self) -> None:
        with self._rwlock.gen_wlock():
            self._model = None
            self._tokenizer = None

    def generate(
        self,
        prompt: str,
        image_path: Path,
        output_path: Path,
        size,
        context,
        device_number: int | None,
    ) -> str:
        from doc_page_extractor.injection import InferWithInterruption

        model, tokenizer = self._ensure_models()
        size_config = _get_size_config(size)

        with self._rwlock.gen_rlock():
            with InferWithInterruption(model, context) as infer:
                return infer(
                    tokenizer,
                    prompt=prompt,
                    image_file=str(image_path),
                    output_path=str(output_path),
                    base_size=size_config["base_size"],
                    image_size=size_config["image_size"],
                    crop_mode=size_config["crop_mode"],
                    save_results=True,
                    test_compress=True,
                    eval_mode=True,
                )

    def _ensure_models(self):
        import torch
        from transformers import AutoModel, AutoTokenizer
        from doc_page_extractor.injection import preprocess_model

        with self._rwlock.gen_rlock():
            if self._model is not None:
                return self._model, self._tokenizer

        with self._rwlock.gen_wlock():
            if self._model is not None:
                return self._model, self._tokenizer

            name_or_path, cache_dir = self._resolve_model_path()

            self._tokenizer = AutoTokenizer.from_pretrained(
                pretrained_model_name_or_path=name_or_path,
                trust_remote_code=True,
                cache_dir=cache_dir,
                local_files_only=self._local_only,
            )

            model = AutoModel.from_pretrained(
                pretrained_model_name_or_path=name_or_path,
                _attn_implementation="eager",
                trust_remote_code=True,
                use_safetensors=True,
                cache_dir=cache_dir,
                local_files_only=self._local_only,
                torch_dtype=torch.float32,
            )
            model = model.to(torch.float32)
            _convert_all_params_to_float32(model)
            _wrap_infer_for_cpu(model)
            self._model = preprocess_model(model)
            return self._model, self._tokenizer

    def _resolve_model_path(self) -> tuple[str, str | None]:
        if self._local_only:
            path = self._find_pretrained_path()
            if path is None:
                raise ValueError(
                    f"Local model not found at {self._model_path}. "
                    f"Please run download first."
                )
            return path, None
        return _MODEL_NAME, self._cache_dir()

    def _cache_dir(self) -> str | None:
        if self._model_path is not None:
            return str(self._model_path)
        return None

    def _find_pretrained_path(self) -> str | None:
        assert self._model_path is not None
        cache_model_dir = (
            self._model_path / "models--deepseek-ai--DeepSeek-OCR"
        )
        if not cache_model_dir.exists():
            return None
        ref_file = cache_model_dir / "refs" / "main"
        if ref_file.exists() and ref_file.is_file():
            snapshot_hash = ref_file.read_text().strip()
            snapshot_path = cache_model_dir / "snapshots" / snapshot_hash
            if snapshot_path.exists() and snapshot_path.is_dir():
                return str(snapshot_path)
        snapshots_dir = cache_model_dir / "snapshots"
        if not snapshots_dir.exists():
            return None
        snapshot_dirs = [d for d in snapshots_dir.iterdir() if d.is_dir()]
        if not snapshot_dirs:
            return None
        latest = max(snapshot_dirs, key=lambda d: d.stat().st_mtime)
        return str(latest)


def _convert_all_params_to_float32(model) -> None:
    import torch

    for param in model.parameters():
        if param.dtype == torch.bfloat16:
            param.data = param.data.to(torch.float32)


def _wrap_infer_for_cpu(model) -> None:
    """Wrap model.infer() to replace all .cuda() calls with CPU tensors.

    The upstream DeepSeek-OCR infer() hardcodes .cuda() on every tensor
    before calling generate(). We intercept by temporarily making
    Tensor.cuda() a no-op (returns self on CPU) and disabling the CUDA
    autocast context.
    """
    import contextlib
    import torch

    original_infer = model.infer

    def cpu_safe_infer(*args, **kwargs):
        original_cuda = torch.Tensor.cuda
        original_autocast = torch.autocast
        original_to = torch.Tensor.to

        torch.Tensor.cuda = lambda self, *a, **kw: self
        torch.autocast = lambda *a, **kw: contextlib.nullcontext()

        def _to_no_bf16(self, *a, **kw):
            if a and a[0] is torch.bfloat16:
                a = (torch.float32,) + a[1:]
            if kw.get("dtype") is torch.bfloat16:
                kw["dtype"] = torch.float32
            return original_to(self, *a, **kw)

        torch.Tensor.to = _to_no_bf16

        try:
            return original_infer(*args, **kwargs)
        finally:
            torch.Tensor.cuda = original_cuda
            torch.autocast = original_autocast
            torch.Tensor.to = original_to

    model.infer = cpu_safe_infer


_SIZE_CONFIGS = {
    "tiny": {"base_size": 512, "image_size": 512, "crop_mode": False},
    "small": {"base_size": 640, "image_size": 640, "crop_mode": False},
    "base": {"base_size": 1024, "image_size": 1024, "crop_mode": False},
    "large": {"base_size": 1280, "image_size": 1280, "crop_mode": False},
    "gundam": {"base_size": 1024, "image_size": 640, "crop_mode": True},
}


def _get_size_config(size: str) -> dict:
    if size not in _SIZE_CONFIGS:
        raise ValueError(f"Unknown size: {size}")
    return _SIZE_CONFIGS[size]
