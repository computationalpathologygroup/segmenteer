from __future__ import annotations
from pathlib import Path
from typing import Any
from segmenteer.model_cache import (
    find_local_model,
    get_method_model_dir,
)
from segmenteer.external_assets import atomic_https_download, sha256

MODEL_REPO = "RendeiroLab/LazySlide-models-gpl"
MODEL_REVISION = "60e9fe84d7543cbf249b63b7ed587b3826228985"
MODEL_PATH = "PathProfiler/pathprofiler_tissue_seg_jit.pt"
MODEL_SHA256 = "bcc3559f74ef5f7ed37a788c7173810305d6d690db6c71d1eb61167f2599616f"

_TRIDENT_IMPORT_ERROR: Exception | None = None
try:
    from trident.segmentation_models.load import (
        SegmentationModel as _TridentSegmentationModel,
    )

    _TRIDENT_AVAILABLE = True
except Exception as exc:
    _TridentSegmentationModel = object
    _TRIDENT_AVAILABLE = False
    _TRIDENT_IMPORT_ERROR = exc
_TORCH_IMPORT_ERROR: Exception | None = None
try:
    import torch
    from torch import nn
    from torchvision import transforms

    _TORCH_AVAILABLE = True
except Exception as exc:
    _TORCH_AVAILABLE = False
    _TORCH_IMPORT_ERROR = exc


def get_model_cache_dir() -> Path:
    return get_method_model_dir("pathprofiler")


def prepare_pathprofiler_checkpoint(checkpoint_path=None) -> Path:
    """Use the original LazySlide TorchScript export, including in offline images."""
    if checkpoint_path is not None:
        from segmenteer.model_cache import local_checkpoint
        return local_checkpoint(checkpoint_path, MODEL_SHA256)
    filename = Path(MODEL_PATH).name
    existing = find_local_model("pathprofiler", filename)
    if existing is not None:
        if sha256(existing) != MODEL_SHA256:
            raise ValueError(f"TRIDENT PathProfiler checkpoint SHA-256 mismatch: {existing}")
        return existing
    return atomic_https_download(
        f"https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REVISION}/{MODEL_PATH}",
        get_model_cache_dir() / filename,
        asset="TRIDENT PathProfiler official LazySlide TorchScript checkpoint",
        expected_sha256=MODEL_SHA256,
    )


class LIBTRIDENTPathProfilerSegmenter(_TridentSegmentationModel):
    def __init__(self, checkpoint_path=None, **build_kwargs: Any):
        if not _TRIDENT_AVAILABLE or not _TORCH_AVAILABLE:
            cause = _TRIDENT_IMPORT_ERROR or _TORCH_IMPORT_ERROR
            raise ImportError(
                "TRIDENTPathProfilerSegmenter requires Torch, torchvision, and Trident. Run: uv sync --extra pathprofiler"
            ) from cause
        self.checkpoint_path = checkpoint_path
        super().__init__(**build_kwargs)

    def _build(self) -> tuple[nn.Module, transforms.Compose]:
        weights_path = prepare_pathprofiler_checkpoint(self.checkpoint_path)
        model = torch.jit.load(str(weights_path), map_location="cpu")
        model.eval()
        self.input_size = 512
        self.precision = torch.float32
        self.target_mag = 2.5
        eval_transforms = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ]
        )
        return (model, eval_transforms)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        if image.ndim != 4:
            raise ValueError(
                f"Input must be 4D (batch, channels, height, width), got {image.shape}"
            )
        logits = self.model(image)
        if isinstance(logits, (tuple, list)):
            logits = logits[0]
        if logits.ndim != 4 or logits.shape[1] < 2:
            raise ValueError(
                "PathProfiler checkpoint must return class logits shaped (batch, >=2, height, width)."
            )
        probabilities = torch.softmax(logits, dim=1)
        return (probabilities[:, 1] > self.confidence_thresh).to(torch.uint8)
