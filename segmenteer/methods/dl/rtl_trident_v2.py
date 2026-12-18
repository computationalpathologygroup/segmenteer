from pathlib import Path
from typing import Any
from segmenteer.core.runtime import resolve_torch_device
from segmenteer.methods.dl._rtlucassen_original_assets import MODEL_FOLDER, cache_root
from segmenteer.methods.dl._trident_assets import prepare_slidesegmenter_checkpoint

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
    return cache_root()


class LIBTRIDENTRTLucassenSlideSegmenterSegmenterV2(_TridentSegmentationModel):
    """TRIDENT adapter for SlideSegmenter at 1.25x magnification."""
    def __init__(self, model_dir=None, **build_kwargs: Any):
        if not _TRIDENT_AVAILABLE or not _TORCH_AVAILABLE:
            cause = _TRIDENT_IMPORT_ERROR or _TORCH_IMPORT_ERROR
            raise ImportError(
                "TRIDENT SlideSegmenter requires Torch, torchvision, and Trident. Run: uv sync --extra rtlucassen"
            ) from cause
        self.model_dir = model_dir
        super().__init__(**build_kwargs)

    def _build(self) -> tuple[nn.Module, transforms.Compose]:
        cache = prepare_slidesegmenter_checkpoint(self.model_dir)
        from slidesegmenter import SlideSegmenter

        self.segmenter = SlideSegmenter(
            device="cpu",  # TRIDENT moves the model to its selected device
            alternative_directory=cache,
            model_folder=MODEL_FOLDER,
            pen_marking_segmentation=False,
            channels_last=False,
        )
        model = self.segmenter.model
        self.input_size = 512
        self.precision = torch.float32
        self.target_mag = 1.25
        eval_transforms = transforms.Compose([transforms.ToTensor()])
        return (model, eval_transforms)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """Return CPU uint8 masks using serial patch inference on the model device."""
        if image.ndim != 4:
            raise ValueError(
                f"Input must be 4D (batch, channels, height, width), got {image.shape}"
            )
        self.segmenter.device = next(self.segmenter.model.parameters()).device
        out = torch.empty((image.shape[0], image.shape[2], image.shape[3]), dtype=torch.uint8)
        for i, item in enumerate(image):
            out[i, ...] = torch.as_tensor(
                data=self.segmenter.segment(item.cpu())["tissue"][0, ...],
                dtype=torch.bool,
            )
        return out
