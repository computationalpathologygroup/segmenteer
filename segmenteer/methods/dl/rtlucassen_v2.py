from segmenteer.benchmark.profiling import measure_phase
from pathlib import Path
import numpy as np
from segmenteer.core.base import NumpySegmenter
from segmenteer.core.runtime import resolve_torch_device
from segmenteer.model_cache import get_method_model_dir
from segmenteer.external_assets import require_network


def get_model_cache_dir() -> Path:
    return get_method_model_dir("rtlucassen")


class RTLucassenSlideSegmenterV2(NumpySegmenter):
    """SlideSegmenter with float32 normalization and optional tiled inference.

    ``tile_size`` includes the halo; both are measured in inference pixels.
    Set ``tile_size=None`` for whole-image inference. Tiled predictions may
    differ from whole-image predictions because the spatial context differs.
    """
    APPLY_TO_GRAYSCALE = False
    _DEFAULT_TARGET_MAGNIFICATION = 1.25
    _DEFAULT_RESOLUTION_POLICY = "scanner_relative"

    def __init__(
        self, mpp: float | None = 7.04, device: str | None = None, *args, tile_size: int | None = 1024, tile_halo: int = 128, model_dir: str | None = None, **kwargs
    ):
        device = resolve_torch_device(device, allow_mps=False)
        super().__init__(*args, mpp=7.04 if mpp is None else mpp, **kwargs)
        if tile_size is not None and (type(tile_size) is not int or tile_size <= 0):
            raise ValueError('tile_size must be a positive integer or None')
        if type(tile_halo) is not int or tile_halo < 0 or (tile_size is not None and 2*tile_halo >= tile_size):
            raise ValueError('tile_halo must be nonnegative and less than half the tile size')
        self.tile_size = tile_size
        self.tile_halo = tile_halo
        self.device = device
        if model_dir is not None:
            self.model_dir = str(Path(model_dir).expanduser().resolve(strict=True))
        self.segmenter = None

    @property
    def name(self) -> str:
        return "rtlucassen_v2_slidesegmenter"

    def _segment_numpy(self, image):
        """Predict a binary tissue mask, retaining only each tile's central region."""
        if self.segmenter is None:
            try:
                from slidesegmenter import SlideSegmenter
            except ImportError as exc:
                raise ImportError(
                    "slidesegmenter is required for RTLucassenSlideSegmenter. Install with: uv sync --extra rtlucassen"
                ) from exc
            cache = Path(self.model_dir) if hasattr(self, "model_dir") else get_model_cache_dir()
            has_local_weights = any(
                (path.parent / 'settings.json').is_file()
                for path in cache.rglob('model_state_dict.pth')
            )
            if not has_local_weights:
                require_network(
                    "SlideSegmenter-managed model loading (potential external fetch)",
                    pinned=False,
                )
            with measure_phase("model_initialization"):
                self.segmenter = SlideSegmenter(
                    device=self.device,
                    alternative_directory=cache,
                    pen_marking_segmentation=False,
                )
        def predict(tile):
            normalized = np.divide(tile, 255, dtype=np.float32)
            return self.segmenter.segment(normalized)["tissue"][..., 0].astype(bool, copy=False)
        if self.tile_size is None:
            return predict(image)
        h, w = image.shape[:2]
        halo = self.tile_halo
        stride = self.tile_size - 2*halo
        output = np.empty((h,w), dtype=bool)
        for y in range(0,h,stride):
            for x in range(0,w,stride):
                y1,x1 = min(h,y+stride),min(w,x+stride)
                sy,sx = max(0,y-halo),max(0,x-halo)
                tile = predict(image[sy:min(h,y1+halo),sx:min(w,x1+halo)])
                output[y:y1,x:x1] = tile[y-sy:y1-sy,x-sx:x1-sx]
        return output


