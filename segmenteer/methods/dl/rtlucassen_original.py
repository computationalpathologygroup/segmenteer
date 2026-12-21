"""Direct tissue-only integration of the upstream SlideSegmenter API."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from segmenteer.benchmark.profiling import measure_phase
from segmenteer.core.base import NumpySegmenter
from segmenteer.core.runtime import resolve_torch_device
from segmenteer.methods.dl._rtlucassen_original_assets import (
    MODEL_FOLDER, SETTINGS, WEIGHTS, cache_root, verify_assets,
)


class RTLucassenOriginalSegmenter(NumpySegmenter):
    """One upstream call per entire low-resolution RGB slide; no tiling.

    MPP is a Segmenteer sampling setting, not an upstream model parameter.
    The default uses the original scanner-relative 1.25x specification.
    """

    APPLY_TO_GRAYSCALE = False
    _DEFAULT_TARGET_MAGNIFICATION = 1.25
    _DEFAULT_RESOLUTION_POLICY = "scanner_relative"

    def __init__(
        self, mpp: float = 7.04, device: str | None = None,
        min_area: int = 0, min_area_um2: float | None = None,
        reader=None, settings_sha256: str | None = None, model_dir: str | None = None,
    ):
        # Verify the model release before prediction reuse.
        self._cache = Path(model_dir).expanduser().resolve(strict=True) if model_dir is not None else cache_root()
        if model_dir is not None:
            self.model_dir = str(self._cache)
        manifest = verify_assets(self._cache)
        actual = manifest["sha256"][SETTINGS]
        if settings_sha256 is not None and settings_sha256 != actual:
            raise ValueError("SlideSegmenter settings differ from saved configuration")
        self.settings_sha256 = actual
        self.device = resolve_torch_device(device, allow_mps=False)
        super().__init__(mpp=mpp, min_area=min_area, min_area_um2=min_area_um2, reader=reader)
        self.segmenter = None

    @property
    def checkpoint_path(self):
        return self._cache / MODEL_FOLDER / WEIGHTS

    @property
    def name(self) -> str:
        return "rtlucassen_original_slidesegmenter"

    def _segment_numpy(self, image):
        if self.segmenter is None:
            try:
                from slidesegmenter import SlideSegmenter
            except ImportError as exc:
                raise ImportError("Install SlideSegmenter with: uv sync --extra rtlucassen") from exc
            with measure_phase("model_initialization"):
                self.segmenter = SlideSegmenter(
                    model_folder=MODEL_FOLDER,
                    alternative_directory=self._cache,
                    device=self.device,
                    channels_last=True,
                    tissue_segmentation=True,
                    pen_marking_segmentation=False,
                    separate_cross_sections=False,
                )
        # Convert RGB intensities to the upstream floating-point input range.
        with measure_phase("preprocessing"):
            normalized = np.divide(image, 255, dtype=np.float32)
        with measure_phase("algorithm"):
            prediction = self.segmenter.segment(normalized)["tissue"]
        with measure_phase("output_conversion"):
            if prediction.shape != (*image.shape[:2], 1):
                raise ValueError(f"Unexpected SlideSegmenter tissue mask shape: {prediction.shape}")
            return prediction[..., 0].astype(bool, copy=False)


class SlideSegmenterNative(RTLucassenOriginalSegmenter):
    """Upstream tissue-only reference with calibrated physical sampling."""

    _DEFAULT_RESOLUTION_POLICY = "physical"
    _SUPPORTS_SCANNER_RELATIVE = True

    @staticmethod
    def validate_reference_params(params):
        if (params.get("target_magnification") not in (None, 1.25)
                or params.get("resolution_policy") not in (None, "physical", "scanner_relative")
                or params.get("mpp") not in (None, 7.04, 8.0)):
            raise ValueError("slidesegmenter-native supports 1.25x nominal (8 MPP), 7.04 MPP, or explicit scanner-relative 1.25x.")
        if params.get("mpp") is not None and (params.get("target_magnification") is not None
                or params.get("resolution_policy") == "scanner_relative"):
            raise ValueError("Specify fixed MPP or magnification, not both.")
        if params.get("min_area", 0) != 0 or params.get("min_area_um2") not in (None, 0):
            raise ValueError("slidesegmenter-native does not allow additional area filtering.")

    def __init__(self, mpp: float = 8.0, device: str | None = None,
                 min_area: int = 0, min_area_um2: float | None = None,
                 reader=None, settings_sha256: str | None = None, model_dir: str | None = None):
        self.validate_reference_params(dict(min_area=min_area, min_area_um2=min_area_um2))
        super().__init__(mpp=mpp, device=device, min_area=min_area,
                         min_area_um2=min_area_um2, reader=reader,
                         settings_sha256=settings_sha256, model_dir=model_dir)

    @property
    def name(self) -> str:
        return "slidesegmenter-native"

    @property
    def prediction_protocol(self) -> str:
        return "slidesegmenter-upstream-mask-v1"

    def segment_native(self, path):
        self.validate_reference_params(dict(
            target_magnification=self._target_magnification,
            mpp=self.mpp if self._target_magnification is None else None,
            resolution_policy=self.resolution_policy,
            min_area=self.min_area, min_area_um2=self.min_area_um2,
        ))
        return super().segment_native(path)

    def segment(self, path):
        raise ValueError("slidesegmenter-native requires native mask output; use --format mask.")
