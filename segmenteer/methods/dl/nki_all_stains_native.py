"""Direct NKI All-Stains reference: upstream WSI-to-TIFF inference, unchanged.

The aifocore/ahcore runtime is supplied by the official dcis-biomarkers
checkout. Its environment is kept separate from Segmenteer's shared lock.
"""
from __future__ import annotations

import importlib.util
import math
import tempfile
from pathlib import Path

import numpy as np
import tifffile

from segmenteer.benchmark.profiling import measure_phase
from segmenteer.benchmark.provenance import digest, file_digest
from segmenteer.core.base import PathSegmenter
from segmenteer.core.runtime import resolve_torch_device
from segmenteer.external_assets import require_network
from segmenteer.io.mask_store import MaskPrediction
from segmenteer.model_cache import get_method_model_dir
from segmenteer.wsi.resolution import positive, scalar_mpp, scalar_calibration_metadata

MODEL_REPO = "NKI-AI/tissue-bg-all-stains"
MODEL_FILENAME = "tissue_background_all_stains.pack"
MODEL_REVISION = "0651d8ae70798cb416e5a99ddd2f36d7e3d409a9"
MODEL_SHA256 = "23cf42a78f25d90e25a603e7c528e497adced6e73073acbc2d44c5b703ab216f"
MODEL_MPP = 12.0
TARGET_MAGNIFICATION = 10.0 / MODEL_MPP


def _runtime_source_identity() -> str:
    """Fingerprint installed upstream Python sources before resume, not model state."""
    files = {}
    for name in ("aifocore", "ahcore"):
        spec = importlib.util.find_spec(name)
        roots = list(spec.submodule_search_locations or ()) if spec else []
        if len(roots) != 1:
            raise ImportError(
                "nki-all-stains-native needs the original NKI-AI/dcis-biomarkers "
                "runtime. Use scripts/setup_nki_native.sh with a trusted upstream checkout."
            )
        root = Path(roots[0])
        sources = sorted(root.rglob("*.py"))
        if not sources:
            raise ImportError(f"No upstream Python sources found for {name}.")
        for path in sources:
            files[f"{name}/{path.relative_to(root).as_posix()}"] = file_digest(path)["sha256"]
    return digest(files)


def _verified_pack(model_path, auto_download) -> Path:
    if model_path is None:
        path = get_method_model_dir("nki-all-stains-native") / MODEL_REVISION / MODEL_FILENAME
        if not path.is_file() and auto_download:
            require_network("NKI All-Stains official pinned package", pinned=True)
            from huggingface_hub import hf_hub_download
            path = Path(hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_FILENAME,
                                       revision=MODEL_REVISION, local_dir=str(path.parent)))
    else:
        path = Path(model_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Missing official NKI model package: {path}")
    if file_digest(path)["sha256"] != MODEL_SHA256:
        raise ValueError(f"NKI official model SHA-256 mismatch: {path}")
    return path.resolve()


def _read_class_mask(path: Path) -> np.ndarray:
    """Read the original finest-resolution TIFF labels, never a thumbnail."""
    with tifffile.TiffFile(path) as tif:
        level = tif.series[0].levels[0]
        if level.axes not in ("YX", "YXS", "YXC", "YXQ"):
            raise ValueError(f"Unexpected NKI TIFF axes: {level.axes}, shape {level.shape}")
        # The upstream writer emits a singleton class-index channel; Q is
        # tifffile's unspecified axis, never a license to select a channel.
        if level.axes == "YXQ" and (len(level.shape) != 3 or level.shape[-1] != 1):
            raise ValueError(f"Ambiguous NKI TIFF axes {level.axes}, shape {level.shape}; expected a singleton class-index channel.")
        labels = level.asarray()
    if labels.ndim == 3 and labels.shape[-1] == 1:
        labels = labels[..., 0]
    if labels.ndim != 2 or not labels.size or labels.dtype.kind not in "bui":
        raise ValueError("NKI must produce a nonempty integer class-index mask.")
    if labels.min() < 0 or labels.max() > 1:
        raise ValueError("NKI mask contains unexpected labels (expected background 0, tissue 1).")
    return labels.astype(bool, copy=False)



def _compatible_scalar_interval(shape, native_shape, spacing):
    """Require both output dimensions to agree with one calibrated scalar."""
    scalar_mpp(spacing)  # Reject material anisotropy before validating rounding.
    lower, upper = min(spacing), max(spacing)
    for actual, native_size in zip(shape, native_shape):
        lower = max(lower, (actual - 1) * MODEL_MPP / native_size)
        upper = min(upper, (actual + 1) * MODEL_MPP / native_size)
    if lower > upper:
        expected = (native_shape[0] * spacing[1] / MODEL_MPP,
                    native_shape[1] * spacing[0] / MODEL_MPP)
        raise ValueError(f"NKI output grid {shape} is incompatible with full-slide 12 MPP extent {expected}.")
    return lower, upper


class NKIAllStainsNative(PathSegmenter):
    """Use the authors' full ProcessImage workflow; do not reimplement tiles."""

    @staticmethod
    def validate_reference_params(params):
        if params.get("mpp") is not None and not math.isclose(positive(params["mpp"], "mpp"), MODEL_MPP, rel_tol=0, abs_tol=1e-8):
            raise ValueError("NKI All-Stains native requires the original 12 MPP.")
        if params.get("target_magnification") is not None and not math.isclose(positive(params["target_magnification"]), TARGET_MAGNIFICATION, rel_tol=0, abs_tol=1e-10):
            raise ValueError("NKI All-Stains native requires nominal 10/12x magnification.")
        if params.get("resolution_policy") not in (None, "physical"):
            raise ValueError("NKI All-Stains native uses fixed physical resolution.")
        if params.get("min_area", 0) != 0 or params.get("min_area_um2") not in (None, 0):
            raise ValueError("NKI All-Stains native does not allow additional area filtering.")

    def __init__(self, model_path: str | None = None, device: str | None = None,
                 target_magnification: float | None = None, mpp: float | None = None,
                 resolution_policy: str = "physical", min_area: int = 0,
                 auto_download: bool = True, runtime_sha256: str | None = None,
                 reader=None):
        if target_magnification is not None and mpp is not None:
            raise ValueError("Specify target_magnification or mpp, not both.")
        self.validate_reference_params(dict(mpp=mpp, target_magnification=target_magnification,
                                            resolution_policy=resolution_policy, min_area=min_area))
        if not isinstance(auto_download, bool):
            raise ValueError("auto_download must be boolean.")
        super().__init__(min_area=0, reader=reader)
        self.target_magnification = TARGET_MAGNIFICATION
        self.resolution_policy = "physical"
        self.device = resolve_torch_device(device)
        self.model_path = str(Path(model_path).expanduser().resolve()) if model_path is not None else None
        self.auto_download = auto_download
        self.runtime_sha256 = _runtime_source_identity()
        if runtime_sha256 is not None and runtime_sha256 != self.runtime_sha256:
            raise ValueError("NKI upstream runtime differs from the saved configuration.")
        self._checkpoint_path = _verified_pack(self.model_path, self.auto_download)
        self._package = None

    @property
    def checkpoint_path(self):
        return self._checkpoint_path

    @property
    def mpp(self):
        return MODEL_MPP

    @property
    def name(self):
        return "nki-all-stains-native"

    @property
    def prediction_protocol(self):
        return "nki-upstream-tiff-mask-v1"

    def _segment_path(self, image_path, output_path):
        from aifocore.model_loader import ModelPackage
        from aifocore.segmentation import ProcessImage
        if self._package is None:
            import torch
            with measure_phase("model_initialization"):
                package = ModelPackage.from_zip(self.checkpoint_path, device=torch.device(self.device))
                if not math.isclose(float(package.config.mpp), MODEL_MPP, rel_tol=0, abs_tol=1e-8):
                    raise ValueError("Unexpected MPP in official NKI model package.")
                self._package = package
        # Delegate reading, normalization, tiling, inference, stitching and TIFF output to the upstream runtime.
        with measure_phase("algorithm"):
            ProcessImage(model_package=self._package, image_file=Path(image_path),
                         output_file=Path(output_path), create_thumbnail=False).infer_and_save()

    def segment_native(self, path):
        self.validate_reference_params(dict(target_magnification=self.target_magnification,
                                            resolution_policy=self.resolution_policy, min_area=self.min_area))
        with measure_phase("image_loading"):
            # Metadata only; upstream reads the actual slide pixels itself.
            with self.reader.open(path) as wsi:
                (width, height), spacing = self.reader.get_size_and_mpp(wsi)
            # The upstream scalar MPP API cannot represent anisotropic slides.
            scalar_mpp(spacing)
        with tempfile.TemporaryDirectory(prefix="segmenteer-nki-") as temp:
            output = Path(temp) / "mask.tiff"
            self._segment_path(path, output)
            with measure_phase("output_conversion"):
                mask = _read_class_mask(output)
        # Reject grids incompatible with the full-slide, zero-origin MaskPrediction representation.
        lower, upper = _compatible_scalar_interval(mask.shape, (height, width), spacing)
        self._last_resolution = {
            "target_magnification": TARGET_MAGNIFICATION,
            "resolution_policy": "physical", "resolved_mpp": [MODEL_MPP, MODEL_MPP],
            "scanner_mpp": list(spacing),
            "scalar_calibration": scalar_calibration_metadata(spacing),
            "compatible_upstream_scalar_mpp_interval": [lower, upper],
            "upstream_scalar_selection": "internal; output grid validated against calibrated axes",
            "effective_input_mpp": [width * spacing[0] / mask.shape[1], height * spacing[1] / mask.shape[0]],
            "effective_input_mpp_source": "inferred_from_validated_output_grid",
            "effective_mask_mpp": [width * spacing[0] / mask.shape[1], height * spacing[1] / mask.shape[0]],
        }
        return MaskPrediction(mask, width, height, spacing)

    def segment(self, path):
        raise ValueError("nki-all-stains-native requires native mask output; use --format mask.")
