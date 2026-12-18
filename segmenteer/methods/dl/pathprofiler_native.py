"""Original PathProfiler tissue segmentation (not the LazySlide/TRIDENT export).

The authors publish a script rather than an installable inference API. Load its
unchanged TilePrediction implementation from a trusted local checkout, reuse
its model, and apply the final cleanup from its main() before lossless storage.
"""
from __future__ import annotations

import hashlib
import inspect
import logging
import traceback
from threading import RLock
import os
import runpy
import sys
from pathlib import Path

import numpy as np

from segmenteer.model_cache import prepared_value
from segmenteer.benchmark.profiling import measure_phase
from segmenteer.benchmark.provenance import digest, file_digest
from segmenteer.core.base import PathSegmenter
from segmenteer.core.runtime import resolve_torch_device
from segmenteer.io.mask_store import MaskPrediction
from segmenteer.model_cache import get_method_model_dir
from segmenteer.wsi.resolution import positive

MODEL_FILENAME = "checkpoint_ts.pth"
UPSTREAM_REPOSITORY = "https://github.com/MaryamHaghighat/PathProfiler"
OFFICIAL_CHECKPOINT_URL = "https://drive.google.com/file/d/1otWor5WnaJ4W9ynTOF1XS755CsxEa4qj/view"
_READER_LOCK = RLock()


def _source_identity(root: Path) -> str:
    required = ("tissue-segmentation/run.py", "tissue-segmentation/unet.py", "common/wsi_reader.py")
    if not all((root / p).is_file() for p in required):
        raise FileNotFoundError(f"Expected a trusted original PathProfiler checkout at {root}; see {UPSTREAM_REPOSITORY}.")
    files = sorted(p for directory in ("tissue-segmentation", "common")
                   for p in (root / directory).rglob("*.py") if p.is_file())
    return digest({p.relative_to(root).as_posix(): file_digest(p)["sha256"] for p in files})


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _check_import_origins(root: Path) -> None:
    # Isolate the upstream top-level unet and common module imports.
    for name, module in tuple(sys.modules.items()):
        if name != "unet" and name != "common" and not name.startswith("common."):
            continue
        locations = []
        if getattr(module, "__file__", None):
            locations.append(module.__file__)
        locations.extend(getattr(module, "__path__", ()))
        if not locations or not all(Path(p).resolve().is_relative_to(root) for p in locations):
            raise RuntimeError(f"Conflicting Python module {name!r}; run PathProfiler in a fresh process.")


def _load_upstream(root: Path, checkpoint: Path, magnification: float, device: str) -> dict:
    """Import the upstream script without invoking its CLI.

    Restore command-line arguments and CUDA environment variables after import.
    Inference uses one configuration per process.
    """
    _check_import_origins(root)
    script = root / "tissue-segmentation" / "run.py"
    old_argv, old_path = sys.argv, sys.path[:]
    keys = ("CUDA_DEVICE_ORDER", "CUDA_VISIBLE_DEVICES")
    old_env = {key: os.environ.get(key) for key in keys}
    gpu_id = (old_env["CUDA_VISIBLE_DEVICES"] or "0") if device.startswith("cuda") else ""
    try:
        sys.argv = [str(script), "--slide_dir", str(root), "--save_folder", str(root),
                    "--model", str(checkpoint), "--mask_magnification", str(magnification),
                    "--gpu_id", gpu_id]
        sys.path[:0] = [str(script.parent), str(root)]
        upstream = runpy.run_path(str(script), run_name="_segmenteer_pathprofiler_upstream")
        _check_import_origins(root)
        return upstream
    finally:
        sys.argv = old_argv
        sys.path[:] = old_path
        for key, value in old_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _require_device(device: str, torch) -> None:
    # Upstream inference uses patches.cuda() and DataParallel across visible GPUs.
    if device == "cpu":
        if torch.cuda.is_available():
            raise RuntimeError("For PathProfiler CPU inference on a CUDA host, start with CUDA_VISIBLE_DEVICES='' so upstream uses CPU.")
    elif device in ("cuda", "cuda:0"):
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1 or torch.cuda.current_device() != 0:
            raise RuntimeError("PathProfiler native CUDA requires exactly one visible GPU (logical cuda:0). Set CUDA_VISIBLE_DEVICES before launching.")
    else:
        raise ValueError("PathProfiler native supports CPU or one visible CUDA GPU, not MPS.")


class PathProfilerNative(PathSegmenter):
    """Original script's U-Net, patch pipeline, and intrinsic final cleanup."""

    @staticmethod
    def validate_reference_params(params):
        if positive(params.get("target_magnification", 1.25)) not in (1.25, 2.5):
            raise ValueError("Original PathProfiler supports 1.25x (default) or 2.5x only.")
        if any(params.get(k) is not None for k in ("mpp", "target_mag", "resolution_policy")):
            raise ValueError("PathProfiler native uses the original scanner-MPP-to-objective mapping, not a fixed MPP override.")
        if params.get("min_area", 0) != 0 or params.get("min_area_um2") not in (None, 0):
            raise ValueError("PathProfiler native prohibits additional area filtering.")
        if str(params.get("device", "")).lower() == "mps":
            raise ValueError("PathProfiler native does not support MPS.")
        if params.get("batch_size", 32) != 32 or params.get("tile_size", 512) != 512:
            raise ValueError("PathProfiler native retains upstream defaults (batch_size=32, tile_size=512).")

    def __init__(self, upstream_root: str | None = None, checkpoint_path: str | None = None,
                 checkpoint_sha256: str | None = None, runtime_sha256: str | None = None,
                 target_magnification: float = 1.25, device: str | None = None,
                 min_area: int = 0, reader=None):
        self.validate_reference_params(dict(target_magnification=target_magnification, device=device, min_area=min_area))
        super().__init__(min_area=0, reader=reader)
        cache = get_method_model_dir("pathprofiler-native")
        self.upstream_root = str(Path(upstream_root or os.environ.get("PATHPROFILER_ROOT") or cache / "upstream").expanduser().resolve())
        self.checkpoint_path = str(Path(checkpoint_path or os.environ.get("PATHPROFILER_CHECKPOINT") or cache / MODEL_FILENAME).expanduser().resolve())
        self.checkpoint_sha256 = str(checkpoint_sha256 or prepared_value('pathprofiler-native', 'PATHPROFILER_CHECKPOINT_SHA256', '')).lower()
        if len(self.checkpoint_sha256) != 64 or any(c not in "0123456789abcdef" for c in self.checkpoint_sha256):
            raise ValueError("Supply a trusted SHA-256 for the authors' original PathProfiler checkpoint via PATHPROFILER_CHECKPOINT_SHA256 or checkpoint_sha256; no unverified download or LazySlide substitute.")
        self.runtime_sha256 = _source_identity(Path(self.upstream_root))
        if runtime_sha256 is not None and runtime_sha256 != self.runtime_sha256:
            raise ValueError("PathProfiler upstream runtime differs from the saved configuration.")
        self._verify_checkpoint()
        self.target_magnification = float(target_magnification)
        self.device = resolve_torch_device(device, allow_mps=False)
        if self.device not in ("cpu", "cuda", "cuda:0"):
            raise ValueError("PathProfiler native supports CPU or one visible CUDA GPU, not MPS.")
        self._upstream = None
        self._predictor = None
        self._model = None

    @property
    def name(self):
        return "pathprofiler-native"

    @property
    def prediction_protocol(self):
        return "pathprofiler-upstream-tissue-mask-v1"

    @property
    def resolution_policy(self):
        return "upstream_rounded_objective"

    def _verify_checkpoint(self):
        path = Path(self.checkpoint_path)
        if not path.is_file():
            raise FileNotFoundError(f"Missing original PathProfiler checkpoint: {path}. Authors' download: {OFFICIAL_CHECKPOINT_URL}")
        if _sha256(path) != self.checkpoint_sha256:
            raise ValueError(f"PathProfiler checkpoint SHA-256 mismatch: {path}")

    def _get_predictor(self):
        if self._predictor is None:
            import torch
            with measure_phase("model_initialization"):
                _require_device(self.device, torch)
                if _source_identity(Path(self.upstream_root)) != self.runtime_sha256:
                    raise ValueError("PathProfiler upstream runtime changed after configuration.")
                self._verify_checkpoint()
                upstream = _load_upstream(Path(self.upstream_root), Path(self.checkpoint_path), self.target_magnification, self.device)
                _require_device(self.device, torch)
                # Same model and strict state-dict loading as upstream main().
                # Explicit safe tensor-only loading avoids executing pickle code.
                net = torch.nn.DataParallel(upstream["UNet"]()).to(torch.device(self.device))
                checkpoint = torch.load(self.checkpoint_path, map_location=self.device, weights_only=True)
                net.load_state_dict(checkpoint["state_dict"], strict=True)
                net.eval()
                args = upstream["args"]
                if args.mask_magnification != self.target_magnification or args.tile_size != 512 or args.batch_size != 32:
                    raise ValueError("PathProfiler runtime defaults differ from the audited original script.")
                predictor = upstream["TilePrediction"](patch_size=args.tile_size, subdivisions=2.0,
                                                      pred_model=net, batch_size=args.batch_size, workers=0)
                self._upstream, self._model, self._predictor = upstream, net, predictor
        return self._predictor

    def _run_prediction(self, path, predictor, selector, *, fallback_reason=None, fallback_traceback=None):
        # Both metadata and the upstream predictor must use the same reader.
        with measure_phase("image_loading"):
            reader_class = selector(str(path))
            slide = reader_class(str(path))
            try:
                width, height = map(int, slide.level_dimensions[0])
                spacing = tuple(positive(float(v), "scanner MPP") for v in slide.mpp)
            finally:
                slide.close()
            if len(spacing) != 2 or width <= 0 or height <= 0:
                raise ValueError("Invalid PathProfiler WSI geometry.")
            objective = {0.25: 40, 0.5: 20, 1.0: 10}.get(0.25 * round(spacing[0] / 0.25))
            if objective is None:
                raise ValueError("Scanner MPP is unsupported by the original PathProfiler objective mapping.")
            downsample = objective / self.target_magnification
            expected = (int(np.round(height / downsample)), int(np.round(width / downsample)))
            if min(expected) <= 0:
                raise ValueError("Invalid PathProfiler prediction grid.")
            self._last_resolution = {
                "target_magnification": self.target_magnification,
                "resolution_policy": self.resolution_policy,
                "upstream_inferred_objective": objective,
                "scanner_mpp": list(spacing),
                "resolved_mpp": [v * downsample for v in spacing],
                "effective_input_mpp": [width * spacing[0] / expected[1], height * spacing[1] / expected[0]],
                "effective_input_mpp_source": "upstream_same_grid_prediction",
                "upstream_reader": reader_class.__name__,
            }
            if fallback_reason is not None:
                self._last_resolution['reader_fallback_reason'] = fallback_reason
                self._last_resolution['reader_fallback_traceback'] = fallback_traceback
        import torch
        with measure_phase("algorithm"), torch.no_grad():
            labels = np.asarray(predictor.run(str(path)))
        return labels, expected, width, height, spacing

    def _predict_with_reader_fallback(self, path, predictor):
        selector = self._upstream['get_reader_impl']
        with _READER_LOCK:
            try:
                return self._run_prediction(path, predictor, selector)
            except (RuntimeError, ValueError) as original:
                if (Path(path).suffix.lower() not in ('.tif', '.tiff')
                        or 'incompatible keyframe' not in str(original).casefold()):
                    raise
                # The original repository already provides OpenSlideReader.
                # Temporarily select that reader for this slide only; the upstream
                # files, TilePrediction methods, and model remain unmodified.
                openslide_reader = selector.__globals__.get('OpenSlideReader')
                read_data = getattr(predictor, '_read_data', None)
                if openslide_reader is None or read_data is None:
                    raise
                namespace = getattr(read_data, "__func__", read_data).__globals__
                previous = namespace['get_reader_impl']
                def fallback(_filename):
                    return openslide_reader
                reason = f'{type(original).__name__}: {original}'
                original_traceback = traceback.format_exc()
                self._last_resolution = dict(getattr(self, '_last_resolution', None) or {},
                                             reader_fallback_reason=reason, reader_fallback_traceback=original_traceback)
                logging.getLogger(__name__).warning('PathProfiler TIFF read failed for %s (%s); retrying with upstream OpenSlideReader.', path, reason)
                namespace['get_reader_impl'] = fallback
                try:
                    return self._run_prediction(path, predictor, fallback, fallback_reason=reason,
                                                fallback_traceback=original_traceback)
                except Exception as retry_error:
                    retry_error.add_note('PathProfiler upstream OpenSlideReader retry also failed after: ' + reason)
                    raise retry_error from original
                finally:
                    namespace['get_reader_impl'] = previous

    def segment_native(self, path):
        self.validate_reference_params(dict(target_magnification=self.target_magnification, min_area=self.min_area, device=self.device))
        predictor = self._get_predictor()
        upstream = self._upstream
        labels, expected, width, height, spacing = self._predict_with_reader_fallback(path, predictor)
        with measure_phase("output_conversion"):
            if labels.ndim != 2 or labels.shape != expected or labels.dtype != np.uint8 or not labels.size or not np.isin(labels, (0, 255)).all():
                raise ValueError(f"Unexpected PathProfiler prediction grid/labels: {labels.shape}; expected {expected} and uint8 0/255.")
        with measure_phase("native_postprocessing"):
            # Apply the original run.py main() cleanup without a PNG round trip.
            remove = upstream["remove_small_objects"]
            # Translate exclusive min_size to inclusive max_size for scikit-image 0.26.
            if "max_size" in inspect.signature(remove).parameters:
                mask = remove(labels == 255, max_size=50**2 - 1)
            else:
                mask = remove(labels == 255, 50**2)
        with measure_phase("output_conversion"):
            if mask.dtype != np.bool_ or mask.shape != labels.shape:
                raise ValueError("Invalid PathProfiler final binary mask.")
            self._last_resolution['effective_mask_mpp'] = [width * spacing[0] / mask.shape[1], height * spacing[1] / mask.shape[0]]
            return MaskPrediction(mask, width, height, spacing)

    def segment(self, path):
        raise ValueError("pathprofiler-native requires native mask output; use --format mask.")

    def _segment_path(self, image_path, output_path):
        raise ValueError("pathprofiler-native stores the upstream binary mask directly, not an intermediate file.")
