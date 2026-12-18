from __future__ import annotations
import functools
import importlib
import inspect
import math
import os
import tempfile
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from contextlib import ExitStack
from enum import Enum
try:
    from enum import StrEnum
except ImportError:  # Python 3.10 in the isolated original GrandQC runtime
    class StrEnum(str, Enum):
        __str__ = str.__str__
from pathlib import Path
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Protocol, Union
import geojson
import numpy as np
import numpy.typing as npt
import skimage
import yaml
from skimage.color import rgb2gray
from segmenteer.core.runtime import resolve_torch_device
from segmenteer.benchmark.profiling import measure_phase
from segmenteer.core.utils import mask_to_geojson, MASK_POLYGONIZATION_PROTOCOL
from segmenteer.wsi.reader import NativeWSIReader
from segmenteer.wsi.resolution import (PHYSICAL, SCANNER_RELATIVE, TRIDENT_DEFAULTS,
    positive, validate_policy, nominal_mpp, nominal_magnification, resolve_target_mpp, scalar_mpp)


def _reader_backend_from_env() -> "WSIBackend":
    raw = os.environ.get("WSI_READER", WSIBackend.AUTO.value).casefold().strip()
    try:
        return WSIBackend(raw)
    except ValueError as exc:
        allowed = ", ".join((item.value for item in WSIBackend))
        raise ValueError(
            f"Unsupported WSI_READER={raw!r}. Use one of: {allowed}."
        ) from exc


def get_wsi_reader(
    backend: "WSIBackend | str | None" = None,
    native_mpp: float | tuple[float, float] | None = None,
) -> NativeWSIReader:
    selected = (
        _reader_backend_from_env() if backend is None else WSIBackend(str(backend))
    )
    return NativeWSIReader(selected.value, fallback_mpp=native_mpp)


__all__ = [
    "Segmenter",
    "NumpySegmenter",
    "PathSegmenter",
    "SegmentationResult",
    "WSIBackend",
    "WSI_READER",
    "get_wsi_reader",
    "load_segmenter",
    "segmenter_config_dict",
]


class WSIBackend(StrEnum):
    AUTO = "auto"
    OPENSLIDE = "openslide"
    TIFFFILE = "tifffile"


WSI_READER = _reader_backend_from_env()
_SKIP_ATTRS: frozenset[str] = frozenset(
    {"reader", "to_gray_func", "results", "segmenter", "segmenter_func"}
)


def _get_version() -> str:
    try:
        from importlib.metadata import PackageNotFoundError, version

        try:
            return version("segmenteer")
        except PackageNotFoundError:
            pass
    except ImportError:
        pass
    return "unknown"


def _yaml_safe_value(value: Any) -> Any:
    if isinstance(value, Enum):
        return _yaml_safe_value(value.value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Mapping):
        return {str(key): _yaml_safe_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_yaml_safe_value(item) for item in value]
    type_name = type(value).__name__
    module_name = type(value).__module__
    if type_name == "device" and module_name.startswith("torch"):
        return str(value)
    return str(value)


def segmenter_config_dict(segmenter: Any) -> dict:
    cls = type(segmenter)
    params = {
        key: _yaml_safe_value(value)
        for key, value in vars(segmenter).items()
        if not key.startswith("_") and key not in _SKIP_ATTRS and (not callable(value))
    }
    if isinstance(segmenter, NumpySegmenter) and segmenter._target_magnification is not None:
        params.pop("mpp", None)
        params["target_magnification"] = segmenter.target_magnification
        params["resolution_policy"] = segmenter.resolution_policy
    return {
        "class": f"{cls.__module__}.{cls.__qualname__}",
        "params": params,
        "segmenteer_version": _get_version(),
    }


def _read_config(config_path: Path | str) -> dict:
    return yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))


def load_segmenter(config_path: Path | str, reader: Any | None = None):
    cfg = _read_config(config_path)
    class_path = cfg["class"]
    params: dict = dict(cfg.get("params") or {})
    module_name, cls_name = class_path.rsplit(".", 1)
    cls = getattr(importlib.import_module(module_name), cls_name)
    if reader is not None:
        params["reader"] = reader
    return cls(**params)


def _wrap_init_with_config(cls: type) -> None:
    orig_init = cls.__init__

    @functools.wraps(orig_init)
    def __init__(self, *args, config=None, **kwargs):
        if config is not None:
            yaml_params = _read_config(config).get("params") or {}
            kwargs = {**yaml_params, **kwargs}
        start = time.perf_counter()
        # Translate resolution before constructor validation; per-slide resolution is excluded from static configuration.
        if isinstance(self, NumpySegmenter) and not getattr(self, "_resolution_init_active", False):
            mag = kwargs.pop("target_magnification", None)
            policy = kwargs.pop("resolution_policy", None)
            bound = inspect.signature(orig_init).bind_partial(self, *args, **kwargs)
            explicit_mpp = bound.arguments.get("mpp", kwargs.get("mpp")) is not None
            if mag is not None and explicit_mpp:
                raise ValueError("Specify target_magnification or mpp, not both.")
            if mag is None and not explicit_mpp:
                mag = self._DEFAULT_TARGET_MAGNIFICATION
            if policy is not None:
                validate_policy(policy)
            if mag is None and policy is not None and policy != PHYSICAL:
                raise ValueError("Scanner-relative policy requires target_magnification.")
            if mag is not None:
                mag = positive(mag)
                policy = validate_policy(policy or self._DEFAULT_RESOLUTION_POLICY)
                if (policy == SCANNER_RELATIVE and self._DEFAULT_RESOLUTION_POLICY != SCANNER_RELATIVE
                        and not getattr(self, "_SUPPORTS_SCANNER_RELATIVE", False)):
                    raise ValueError("This method specifies physical resolution, not scanner-relative magnification.")
                if "mpp" in bound.arguments:
                    bound.arguments["mpp"] = nominal_mpp(mag)
                    args, kwargs = bound.args[1:], bound.kwargs
                else:
                    kwargs["mpp"] = nominal_mpp(mag)
            else:
                policy = PHYSICAL
            self._resolution_init_active = True
            try:
                orig_init(self, *args, **kwargs)
            finally:
                self._resolution_init_active = False
            self.mpp = positive(self.mpp, "mpp")
            self._target_magnification = mag
            self._resolution_policy = policy
        else:
            orig_init(self, *args, **kwargs)
        self._constructor_time_s = time.perf_counter() - start

    cls.__init__ = __init__


@dataclass
class SegmentationResult:
    geojson: dict
    execution_time: float
    method_name: str
    metadata: dict


class Segmenter(Protocol):
    @property
    def name(self) -> str: ...

    def segment(self, path: Path) -> geojson.FeatureCollection: ...


class NumpySegmenter(ABC):
    APPLY_TO_GRAYSCALE: bool = True
    _ALLOW_OUTPUT_GRID_MISMATCH = False
    _DEFAULT_TARGET_MAGNIFICATION = None
    _DEFAULT_RESOLUTION_POLICY = PHYSICAL
    _target_magnification = None
    _resolution_policy = PHYSICAL

    @property
    def target_magnification(self):
        return self._target_magnification if self._target_magnification is not None else nominal_magnification(self.mpp)

    @property
    def resolution_policy(self):
        return self._resolution_policy

    @property
    def prediction_protocol(self) -> str:
        # Display labels are excluded from run identity and configuration hashes.
        return MASK_POLYGONIZATION_PROTOCOL

    def __init_subclass__(cls, **kw):
        super().__init_subclass__(**kw)
        _wrap_init_with_config(cls)

    def __init__(
        self,
        mpp: float = 10,
        min_area: int = 0,
        to_gray_func: Union[callable, None] = rgb2gray,
        reader: Any | None = None,
        min_area_um2: float | None = None,
    ):
        self.mpp = NativeWSIReader._positive_mpp(mpp, "Segmentation target MPP")
        if not math.isfinite(float(min_area)) or min_area < 0:
            raise ValueError("min_area must be finite and nonnegative.")
        if min_area_um2 is not None and (
            not math.isfinite(float(min_area_um2)) or min_area_um2 < 0
        ):
            raise ValueError("min_area_um2 must be finite and nonnegative.")
        if min_area_um2 is not None and min_area != 0:
            raise ValueError("Specify either min_area or min_area_um2, not both.")
        self.min_area = min_area
        self.min_area_um2 = min_area_um2
        self.to_gray_func = to_gray_func
        self.reader = reader if reader is not None else get_wsi_reader()

    @property
    @abstractmethod
    def name(self) -> str:
        pass

    def segment(self, path: Path) -> geojson.FeatureCollection:
        return self._segment_prediction(path, native=False)

    def segment_native(self, path: Path):
        """Preserve the algorithm's binary foreground without framework filtering."""
        if self.min_area != 0 or self.min_area_um2 not in (None, 0):
            raise ValueError("Native mask output does not allow additional area filtering.")
        return self._segment_prediction(path, native=True)

    def _segment_prediction(self, path: Path, *, native: bool):
        with ExitStack() as stack:
            with measure_phase("image_loading"):
                if type(self.reader) is NativeWSIReader:
                    wsi = stack.enter_context(self.reader.open(str(path)))
                else:
                    wsi = self.reader.read(str(path))
                image = self.load_numpy(wsi)
            return self._segment_loaded(wsi, image, native=native)

    def _segment_loaded(self, wsi, image, *, native: bool):
        with measure_phase("preprocessing"):
            preprocessed = self._preprocess(image)
        with measure_phase(getattr(self, "_algorithm_timing_phase", "algorithm")):
            mask = self._segment_numpy(preprocessed)
        if native:
            with measure_phase("output_conversion"):
                from segmenteer.io.mask_store import MaskPrediction
                mask = np.asarray(mask)
                if mask.ndim != 2 or not mask.size or (mask.dtype.kind == 'f' and not np.isfinite(mask).all()):
                    raise ValueError('Invalid segmentation mask')
                if mask.shape != preprocessed.shape[:2]:
                    if not self._ALLOW_OUTPUT_GRID_MISMATCH:
                        raise ValueError(f'Native mask shape {mask.shape} differs from input grid {preprocessed.shape[:2]}.')
                    # Upstream BigPicture can return a slightly different raster grid.
                    # Preserve every predicted pixel and explicitly record the full-extent mapping.
                    if getattr(self, '_last_resolution', None) is not None:
                        self._last_resolution.update(
                            input_grid_shape=list(preprocessed.shape[:2]),
                            upstream_mask_shape=list(mask.shape),
                            mask_grid_policy='upstream_raster_full_slide_extent',
                        )
                mask = mask.astype(bool, copy=False)
                if getattr(self, '_last_resolution', None) is not None:
                    self._last_resolution['effective_mask_mpp'] = list(self._effective_spacing(wsi, mask.shape))
                width, height = self.reader.get_size(wsi, 0)
                return MaskPrediction(mask, width, height, self.reader.get_mpp(wsi, 0))
        with measure_phase("polygon_conversion"):
            return self._convert_to_geojson(wsi, mask)

    def load_numpy(self, wsi):
        objective = None
        scanner_mpp = self.reader.get_mpp(wsi, 0) if self.resolution_policy == SCANNER_RELATIVE else None
        if self.resolution_policy == SCANNER_RELATIVE:
            objective = self.reader.get_objective_power(wsi)
        target = (self.mpp, self.mpp) if self._target_magnification is None else resolve_target_mpp(
            self.target_magnification, self.resolution_policy, scanner_mpp=scanner_mpp, objective=objective)
        image = self.reader.get_wsi_at_mpp(wsi, target)
        self._current_mpp = self._effective_spacing(wsi, image.shape)
        self._last_resolution = dict(target_magnification=self.target_magnification,
            resolution_policy=self.resolution_policy, scanner_magnification=objective,
            resolved_mpp=list(target), effective_input_mpp=list(self._current_mpp),
            effective_input_mpp_source="loaded_image_grid")
        return image

    def _preprocess(self, image: npt.NDArray[np.int_]) -> npt.NDArray[np.uint8]:
        rgb = self._rgba_to_rgb(image)
        if self.APPLY_TO_GRAYSCALE and rgb.ndim == 3:
            preprocessed = self.to_gray_func(rgb)
        else:
            preprocessed = rgb
        return skimage.util.img_as_ubyte(preprocessed)

    def _rgba_to_rgb(self, image):
        return image[..., :3] if image.ndim == 3 else image

    def _effective_spacing(
        self, wsi: Any, image_shape: tuple[int, ...]
    ) -> tuple[float, float]:
        width, height = self.reader.get_size(wsi, 0)
        native_x, native_y = self.reader.get_mpp(wsi, 0)
        return (native_x * width / image_shape[1], native_y * height / image_shape[0])

    def _minimum_area_pixels(self, wsi: Any, image_shape: tuple[int, ...]) -> int:
        if self.min_area_um2 is None:
            return self.min_area
        effective_x, effective_y = self._effective_spacing(wsi, image_shape)
        return math.ceil(self.min_area_um2 / (effective_x * effective_y))

    def _convert_to_geojson(
        self, wsi: Any, mask: npt.NDArray[np.bool]
    ) -> geojson.FeatureCollection:
        level0_width, level0_height = self.reader.get_size(wsi, 0)
        if mask.ndim != 2:
            raise ValueError("Segmentation mask must be two-dimensional.")
        scale_x = mask.shape[1] / level0_width
        scale_y = mask.shape[0] / level0_height
        return mask_to_geojson(
            mask,
            self._minimum_area_pixels(wsi, mask.shape),
            scaling_factor=(scale_x, scale_y),
        )

    @abstractmethod
    def _segment_numpy(self, image: npt.NDArray[np.uint8]) -> npt.NDArray[np.bool_]:
        pass


@dataclass
class TRIDENTSegmenter:
    segmenter: Any
    model_id: str = "Unknown"
    target_mag: float | None = None
    holes_are_tissue: bool = False
    batch_size: int = 8
    num_workers: int = 0
    target_magnification: float | None = None
    resolution_policy: str | None = None
    _MODEL_LABELS = {
        "hest": "HEST",
        "grandqc": "GrandQC",
        "pathprofiler": "PathProfiler",
        "cpg": "CPG",
    }

    def __post_init__(self) -> None:
        model_key = str(self.model_id).strip().casefold()
        if not model_key or model_key == "unknown":
            model_key = self.segmenter.__class__.__name__.casefold()
            model_key = model_key.removeprefix("libtrident").removesuffix("segmenter")
        self.model_id = self._MODEL_LABELS.get(
            model_key, str(self.model_id).strip() or "Unknown"
        )
        if self.target_mag is not None and self.target_magnification is not None:
            raise ValueError("Specify target_magnification or legacy target_mag, not both.")
        if self.target_mag is not None:
            self.target_mag = positive(self.target_mag, "target_mag")
            if self.resolution_policy not in (None, PHYSICAL):
                raise ValueError("Legacy target_mag uses nominal magnification.")
            self.resolution_policy = PHYSICAL
        else:
            default_mag, default_policy = TRIDENT_DEFAULTS.get(self.model_id.casefold(),
                (getattr(self.segmenter, "target_mag", 10.0), PHYSICAL))
            self.target_magnification = positive(self.target_magnification if self.target_magnification is not None else default_mag)
            self.resolution_policy = validate_policy(self.resolution_policy or default_policy)
            if self.resolution_policy == SCANNER_RELATIVE and default_policy != SCANNER_RELATIVE:
                raise ValueError("This model specifies physical resolution.")

    @property
    def name(self) -> str:
        return "trident_" + self.model_id.casefold().replace(" ", "_")

    @property
    def display_name(self) -> str:
        return f"TRIDENT {self.model_id}"

    def _best_device(self) -> str:
        # Persist explicit device overrides; legacy TRIDENT instances use SEGMENTEER_TRIDENT_DEVICE.
        configured = str(
            getattr(self, "device", None)
            or os.environ.get("SEGMENTEER_TRIDENT_DEVICE", "auto")
        ).strip()
        if configured and configured.casefold() != "auto":
            return configured
        return resolve_torch_device("auto")

    @staticmethod
    def _as_feature_collection(payload: Any) -> geojson.FeatureCollection:
        import json

        if hasattr(payload, "to_json"):
            payload = payload.to_json()
        if isinstance(payload, (bytes, bytearray)):
            payload = payload.decode("utf-8")
        if isinstance(payload, str):
            payload = json.loads(payload)
        if not isinstance(payload, Mapping):
            raise TypeError(
                f"Trident segment_tissue must return a GeoJSON object or JSON string; received {type(payload).__name__}."
            )
        if payload.get("type") != "FeatureCollection" or not isinstance(
            payload.get("features"), list
        ):
            raise ValueError("Trident output is not a GeoJSON FeatureCollection.")
        return geojson.loads(json.dumps(payload))

    def segment(self, path: Path) -> geojson.FeatureCollection:
        return self._segment_trident(path, native=False)

    def segment_native(self, path: Path):
        # Legacy target_mag controls sampling; only explicit vector requests invoke segment_tissue.
        return self._segment_trident(path, native=True)

    def _segment_trident(self, path: Path, *, native: bool):
        try:
            from trident.wsi_objects.OpenSlideWSI import OpenSlideWSI
        except ImportError as exc:
            raise ImportError("Trident is required. Run: uv sync --extra trident") from exc
        if native and self.holes_are_tissue:
            raise ValueError("holes_are_tissue is vector postprocessing; request vector output explicitly.")
        with measure_phase("image_loading"):
            # TRIDENT rounds inferred MPP; give it the same calibrated source
            # spacing as the native reader via its documented constructor.
            reader = NativeWSIReader("openslide")
            with reader.open(path) as handle:
                spacing = reader.get_mpp(handle, 0)
                source_mpp = scalar_mpp(spacing)
                from segmenteer.wsi.resolution import scalar_calibration_metadata
                width, height = reader.get_size(handle, 0)
                objective = (reader.get_objective_power(handle)
                             if self.resolution_policy == SCANNER_RELATIVE else None)
            if self.target_mag is not None:
                # Accept supported CLI and YAML option aliases.
                mag = int(self.target_mag) if self.model_id.casefold() == "rtlucassen" else self.target_mag
                target = nominal_mpp(mag)
                requested_mag = self.target_mag
                policy = "legacy_nominal"
            else:
                requested_mag = self.target_magnification
                policy = self.resolution_policy
                target = scalar_mpp(resolve_target_mpp(requested_mag, policy, scanner_mpp=spacing, objective=objective))
                mag = nominal_magnification(target)
            self._last_resolution = dict(target_magnification=requested_mag,
                resolution_policy=policy, scanner_magnification=objective,
                resolved_mpp=[target, target], trident_target_mag=mag,
                scalar_calibration=scalar_calibration_metadata(spacing, source_mpp))
            wsi = OpenSlideWSI(str(path), mpp=source_mpp)
        try:
            if hasattr(self.segmenter, "resolve") and getattr(self.segmenter, "_model", None) is None:
                with measure_phase("model_initialization"):
                    model = self.segmenter.resolve()
            else:
                model = self.segmenter.resolve() if hasattr(self.segmenter, "resolve") else self.segmenter
            options = dict(segmentation_model=model, target_mag=mag,
                batch_size=self.batch_size, device=self._best_device(), num_workers=self.num_workers)
            with measure_phase("algorithm"):
                if native:
                    mask, reduction = wsi.segment_semantic(**options, return_contours=False)
                else:
                    result = wsi.segment_tissue(**options, holes_are_tissue=self.holes_are_tissue)
            if native:
                with measure_phase("output_conversion"):
                    from segmenteer.io.mask_store import MaskPrediction
                    mask = np.asarray(mask)
                    expected = (round(height * source_mpp / target), round(width * source_mpp / target))
                    if mask.ndim != 2 or mask.shape != expected or not all(expected):
                        raise ValueError(f"TRIDENT prediction shape {mask.shape} differs from calibrated grid {expected}.")
                    if not math.isclose(float(reduction), source_mpp / target, rel_tol=1e-9):
                        raise ValueError("TRIDENT returned inconsistent reduction factor.")
                    self._last_resolution["effective_mask_mpp"] = [spacing[0]*width/mask.shape[1], spacing[1]*height/mask.shape[0]]
                    self._last_resolution["effective_input_mpp"] = [spacing[0]*width/expected[1], spacing[1]*height/expected[0]]
                    self._last_resolution["effective_input_mpp_source"] = "upstream_semantic_grid"
                    return MaskPrediction(mask > 0, width, height, spacing)
            with measure_phase("polygon_conversion"):
                return self._as_feature_collection(result)
        finally:
            close = getattr(wsi, "close", None)
            if not callable(close):
                close = getattr(getattr(wsi, "img", None), "close", None)
            if callable(close):
                close()


class PathSegmenter(ABC):
    def __init_subclass__(cls, **kw):
        super().__init_subclass__(**kw)
        _wrap_init_with_config(cls)

    def __init__(self, min_area: int = 0, reader: Any | None = None):
        self.min_area = min_area
        self.reader = reader if reader is not None else get_wsi_reader()

    @property
    @abstractmethod
    def name(self) -> str:
        pass

    def segment(self, path: Path) -> geojson.FeatureCollection:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            output_path = tmpdir / "tissuemask.tif"
            with measure_phase("algorithm"):
                self._segment_path(path, output_path)
            with measure_phase("polygon_conversion"):
                return self._convert_to_geojson(path, output_path)

    @abstractmethod
    def _segment_path(self, image_path: Path, output_path: Path) -> None:
        pass

    def _convert_to_geojson(
        self, input_path: Path, output_path: Path
    ) -> geojson.FeatureCollection:
        try:
            import pyvips
        except ImportError:
            raise ImportError(
                "pyvips is required for PathSegmenter.\nInstall the wsi extra: pip install 'segmenteer[wsi]'"
            ) from None
        wsi = self.reader.read(input_path)
        width, height = self.reader.get_size(wsi, 0)
        mask = pyvips.Image.new_from_file(output_path)
        scaling_factor = (mask.width / width, mask.height / height)
        mask_array = np.asarray(mask.numpy())
        if mask_array.ndim == 3:
            if mask_array.shape[2] != 1:
                raise ValueError(
                    "PathSegmenter expects a single-channel segmentation mask."
                )
            mask_array = mask_array[:, :, 0]
        return mask_to_geojson(mask_array, self.min_area, scaling_factor=scaling_factor)
