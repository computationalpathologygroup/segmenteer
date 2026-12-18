import time
import hashlib
import numpy as np
from segmenteer.core.base import get_wsi_reader
from segmenteer.io.mask_store import MaskPrediction
from segmenteer.benchmark.profiling import measure_phase
from pathlib import Path
from segmenteer.core.runtime import resolve_torch_device
from segmenteer.core.utils import mask_to_geojson, MASK_POLYGONIZATION_PROTOCOL
from segmenteer.model_cache import find_local_model, get_method_model_dir
from segmenteer.external_assets import require_network

_MODEL_NAMESPACE = "atlaspatch-sam2"
_MODEL_FILE = "model.pth"


def get_model_cache_dir() -> Path:
    return get_method_model_dir(_MODEL_NAMESPACE)


class AtlasPatchSAM2Segmenter:
    _USE_CALIBRATED_MPP = False

    def __init__(
        self,
        device: str | None = None,
        mask_threshold: float = 0.5,
        min_area: int = 0,
        checkpoint_path: str | Path | None = None,
        target_magnification: float = 1.25,
        reader=None,
    ):
        from segmenteer.wsi.resolution import positive
        if positive(target_magnification) != 1.25:
            raise ValueError('AtlasPatch uses the upstream fixed 1.25x thumbnail.')
        self.target_magnification = 1.25
        start = time.perf_counter()
        try:
            import atlas_patch
            import sam2
        except ImportError:
            raise ImportError(
                "AtlasPatchSAM2Segmenter requires the project-managed AtlasPatch + SAM 2 extra.\nInstall with: uv sync --extra atlaspatch-sam2\nor, for every supported method: uv sync --extra all"
            ) from None
        self.device = resolve_torch_device(device, allow_mps=False)
        self.mask_threshold = mask_threshold
        self.min_area = min_area
        self.checkpoint_path = (
            Path(checkpoint_path).expanduser() if checkpoint_path is not None else None
        )
        if self.checkpoint_path is not None and (not self.checkpoint_path.is_file()):
            raise FileNotFoundError(
                f"AtlasPatch checkpoint_path does not exist: {self.checkpoint_path}"
            )
        self.reader = reader if reader is not None else get_wsi_reader()
        self._service = None
        self._constructor_time_s = time.perf_counter() - start

    @property
    def prediction_protocol(self) -> str:
        return MASK_POLYGONIZATION_PROTOCOL

    @property
    def name(self) -> str:
        return "atlaspatch_sam2"

    def _local_checkpoint_path(self) -> Path | None:
        if self.checkpoint_path is not None:
            return self.checkpoint_path
        return find_local_model(_MODEL_NAMESPACE, _MODEL_FILE)

    def _get_service(self):
        if self._service is None:
            import atlas_patch
            from atlas_patch.core.config import SegmentationConfig
            from atlas_patch.services.segmentation import SAM2SegmentationService

            pkg_dir = Path(atlas_patch.__file__).parent
            config_path = pkg_dir / "configs" / "sam2.1_hiera_t.yaml"
            checkpoint_path = self._local_checkpoint_path()
            if checkpoint_path is not None:
                print(f"Loading AtlasPatch weights from {checkpoint_path}")
            else:
                require_network(
                    "AtlasPatch-managed model download (unversioned)", pinned=False
                )
                print(
                    f"AtlasPatch weights were not found under {get_model_cache_dir()}; AtlasPatch will use its managed cache/download."
                )
            cfg = SegmentationConfig(
                checkpoint_path=checkpoint_path,
                config_path=config_path,
                thumbnail_power=self.target_magnification,
                device=self.device,
            ).validated()
            self._service = SAM2SegmentationService(cfg)
        return self._service

    def _predict_thumbnail(self, path: Path, *, source_mpp=None):
        from atlas_patch.core.wsi import WSIFactory

        with measure_phase("image_loading"):
            options = {} if source_mpp is None else {"mpp": source_mpp}
            wsi = WSIFactory.load(Path(path), **options)
        try:
            with measure_phase("image_loading"):
                wsi_width, wsi_height = wsi.get_size(lv=0)
            if self._service is None:
                with measure_phase("model_initialization"):
                    service = self._get_service()
            else:
                service = self._get_service()
            with measure_phase("algorithm"):
                mask_result = service.segment_thumbnail(wsi)
        finally:
            wsi.cleanup()
        return mask_result, wsi_width, wsi_height

    def segment(self, path: Path):
        mask_result, wsi_width, wsi_height = self._predict_thumbnail(path)
        with measure_phase("polygon_conversion"):
            mask = mask_result.data >= self.mask_threshold
            scaling_factor = (mask.shape[1] / wsi_width, mask.shape[0] / wsi_height)
            return mask_to_geojson(mask, self.min_area, scaling_factor=scaling_factor)


    def segment_native(self, path: Path):
        if self.min_area != 0 or self.mask_threshold != 0.5:
            raise ValueError("AtlasPatch mask output does not allow additional area filtering or threshold overrides.")
        return self._native_prediction(path)

    def _native_prediction(self, path):
        reader = getattr(self, "reader", None) or get_wsi_reader()
        with measure_phase("image_loading"):
            with reader.open(path) as handle:
                (width, height), spacing = reader.get_size_and_mpp(handle)
        from segmenteer.wsi.resolution import scalar_mpp, scalar_calibration_metadata
        source_mpp = round(scalar_mpp(spacing), 4) if self._USE_CALIBRATED_MPP else None
        result, upstream_width, upstream_height = self._predict_thumbnail(path, source_mpp=source_mpp)
        if (width, height) != (upstream_width, upstream_height):
            raise ValueError("AtlasPatch and Segmenteer disagree on level-0 slide dimensions.")
        with measure_phase("output_conversion"):
            data = np.asarray(result.data)
            if (data.ndim != 2 or not data.size or tuple(result.source_shape) != data.shape
                    or not np.isin(data, (0, 1)).all()):
                raise ValueError("AtlasPatch did not return a valid binary thumbnail mask.")
            # Official model card exports mask.data > 0. No resizing or filtering.
            mask = data > 0
            self._last_resolution = {
                "target_magnification": self.target_magnification,
                "resolution_policy": "upstream_thumbnail",
                "scanner_mpp": list(spacing),
                "scalar_calibration": scalar_calibration_metadata(spacing, source_mpp) if source_mpp is not None else None,
                "effective_input_mpp": [width * spacing[0] / result.source_shape[1], height * spacing[1] / result.source_shape[0]],
                "effective_input_mpp_source": "upstream_thumbnail_source_shape",
                "effective_mask_mpp": [width * spacing[0] / mask.shape[1],
                                       height * spacing[1] / mask.shape[0]],
            }
            return MaskPrediction(mask, width, height, spacing)


class AtlasPatchSAM2Native(AtlasPatchSAM2Segmenter):
    """Official AtlasPatch v1.1.0 service with verified weights and native mask."""

    _USE_CALIBRATED_MPP = True

    MODEL_REPO = "AtlasAnalyticsLab/AtlasPatch"
    MODEL_REVISION = "860bd50a82ce76f7616dc708f91ce44d8e1dbe83"
    MODEL_SHA256 = "51481c42c1079738f8c506f4da6183002aa34b1eb27d79423ae8f802e052be22"

    @staticmethod
    def validate_reference_params(params):
        if params.get("target_magnification", 1.25) != 1.25:
            raise ValueError("AtlasPatch native requires upstream 1.25x thumbnail.")
        if params.get("mpp") is not None or params.get("target_mag") is not None:
            raise ValueError("AtlasPatch native uses its upstream thumbnail, not fixed MPP.")
        if params.get("resolution_policy") is not None:
            raise ValueError("AtlasPatch native uses its upstream thumbnail policy.")
        if params.get("min_area", 0) != 0 or params.get("min_area_um2") not in (None, 0):
            raise ValueError("AtlasPatch native does not allow additional area filtering.")
        if params.get("mask_threshold", 0.0) != 0.0:
            raise ValueError("AtlasPatch native does not allow threshold overrides.")
        if str(params.get("device", "")).lower() == "mps":
            raise ValueError("AtlasPatch native supports CPU or CUDA, not MPS.")

    def __init__(self, device=None, checkpoint_path=None, target_magnification=1.25,
                 min_area=0, mask_threshold=0.0, auto_download=True, reader=None):
        self.validate_reference_params(dict(device=device, target_magnification=target_magnification,
                                            min_area=min_area, mask_threshold=mask_threshold))
        if not isinstance(auto_download, bool):
            raise ValueError("auto_download must be boolean.")
        super().__init__(device=device, checkpoint_path=checkpoint_path,
                         target_magnification=target_magnification, min_area=min_area,
                         mask_threshold=mask_threshold, reader=reader)
        self.auto_download = auto_download

    @property
    def name(self):
        return "atlaspatch-sam2-native"

    @property
    def prediction_protocol(self):
        return "atlaspatch-upstream-thumbnail-mask-v1"

    def _verified_checkpoint(self):
        path = self._local_checkpoint_path()
        if path is None:
            if not self.auto_download:
                raise FileNotFoundError("Official AtlasPatch checkpoint is not cached.")
            require_network("AtlasPatch official checkpoint", pinned=True)
            from huggingface_hub import hf_hub_download
            path = Path(hf_hub_download(repo_id=self.MODEL_REPO, filename=_MODEL_FILE,
                                        revision=self.MODEL_REVISION,
                                        local_dir=str(get_model_cache_dir())))
        path = Path(path).resolve()
        with path.open("rb") as handle:
            sha = hashlib.file_digest(handle, "sha256").hexdigest()
        if sha != self.MODEL_SHA256:
            raise ValueError(f"AtlasPatch checkpoint SHA256 mismatch: {path}")
        return path

    def _get_service(self):
        if self._service is None:
            import torch
            from atlas_patch.core.config import SegmentationConfig, default_sam2_config_path
            from atlas_patch.services.segmentation import SAM2SegmentationService
            device = torch.device(self.device)
            if device.type not in ("cpu", "cuda"):
                raise ValueError("AtlasPatch native supports CPU or CUDA only.")
            if device.type == "cuda" and (not torch.cuda.is_available() or
                    (device.index is not None and device.index >= torch.cuda.device_count())):
                raise RuntimeError(f"Requested AtlasPatch device {device} unavailable; no CPU fallback.")
            cfg = SegmentationConfig(checkpoint_path=self._verified_checkpoint(),
                                     config_path=default_sam2_config_path(), device=str(device))
            service = SAM2SegmentationService(cfg)
            actual = torch.device(service.predictor.device)
            if actual.type != device.type or (device.index is not None and actual.index != device.index):
                raise RuntimeError(f"AtlasPatch initialized on {actual}, not requested {device}.")
            self._service = service
        return self._service

    def segment_native(self, path):
        self.validate_reference_params(dict(device=self.device, target_magnification=self.target_magnification,
                                            min_area=self.min_area, mask_threshold=self.mask_threshold))
        return self._native_prediction(path)

    def segment(self, path):
        raise ValueError("atlaspatch-sam2-native requires native mask output; use --format mask.")
