"""Official HEST tissue inference through TRIDENT.

Use the HEST model and upstream raster inference and contour helper, excluding
the unused visualization thumbnail. Rasterize the final contour output by
default; raw_raster identifies the separate pre-contour experiment.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

from segmenteer.benchmark.profiling import measure_phase
from segmenteer.core.base import PathSegmenter
from segmenteer.core.runtime import resolve_torch_device
from segmenteer.external_assets import atomic_https_download, sha256
from segmenteer.io.mask_store import MaskPrediction
from segmenteer.io.native_contours import rasterize_native_contours
from segmenteer.model_cache import get_method_model_dir
from segmenteer.wsi.resolution import positive, scalar_mpp, scalar_calibration_metadata

MODEL_REPO = 'MahmoodLab/hest-tissue-seg'
MODEL_FILE = 'deeplabv3_seg_v4.ckpt'
MODEL_REVISION = '247838f05c454af1ab77ba39c0ba2bc771d2a84a'
MODEL_SHA256 = '4ddf8be82384544ae9ef9af7ad0cc1e8190c781b945eea9826c778f93d08fd5a'
MODEL_URL = f'https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REVISION}/{MODEL_FILE}'


def _verified_file(path: Path):
    before = path.stat()
    if sha256(path) != MODEL_SHA256:
        raise ValueError(f'HEST checkpoint SHA-256 mismatch: {path}')
    after = path.stat()
    key = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
    if key(before) != key(after):
        raise ValueError('HEST checkpoint changed during verification.')
    return key(after)


def _load_upstream_model(path: Path):
    """Load the pinned upstream model with scoped asset resolution.

    TRIDENT 0.2.3 requests ImageNet initialization before loading the complete
    checkpoint. Resolve the verified local path and omit redundant initialization.
    Architecture, inference transforms, precision and thresholds remain unchanged.
    """
    from trident.segmentation_models import load
    from torchvision.models import segmentation

    original = segmentation.deeplabv3_resnet50
    def no_backbone_download(*args, **kwargs):
        if kwargs.get('weights') is not None:
            raise RuntimeError('Unexpected HEST upstream model initialization.')
        return original(*args, **{**kwargs, 'weights_backbone': None})

    def local_path(model_type, model_name):
        if (model_type, model_name) != ('seg', 'hest'):
            raise RuntimeError('Unexpected HEST upstream checkpoint request.')
        return str(path)

    with patch.object(load, 'get_weights_path', local_path), patch.object(
        segmentation, 'deeplabv3_resnet50', no_backbone_download
    ):
        model = load.HESTSegmenter()
    return model


class HESTNative(PathSegmenter):
    """Official HEST/TRIDENT inference with explicit final-output semantics."""

    @staticmethod
    def validate_reference_params(params):
        if positive(params.get('target_magnification', 10.0)) not in (10.0, 5.0):
            raise ValueError('HEST native supports 10x (1 MPP) or the official fast mode 5x (2 MPP).')
        if any(params.get(k) is not None for k in ('mpp', 'target_mag', 'resolution_policy')):
            raise ValueError('HEST native uses the upstream physical resolution; use target_magnification.')
        if params.get('min_area', 0) != 0 or params.get('min_area_um2') not in (0, None):
            raise ValueError('HEST native prohibits additional area filtering.')
        if type(params.get('holes_are_tissue', True)) is not bool:
            raise ValueError('holes_are_tissue must be boolean.')
        if params.get('raw_raster', False) and params.get('holes_are_tissue', True) is False:
            raise ValueError('holes_are_tissue=False requires the native contour stage.')
        if type(params.get('raw_raster', False)) is not bool:
            raise ValueError('raw_raster must be boolean.')
        if params.get('batch_size', 8) != 8 or params.get('num_workers', 8) != 8:
            raise ValueError('HEST native retains upstream batch_size=8 and num_workers=8.')
        if params.get('checkpoint_sha256') not in (None, MODEL_SHA256):
            raise ValueError('HEST native requires the official pinned checkpoint SHA-256.')
        if str(params.get('device', '')).lower() == 'mps':
            raise ValueError('HEST native supports CPU or CUDA, not MPS.')

    def __init__(self, checkpoint_path: str | None = None,
                 checkpoint_sha256: str | None = None,
                 target_magnification: float = 10.0,
                 device: str | None = None, raw_raster: bool = False,
                 min_area: int = 0, reader=None, holes_are_tissue: bool = True):
        self.validate_reference_params(dict(checkpoint_sha256=checkpoint_sha256,
            target_magnification=target_magnification, device=device,
            raw_raster=raw_raster, min_area=min_area, holes_are_tissue=holes_are_tissue))
        super().__init__(min_area=0, reader=reader)
        supplied = checkpoint_path or os.environ.get('HEST_CHECKPOINT')
        managed = (get_method_model_dir('hest-native') / MODEL_FILE).resolve()
        path = Path(supplied or managed).expanduser().resolve()
        self.checkpoint_path = str(path)
        self.checkpoint_sha256 = MODEL_SHA256
        self.target_magnification = float(target_magnification)
        self.device = resolve_torch_device(device, allow_mps=False)
        if self.device != 'cpu' and not (self.device == 'cuda' or
                (self.device.startswith('cuda:') and self.device[5:].isdigit())):
            raise ValueError('HEST native supports CPU or CUDA.')
        self.raw_raster = raw_raster
        self.holes_are_tissue = holes_are_tissue
        # Resolve the asset before session fingerprinting; defer network initialization until inference.
        if not path.is_file():
            if path != managed:
                raise FileNotFoundError(f'Missing explicitly configured HEST checkpoint: {path}')
            atomic_https_download(MODEL_URL, path, asset='official HEST checkpoint',
                                  expected_sha256=MODEL_SHA256)
        self._checkpoint_stat = _verified_file(path)
        self._model = None

    @property
    def name(self):
        return 'hest-native-raw' if self.raw_raster else 'hest-native'

    @property
    def prediction_protocol(self):
        return ('hest-upstream-trident-raw-v1' if self.raw_raster else
                'hest-upstream-trident-contours-rasterized-holes-' + str(self.holes_are_tissue).lower() + '-v2')

    @property
    def resolution_policy(self):
        return 'physical'

    def _get_model(self):
        if self._model is None:
            import torch
            with measure_phase('model_initialization'):
                if self.device.startswith('cuda'):
                    index = int(self.device.split(':')[1]) if ':' in self.device else torch.cuda.current_device() if torch.cuda.is_available() else 0
                    if not torch.cuda.is_available() or index >= torch.cuda.device_count():
                        raise RuntimeError('HEST native requested unavailable CUDA device.')
                path = Path(self.checkpoint_path)
                stat = path.stat()
                key = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
                if key != self._checkpoint_stat:
                    raise ValueError('HEST checkpoint changed after configuration; restart inference.')
                model = _load_upstream_model(path)
                model.to(self.device)
                model.eval()
                self._model = model
        return self._model

    def segment_native(self, path):
        from trident.wsi_objects.OpenSlideWSI import OpenSlideWSI
        from trident.IO import mask_to_gdf

        self.validate_reference_params(dict(target_magnification=self.target_magnification,
                                            min_area=self.min_area, raw_raster=self.raw_raster, holes_are_tissue=self.holes_are_tissue))
        with measure_phase('image_loading'):
            # Preserve the upstream reader and its original MPP inference.
            wsi = OpenSlideWSI(str(path))
        try:
            with measure_phase('image_loading'):
                from segmenteer.wsi.reader import NativeWSIReader
                calibration = NativeWSIReader("openslide")
                wsi = calibration.initialize_trident(wsi, path)
                width, height = map(int, wsi.get_dimensions())
                # Store real calibration separately from upstream rounded MPP.
                spacing = calibration.spacing_from_openslide(wsi, path)
                source_mpp = scalar_mpp(spacing)
                if spacing[0] != spacing[1]:
                    wsi.mpp = source_mpp
                upstream_mpp = positive(wsi.mpp, 'upstream scanner MPP')
                requested_mpp = 10.0 / self.target_magnification
            model = self._get_model()
            with measure_phase('algorithm'):
                labels, reduction = wsi.segment_semantic(
                    segmentation_model=model, target_mag=self.target_magnification,
                    batch_size=8, device=self.device, num_workers=8,
                    return_contours=False,
                )
            with measure_phase('output_conversion'):
                labels = np.asarray(labels)
                expected = (round(height * upstream_mpp / requested_mpp),
                            round(width * upstream_mpp / requested_mpp))
                if (labels.ndim != 2 or labels.shape != expected or not all(expected)
                        or labels.dtype != np.uint8 or not math.isclose(float(reduction), upstream_mpp / requested_mpp, rel_tol=1e-9)):
                    raise ValueError('HEST upstream returned an inconsistent prediction grid.')
            contour_diagnostics = {}
            if self.raw_raster:
                with measure_phase('output_conversion'):
                    mask = labels > 0
            else:
                with measure_phase('native_postprocessing'):
                    # Exact installed TRIDENT WSI.segment_tissue contour parameters.
                    contours = mask_to_gdf(mask=(labels > 0).astype(np.uint8) * 255,
                        max_nb_holes=0 if self.holes_are_tissue else 20, min_contour_area=1000,
                        pixel_size=upstream_mpp, contour_scale=1 / float(reduction))
                with measure_phase('output_conversion'):
                    mask = rasterize_native_contours(contours, expected, width, height, diagnostics=contour_diagnostics)
            self._last_resolution = dict(target_magnification=self.target_magnification,
                resolution_policy='physical', scanner_mpp=list(spacing), upstream_scanner_mpp=upstream_mpp,
                scalar_calibration=scalar_calibration_metadata(spacing, upstream_mpp),
                requested_mpp=requested_mpp, resolved_mpp=[requested_mpp, requested_mpp],
                effective_input_mpp=[spacing[0]*width/expected[1], spacing[1]*height/expected[0]],
                effective_input_mpp_source="upstream_semantic_grid",
                effective_mask_mpp=[spacing[0] * width / expected[1], spacing[1] * height / expected[0]],
                output_stage='raw_raster' if self.raw_raster else 'upstream_contours_rasterized',
                holes_are_tissue=self.holes_are_tissue, native_contours=contour_diagnostics)
            return MaskPrediction(mask, width, height, spacing)
        finally:
            close = getattr(wsi, 'close', None)
            if not callable(close):
                close = getattr(getattr(wsi, 'img', None), 'close', None)
            if callable(close):
                close()

    def segment(self, path):
        raise ValueError('hest-native requires --format mask.')

    def _segment_path(self, image_path, output_path):
        raise ValueError('hest-native stores the binary prediction directly.')
