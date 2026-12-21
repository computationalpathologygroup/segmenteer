"""TissueQC v1.1.0 using its official TRIDENT WSI integration.

The method uses an isolated upstream checkout and rasterizes its contours on
a full-slide grid near 8 um/px, preserving upstream cleanup. No additional
segmentation or morphology is applied.
"""
from __future__ import annotations

import hashlib
import importlib.util
import math
import os
from pathlib import Path
import re
from unittest.mock import patch

import numpy as np

from segmenteer.model_cache import prepared_value
from segmenteer.benchmark.profiling import measure_phase
from segmenteer.core.base import PathSegmenter
from segmenteer.core.runtime import resolve_torch_device
from segmenteer.external_assets import atomic_https_download, require_network, sha256
from segmenteer.io.mask_store import MaskPrediction
from segmenteer.model_cache import get_method_model_dir
from segmenteer.io.native_contours import rasterize_native_contours
from segmenteer.wsi.resolution import positive, scalar_mpp, scalar_calibration_metadata

MODEL_REPO = 'JaumeLab/TissueQC'
MODEL_RELEASE = 'v1.1.0'
MODEL_FILE = 'model.safetensors'


def _upstream_identity():
    spec = importlib.util.find_spec('trident')
    if spec is None or not spec.submodule_search_locations:
        raise ImportError('TissueQC needs the newer official TRIDENT checkout on PYTHONPATH.')
    root = Path(next(iter(spec.submodule_search_locations))).resolve()
    loader = root / 'segmentation_models/load.py'
    helper = root / 'segmentation_models/model_zoo/tissueqc.py'
    if not helper.is_file() or not loader.is_file() or 'class TissueQCSegmenter' not in loader.read_text():
        raise ImportError('The installed TRIDENT predates TissueQC. Run this method with PYTHONPATH=/path/to/new/TRIDENT, without replacing the existing project pin.')
    digest = hashlib.sha256()
    for path in sorted(root.rglob('*.py')):
        digest.update(path.relative_to(root).as_posix().encode() + b'\0')
        digest.update(bytes.fromhex(sha256(path)))
    return root, digest.hexdigest()


def _official_identity():
    """Resolve the release tag to its immutable commit and published LFS hash."""
    require_network('TissueQC release metadata', pinned=True)
    from huggingface_hub import HfApi
    info = HfApi().model_info(MODEL_REPO, revision=MODEL_RELEASE, files_metadata=True)
    for item in info.siblings or []:
        if item.rfilename == MODEL_FILE and item.lfs is not None:
            digest = item.lfs.sha256
            if re.fullmatch(r'[0-9a-f]{64}', digest or '') and re.fullmatch(r'[0-9a-f]{40}', info.sha or ''):
                return info.sha, digest
    raise RuntimeError('Official TissueQC checkpoint metadata did not include a valid commit and SHA-256.')


def _stat_key(path):
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def _load_upstream_model(path, remove_artifacts):
    from trident.segmentation_models import load
    cls = load.TissueQCSegmenter
    if (cls.HF_REPO, cls.HF_REVISION, cls.CKPT_NAME) != (MODEL_REPO, MODEL_RELEASE, MODEL_FILE):
        raise RuntimeError('Selected TRIDENT checkout does not use TissueQC v1.1.0.')
    def local_path(model_type, model_name):
        if (model_type, model_name) != ('seg', 'tissueqc'):
            raise RuntimeError('Unexpected TissueQC checkpoint request.')
        return str(path)
    # Only the checkpoint location is adapted. All inference stays upstream.
    with patch.object(load, 'get_weights_path', local_path):
        model = cls(remove_artifacts=remove_artifacts)
    if (model.target_mag, model.input_size, model.mask_mpp, model.batch_size, model.num_workers) != (5, 512, 8, 4, 32):
        raise RuntimeError('Unexpected upstream TissueQC inference defaults.')
    if not callable(getattr(model, 'to_contours', None)):
        raise RuntimeError('TissueQC upstream contour API is unavailable.')
    return model


class TissueQCNative(PathSegmenter):
    @staticmethod
    def validate_reference_params(params):
        if positive(params.get('target_magnification', 5.0)) != 5.0:
            raise ValueError('TissueQC native requires 5x nominal (2 MPP).')
        if any(params.get(k) is not None for k in ('mpp', 'target_mag', 'resolution_policy')):
            raise ValueError('TissueQC native uses its original physical resolution.')
        if params.get('min_area', 0) != 0 or params.get('min_area_um2') not in (0, None):
            raise ValueError('TissueQC native prohibits additional area filtering.')
        if type(params.get('holes_are_tissue', True)) is not bool:
            raise ValueError('holes_are_tissue must be boolean.')
        if type(params.get('remove_artifacts', False)) is not bool:
            raise ValueError('remove_artifacts must be boolean.')
        if str(params.get('device', '')).lower() == 'mps':
            raise ValueError('TissueQC native supports CPU or CUDA, not MPS.')

    def __init__(self, checkpoint_path: str | None = None,
                 checkpoint_sha256: str | None = None, model_revision: str | None = None,
                 upstream_sha256: str | None = None, target_magnification: float = 5.0,
                 device: str | None = None, remove_artifacts: bool = False,
                 min_area: int = 0, reader=None, holes_are_tissue: bool = True):
        self.validate_reference_params(dict(target_magnification=target_magnification,
            device=device, remove_artifacts=remove_artifacts, min_area=min_area, holes_are_tissue=holes_are_tissue))
        super().__init__(min_area=0, reader=reader)
        self._upstream_root, self.upstream_sha256 = _upstream_identity()
        if upstream_sha256 is not None and upstream_sha256 != self.upstream_sha256:
            raise ValueError('TissueQC upstream source fingerprint mismatch.')
        managed = (get_method_model_dir('tissueqc-native') / MODEL_FILE).resolve()
        supplied = checkpoint_path or os.environ.get('TISSUEQC_CHECKPOINT')
        path = Path(supplied or managed).expanduser().resolve()
        digest = checkpoint_sha256 or prepared_value('tissueqc-native', 'TISSUEQC_CHECKPOINT_SHA256')
        revision = model_revision or prepared_value('tissueqc-native', 'TISSUEQC_MODEL_REVISION')
        if digest is None or revision is None:
            official_rev, official_hash = _official_identity()
            if digest is not None and digest.lower() != official_hash:
                raise ValueError('Configured SHA-256 does not match official TissueQC release metadata.')
            if revision is not None and revision != official_rev:
                raise ValueError('Configured revision does not match official TissueQC release metadata.')
            revision, digest = official_rev, official_hash
        if not re.fullmatch(r'[0-9a-fA-F]{64}', digest) or not re.fullmatch(r'[0-9a-f]{40}', revision):
            raise ValueError('TissueQC requires a trusted SHA-256 and immutable Hub commit for v1.1.0.')
        self.model_revision = revision
        self.checkpoint_sha256 = digest.lower()
        self.checkpoint_path = str(path)
        if not path.is_file():
            if path != managed:
                raise FileNotFoundError(f'Missing configured TissueQC checkpoint: {path}')
            atomic_https_download(f'https://huggingface.co/{MODEL_REPO}/resolve/{revision}/{MODEL_FILE}',
                path, asset='official TissueQC checkpoint', expected_sha256=self.checkpoint_sha256)
        before = _stat_key(path)
        if sha256(path) != self.checkpoint_sha256 or before != _stat_key(path):
            raise ValueError('TissueQC checkpoint SHA-256 mismatch or file changed during verification.')
        self._checkpoint_stat = before
        self.target_magnification = 5.0
        self.remove_artifacts = remove_artifacts
        self.holes_are_tissue = holes_are_tissue
        # When the shared runtime auto-selects MPS, use CPU explicitly instead.
        self.device = resolve_torch_device(device, allow_mps=False)
        if not re.fullmatch(r'cpu|cuda(?::[0-9]+)?', self.device):
            raise ValueError('TissueQC native supports CPU or CUDA.')
        self._model = None

    @property
    def name(self):
        return 'tissueqc-native-clean' if self.remove_artifacts else 'tissueqc-native'

    @property
    def prediction_protocol(self):
        return 'tissueqc-v1.1-trident-contours-rasterized-' + ('clean' if self.remove_artifacts else 'default') + '-holes-' + str(self.holes_are_tissue).lower() + '-v2'

    @property
    def resolution_policy(self):
        return 'physical'

    def _get_model(self):
        if self._model is None:
            import torch
            with measure_phase('model_initialization'):
                if self.device.startswith('cuda'):
                    if not torch.cuda.is_available():
                        raise RuntimeError('TissueQC requested unavailable CUDA device.')
                    idx = int(self.device.split(':')[1]) if ':' in self.device else torch.cuda.current_device()
                    if idx >= torch.cuda.device_count():
                        raise RuntimeError('TissueQC requested unavailable CUDA device.')
                    with torch.cuda.device(idx):
                        if not torch.cuda.is_bf16_supported():
                            raise RuntimeError('TissueQC upstream BF16 is unsupported on the requested CUDA device.')
                if _upstream_identity() != (self._upstream_root, self.upstream_sha256):
                    raise ValueError('TissueQC upstream source changed after configuration.')
                path = Path(self.checkpoint_path)
                if _stat_key(path) != self._checkpoint_stat:
                    raise ValueError('TissueQC checkpoint changed after configuration.')
                model = _load_upstream_model(path, self.remove_artifacts)
                model.to(self.device)
                model.eval()
                self._model = model
        return self._model

    def segment_native(self, path):
        from trident.wsi_objects.OpenSlideWSI import OpenSlideWSI
        self.validate_reference_params(dict(target_magnification=self.target_magnification,
            min_area=self.min_area, remove_artifacts=self.remove_artifacts, holes_are_tissue=self.holes_are_tissue))
        with measure_phase('image_loading'):
            wsi = OpenSlideWSI(str(path))
        try:
            with measure_phase('image_loading'):
                from segmenteer.wsi.reader import NativeWSIReader
                calibration = NativeWSIReader("openslide")
                wsi = calibration.initialize_trident(wsi, path)
                width, height = map(int, wsi.get_dimensions())
                spacing = calibration.spacing_from_openslide(wsi, path)
                source_mpp = scalar_mpp(spacing)
                if spacing[0] != spacing[1]:
                    wsi.mpp = source_mpp
                upstream_mpp = positive(wsi.mpp, 'upstream scanner MPP')
            model = self._get_model()
            with measure_phase('algorithm'):
                labels, reduction = wsi.segment_semantic(segmentation_model=model,
                    target_mag=model.target_mag, batch_size=model.batch_size,
                    device=self.device, num_workers=model.num_workers, return_contours=False)
            with measure_phase('output_conversion'):
                labels = np.asarray(labels)
                expected = (round(height * upstream_mpp / 2), round(width * upstream_mpp / 2))
                if labels.shape != expected or labels.dtype != np.uint8 or not all(expected) or not math.isclose(float(reduction), upstream_mpp / 2, rel_tol=1e-9):
                    raise ValueError('TissueQC upstream returned an inconsistent class-map grid.')
                # Retain upstream 8 MPP pooling, artifact and hole handling, and contour filtering.
                if min(expected) < 4:
                    raise ValueError('TissueQC class map too small for upstream 8 MPP pooling.')
            with measure_phase('native_postprocessing'):
                contours = model.to_contours(labels, upstream_mpp, holes_are_tissue=self.holes_are_tissue)
            with measure_phase('output_conversion'):
                shape = (max(1, round(height * spacing[1] / model.mask_mpp)),
                         max(1, round(width * spacing[0] / model.mask_mpp)))
                contour_diagnostics = {}
                mask = rasterize_native_contours(contours, shape, width, height, diagnostics=contour_diagnostics)
            self._last_resolution = dict(target_magnification=5.0, resolution_policy='physical',
                scanner_mpp=list(spacing), upstream_scanner_mpp=upstream_mpp,
                scalar_calibration=scalar_calibration_metadata(spacing, upstream_mpp),
                requested_mpp=2.0, resolved_mpp=[2.0, 2.0],
                upstream_mask_mpp=8.0, class_map_shape=list(expected),
                effective_input_mpp=[spacing[0]*width/expected[1], spacing[1]*height/expected[0]],
                effective_input_mpp_source="upstream_semantic_grid",
                effective_mask_mpp=[spacing[0]*width/shape[1], spacing[1]*height/shape[0]],
                output_stage='upstream_contours_rasterized', remove_artifacts=self.remove_artifacts,
                holes_are_tissue=self.holes_are_tissue, native_contours=contour_diagnostics)
            return MaskPrediction(mask, width, height, spacing)
        finally:
            release = getattr(wsi, 'release', None)
            if not callable(release):
                release = getattr(getattr(wsi, 'img', None), 'close', None)
            if callable(release):
                release()

    def segment(self, path):
        raise ValueError('tissueqc-native requires --format mask.')

    def _segment_path(self, image_path, output_path):
        raise ValueError('tissueqc-native stores the binary prediction directly.')
