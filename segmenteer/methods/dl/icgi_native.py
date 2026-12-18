"""Direct ICGI WSI inference, without per-slide processes or PNG round trips.

Uses the authors' reader, preprocessor, predictor and logit-to-mask conversion.
The optional upstream postprocessing rules are off, as in the original CLI.
"""
from __future__ import annotations

from contextlib import nullcontext
import importlib.util
from importlib.metadata import distribution
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from segmenteer.benchmark.profiling import measure_phase
from segmenteer.core.base import PathSegmenter
from segmenteer.core.runtime import resolve_torch_device
from segmenteer.external_assets import sha256
from segmenteer.io.mask_store import MaskPrediction, _validate_extent
from segmenteer.model_cache import get_method_model_dir
from segmenteer.wsi.resolution import positive
from .icgi import _REQUIRED, _missing_model_files, get_icgi_model_dir
from ._icgi_predict import _icgi_numpy_safe_globals

UPSTREAM_REVISION = '15eae3995c3fac9c0a31c6ac92b29eb36ecb903d'


def _source_identity():
    """Verify the installed fork and record its actual Python source identity."""
    spec = importlib.util.find_spec('nnunetv2')
    if spec is None or spec.origin is None:
        raise ImportError('Install the locked ICGI nnU-Net fork: uv sync --locked --extra icgi --extra openslide.')
    root = Path(spec.origin).resolve().parent
    if not (root / 'inference/predict_tissue.py').is_file():
        raise ImportError('ICGI native requires the authors’ customized nnU-Net fork, not stock nnunetv2.')
    record = distribution('nnunetv2').read_text('direct_url.json')
    revision = json.loads(record).get('vcs_info', {}).get('commit_id') if record else None
    if revision != UPSTREAM_REVISION:
        raise ValueError(f'ICGI native requires the pinned upstream Git revision {UPSTREAM_REVISION}; found {revision!r}. Install with uv sync --locked.')
    files = sorted(root.rglob('*.py'))
    h = hashlib.sha256()
    for path in files:
        h.update(path.relative_to(root).as_posix().encode() + b'\0' + sha256(path).encode() + b'\0')
    return h.hexdigest()


def _stat(path):
    s = path.stat()
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)


def _asset_identity(root, variant):
    hashes, stats = {}, {}
    for name in _REQUIRED[variant]:
        path = root / name
        before = _stat(path)
        hashes[name] = sha256(path)
        if before != _stat(path):
            raise ValueError(f'ICGI model asset changed during hashing: {path}')
        stats[name] = before
    return hashes, stats


def _load_runtime():
    from nnunetv2.inference.predict_tissue import TissueNNUnetPredictor
    from nnunetv2.preprocessing.preprocessors.default_preprocessor import DefaultPreprocessor
    from nnunetv2.inference.export_prediction import convert_predicted_logits_to_segmentation_with_correct_shape
    from nnunetv2.utilities.utils import image_from_scan
    return (TissueNNUnetPredictor, DefaultPreprocessor, image_from_scan,
            convert_predicted_logits_to_segmentation_with_correct_shape)


def _check_device(device, torch):
    d = torch.device(device)
    if d.type == 'cuda':
        index = d.index if d.index is not None else torch.cuda.current_device() if torch.cuda.is_available() else 0
        if not torch.cuda.is_available() or index >= torch.cuda.device_count():
            raise RuntimeError('ICGI native requested unavailable CUDA device.')
    elif d.type == 'mps':
        if not getattr(torch.backends, 'mps', None) or not torch.backends.mps.is_available():
            raise RuntimeError('ICGI native requested unavailable MPS device.')
    elif d.type != 'cpu':
        raise ValueError('ICGI native supports CPU, CUDA or MPS.')
    return d


class _ICGINative(PathSegmenter):
    MODEL_FOLDER = 'trained_on_10um'
    CHECKPOINT = 'checkpoint_10um.pth'

    @staticmethod
    def validate_reference_params(params):
        if (params.get('target_magnification') not in (None, 1.0)
                or params.get('mpp') not in (None, 10.0)
                or params.get('target_mag') is not None
                or params.get('resolution_policy') not in (None, 'physical')):
            raise ValueError('ICGI native requires physical 10 MPP (nominal 1x).')
        if params.get('min_area', 0) != 0 or params.get('min_area_um2') not in (None, 0):
            raise ValueError('ICGI native prohibits additional area filtering.')
        if params.get('device') is not None and not (params['device'] in ('auto', 'cpu', 'cuda', 'mps') or str(params['device']).startswith('cuda:') and str(params['device'])[5:].isdigit()):
            raise ValueError('ICGI native supports CPU, CUDA or MPS.')

    def __init__(self, target_magnification: float = 1.0, device: str | None = None,
                 model_dir: str | None = None, model_hashes: dict | None = None,
                 upstream_sha256: str | None = None, min_area: int = 0,
                 min_area_um2: float | None = None, mpp: float | None = None,
                 resolution_policy: str = 'physical', reader=None):
        self.validate_reference_params(dict(target_magnification=target_magnification, mpp=mpp,
            resolution_policy=resolution_policy, device=device, min_area=min_area, min_area_um2=min_area_um2))
        super().__init__(min_area=0, reader=reader)
        self.target_magnification = 1.0
        self.device = resolve_torch_device(device)
        if os.getenv('nnUNet_compile', '').lower() in ('true', '1', 't'):
            raise ValueError('ICGI native uses upstream default (no optional torch.compile).')
        self.upstream_sha256 = _source_identity()
        if upstream_sha256 is not None and upstream_sha256 != self.upstream_sha256:
            raise ValueError('ICGI upstream source differs from the saved configuration.')
        home = os.environ.get('SEGMENTEER_ICGI_HOME')
        if model_dir is not None or home:
            root = Path(model_dir or Path(home) / 'models' / self.MODEL_FOLDER).expanduser().resolve()
            if root.name == self.MODEL_FOLDER:
                missing = _missing_model_files(root.parent, self.MODEL_FOLDER)
            else:
                missing = [n for n in _REQUIRED[self.MODEL_FOLDER] if not (root/n).is_file() or not (root/n).stat().st_size]
            if missing:
                raise ValueError(f'Missing or corrupt ICGI assets in {root}: {missing}')
        else:
            cache = get_method_model_dir('icgi')
            root = cache / self.MODEL_FOLDER
            # Do not silently replace a previously verified but corrupted cache.
            if (cache / 'icgi_asset_hashes.json').is_file() or model_hashes is not None:
                missing = _missing_model_files(cache, self.MODEL_FOLDER)
                if missing:
                    raise ValueError(f'Missing or corrupt ICGI assets in {root}: {missing}')
            else:
                root = get_icgi_model_dir(self.MODEL_FOLDER)
        self.model_dir = str(root.resolve())
        self.model_hashes, self._asset_stats = _asset_identity(Path(self.model_dir), self.MODEL_FOLDER)
        if model_hashes is not None and model_hashes != self.model_hashes:
            raise ValueError('ICGI checkpoint/plans/dataset SHA-256 mismatch.')
        self._predictor = None
        self._preprocessor = None
        self._read = None
        self._convert = None

    @property
    def resolution_policy(self):
        return 'physical'

    @property
    def prediction_protocol(self):
        return 'icgi-upstream-wsi-binary-v1'

    def _get_predictor(self):
        if self._predictor is None:
            import torch
            with measure_phase('model_initialization'):
                device = _check_device(self.device, torch)
                if _source_identity() != self.upstream_sha256:
                    raise ValueError('ICGI upstream source changed after configuration.')
                if any(_stat(Path(self.model_dir)/n) != stat for n, stat in self._asset_stats.items()):
                    raise ValueError('ICGI model assets changed after configuration.')
                if os.getenv('nnUNet_compile', '').lower() in ('true', '1', 't'):
                    raise ValueError('Optional nnUNet_compile is not allowed in ICGI native.')
                predictor_cls, preprocessor_cls, read, convert = _load_runtime()
                predictor = predictor_cls(tile_step_size=0.5, use_gaussian=True, use_mirroring=True,
                    perform_everything_on_device=True, device=device, verbose=False,
                    verbose_preprocessing=False, allow_tqdm=False)
                # Retain restricted checkpoint loading for supported types.
                safe = getattr(torch.serialization, 'safe_globals', None)
                with safe(_icgi_numpy_safe_globals()) if safe else nullcontext():
                    predictor.initialize_from_trained_tissue_model_folder(self.model_dir,
                        use_folds='all', checkpoint_name=self.CHECKPOINT)
                if any(_stat(Path(self.model_dir)/n) != stat for n, stat in self._asset_stats.items()):
                    raise ValueError('ICGI model assets changed during initialization.')
                self._preprocessor = preprocessor_cls(verbose=False)
                self._read, self._convert = read, convert
                self._predictor = predictor
        return self._predictor

    def segment_native(self, path):
        import torch
        import openslide
        self.validate_reference_params(dict(target_magnification=self.target_magnification, min_area=self.min_area))
        predictor = self._get_predictor()
        # Use image_from_scan for upstream WSI reading, BGR/alpha, bounds and INTER_AREA behavior.
        with measure_phase('image_loading'):
            with openslide.open_slide(str(path)) as slide:
                width, height = map(int, slide.dimensions)
            image, info = self._read(str(path), 10, 'CCCCCC')
            spacing = tuple(positive(float(info[f'lvl0_mpp-{a}']), 'scanner MPP') for a in ('x', 'y'))
            origin = (int(info['lvl0_start_col']), int(info['lvl0_start_row']))
            extent = (int(info['lvl0_width']), int(info['lvl0_height']))
            _validate_extent(origin, extent, width, height)
            expected = (int(info['target_height']), int(info['target_width']))
            if expected != (round(extent[1] / (10 / spacing[1])), round(extent[0] / (10 / spacing[0]))):
                raise ValueError('ICGI upstream output grid is inconsistent with its 10 MPP geometry.')
            if image.dtype != np.uint8 or image.shape != (*expected, 3) or min(expected) <= 0:
                raise ValueError('Unexpected ICGI upstream WSI grid.')
        with measure_phase('preprocessing'):
            # Match DefaultPreprocessor.run_case WSI axes and spacing while retaining reader geometry.
            props = {'spacing': (999, 1, 1)}
            data, _ = self._preprocessor.run_case_npy(np.moveaxis(image, -1, 0)[:, None], None,
                props, predictor.plans_manager, predictor.configuration_manager, predictor.dataset_json)
            del image
        with measure_phase('algorithm_only'):
            logits = predictor.predict_logits_from_preprocessed_data(torch.from_numpy(data).to(predictor.device)).cpu()
            del data
        with measure_phase('native_postprocessing'):
            # Convert with the upstream export function; default pp_cfg is absent and NaturalImage2DIO writes seg[0].
            labels = np.asarray(self._convert(logits, predictor.plans_manager,
                predictor.configuration_manager, predictor.label_manager, props, return_probabilities=False))
        with measure_phase('output_conversion'):
            if labels.shape != (1, *expected) or not np.isin(labels, (0, 1)).all():
                raise ValueError(f'Unexpected ICGI output shape or labels: {labels.shape}; expected (1, {expected}).')
            mask = labels[0].astype(bool, copy=False)
        self._last_resolution = dict(target_magnification=1.0, resolution_policy='physical',
            scanner_mpp=list(spacing), resolved_mpp=[10.0, 10.0],
            effective_mask_mpp=[extent[0]*spacing[0]/expected[1], extent[1]*spacing[1]/expected[0]],
            effective_input_mpp=[extent[0]*spacing[0]/expected[1], extent[1]*spacing[1]/expected[0]],
            effective_input_mpp_source="upstream_wsi_image_grid",
            origin_level0=list(origin), extent_level0=list(extent))
        return MaskPrediction(mask, width, height, spacing, origin_level0=origin, extent_level0=extent)

    def segment(self, path):
        raise ValueError('ICGI native requires --format mask.')

    def _segment_path(self, image_path, output_path):
        raise ValueError('ICGI native stores the original raster directly.')


class ICGINnUNetV2Native(_ICGINative):
    @property
    def name(self):
        return 'icgi-nnunetv2-native'


class ICGIResEncNative(_ICGINative):
    MODEL_FOLDER = 'trained_on_10um_ResEnc'
    CHECKPOINT = 'checkpoint_10um_ResEnc.pth'

    @property
    def name(self):
        return 'icgi-resenc-native'
