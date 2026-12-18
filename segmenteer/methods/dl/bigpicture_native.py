"""Tissue segmentation using the published BigPicture public API."""
from __future__ import annotations

import importlib
import importlib.util
from importlib.metadata import distribution, PackageNotFoundError
import json
import logging
import os
import re
from pathlib import Path
from threading import RLock
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

from segmenteer.benchmark.profiling import measure_phase
from segmenteer.core.base import NumpySegmenter
from segmenteer.external_assets import sha256

UPSTREAM_REVISION = '6d97a25a8255f591eb2c705611a32a5f56101a25'
MODEL_FILE = 'fcnn_c.keras'
_LOCK = RLock()


def _module_file() -> Path:
    spec = importlib.util.find_spec('tissue_segmentation')
    if spec is None or spec.origin is None:
        raise ImportError('Install the pinned BigPicture package with uv sync --extra bigpicture.')
    # uv's pinned Git installation normally records the commit in PEP 610
    # metadata. Reject a different known revision; an installation without
    # this metadata is identified by its actual source and checkpoint hashes.
    try:
        record = distribution('tissue-segmentation').read_text('direct_url.json')
    except PackageNotFoundError:
        record = None
    if record:
        revision = json.loads(record).get('vcs_info', {}).get('commit_id')
        if revision is not None and revision != UPSTREAM_REVISION:
            raise ValueError(f'BigPicture upstream revision {revision} does not match {UPSTREAM_REVISION}.')
    return Path(spec.origin).resolve(strict=True)


def _stat_key(path: Path):
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def _fingerprint(path: Path):
    before = _stat_key(path)
    digest = sha256(path)
    if before != _stat_key(path):
        raise ValueError(f'BigPicture asset changed during verification: {path}')
    return digest, before


class BigPictureNative(NumpySegmenter):
    APPLY_TO_GRAYSCALE = False
    _ALLOW_OUTPUT_GRID_MISMATCH = True
    _DEFAULT_TARGET_MAGNIFICATION = 1.25

    @staticmethod
    def validate_reference_params(params):
        if (params.get('mpp') not in (None, 8.0)
                or params.get('target_magnification') not in (None, 1.25)
                or params.get('resolution_policy') not in (None, 'physical')):
            raise ValueError('bigpicture-native requires physical 8 MPP (nominal 1.25x).')
        if params.get('min_area', 0) != 0 or params.get('min_area_um2') not in (None, 0):
            raise ValueError('bigpicture-native does not allow additional area filtering.')

    def __init__(self, mpp: float = 8.0, device: str | None = None,
                 min_area: int = 0, min_area_um2: float | None = None,
                 reader=None, checkpoint_sha256: str | None = None,
                 upstream_sha256: str | None = None, checkpoint_path: str | None = None,
                 local_model_path: str | None = None):
        if checkpoint_path is not None and local_model_path is not None:
            raise ValueError("Specify one BigPicture checkpoint path.")
        checkpoint_path = checkpoint_path or local_model_path
        self.validate_reference_params(dict(mpp=mpp, min_area=min_area, min_area_um2=min_area_um2))
        super().__init__(mpp=mpp, min_area=min_area, min_area_um2=min_area_um2, reader=reader)
        # Do not initialize TensorFlow just to discover whether a run is complete.
        # CPU is the deterministic default; explicitly request CUDA for GPU jobs.
        self.device = str(device or os.getenv('SEGMENTEER_DEVICE', 'cpu')).strip().lower()
        if self.device in ('', 'auto'):
            self.device = 'cpu'
        if not re.fullmatch(r'cpu|cuda(?::[0-9]+)?', self.device):
            raise ValueError('bigpicture-native supports cpu or cuda[:index].')
        self._source_path = _module_file()
        self._packaged_checkpoint = self._source_path.parent / MODEL_FILE
        self._checkpoint_path = (Path(checkpoint_path).expanduser().resolve(strict=True)
                                 if checkpoint_path is not None else self._packaged_checkpoint)
        if checkpoint_path is not None and sha256(self._checkpoint_path) != sha256(self._packaged_checkpoint):
            raise ValueError('BigPicture checkpoint SHA-256 mismatch with the published packaged model.')
        self.upstream_sha256, self._source_stat = _fingerprint(self._source_path)
        self.checkpoint_sha256, self._checkpoint_stat = _fingerprint(self._checkpoint_path)
        if upstream_sha256 is not None and upstream_sha256 != self.upstream_sha256:
            raise ValueError('BigPicture upstream source SHA-256 mismatch.')
        if checkpoint_sha256 is not None and checkpoint_sha256 != self.checkpoint_sha256:
            raise ValueError('BigPicture checkpoint SHA-256 mismatch.')
        if checkpoint_path is not None:
            self.local_model_path = str(self._checkpoint_path)
        self._upstream = None
        self._tf = None
        self._tf_device = None

    @property
    def checkpoint_path(self):
        return self._checkpoint_path

    @property
    def name(self):
        return 'bigpicture-native'

    @property
    def prediction_protocol(self):
        return 'bigpicture-public-api-full-extent-v2'

    def _initialize_runtime(self):
        if self._upstream is not None:
            return
        if _stat_key(self._source_path) != self._source_stat:
            raise ValueError('BigPicture source changed after configuration.')
        import tensorflow as tf
        if self.device == 'cpu':
            # Enforce CPU visibility before TensorFlow initializes devices.
            tf.config.set_visible_devices([], 'GPU')
            tf_device = '/CPU:0'
        else:
            index = int(self.device.split(':')[1]) if ':' in self.device else 0
            if index >= len(tf.config.list_logical_devices('GPU')):
                raise RuntimeError(f'BigPicture requested unavailable TensorFlow GPU: {self.device}')
            tf_device = f'/GPU:{index}'
        upstream = importlib.import_module('tissue_segmentation')
        if Path(upstream.__file__).resolve() != self._source_path:
            raise ValueError('BigPicture imported a different upstream module.')
        self._tf, self._tf_device, self._upstream = tf, tf_device, upstream

    @contextmanager
    def _local_checkpoint_loader(self):
        """Redirect the upstream packaged checkpoint request to an identical local file."""
        if self._checkpoint_path == self._packaged_checkpoint:
            yield
            return
        models = self._upstream.keras.models
        load_model = models.load_model
        def resolve(path, *args, **kwargs):
            if Path(path).resolve() == self._packaged_checkpoint.resolve():
                path = str(self._checkpoint_path)
            return load_model(path, *args, **kwargs)
        with patch.object(models, 'load_model', resolve):
            yield

    def _segment_numpy(self, image):
        if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
            raise ValueError('BigPicture requires uint8 RGB input.')
        with _LOCK:
            if self._upstream is None:
                with measure_phase('model_initialization'):
                    self._initialize_runtime()
            upstream = self._upstream
            if _stat_key(self._source_path) != self._source_stat or _stat_key(self.checkpoint_path) != self._checkpoint_stat:
                raise ValueError('BigPicture source or checkpoint changed after configuration.')
            # Entire original public call, including its model loading, preprocessing,
            # network and postprocessing. Never alter the probability grid.
            with self._tf.device(self._tf_device), self._local_checkpoint_loader():
                try:
                    mask = np.asarray(upstream.create_tissue_mask(image))
                except ValueError as exc:
                    # The original largest-object selection calls argmax on an
                    # empty array if no foreground exists. Recover only the actual
                    # empty binary raster in that specific upstream traceback.
                    from segmenteer.methods.dl.bigpicture import BigPictureSegmenter
                    mask = BigPictureSegmenter._empty_upstream_selection_mask(exc)
                    if mask is None:
                        raise
                    logging.getLogger(__name__).warning('BigPicture returned no tissue components; saving empty upstream mask.')
        if mask.ndim != 2 or not mask.size:
            raise ValueError(f'BigPicture upstream returned an invalid mask shape: {mask.shape}.')
        if mask.dtype != np.bool_ and not np.isin(mask, (0, 1)).all():
            raise ValueError('BigPicture upstream returned a non-binary mask.')
        if mask.shape != image.shape[:2]:
            logging.getLogger(__name__).warning(
                'BigPicture upstream mask %s differs from input %s; preserving raster, mapping it to the full input extent.',
                mask.shape, image.shape[:2])
        return mask.astype(bool, copy=False)

    def segment_native(self, path):
        self.validate_reference_params(dict(mpp=self.mpp, target_magnification=self.target_magnification,
            resolution_policy=self.resolution_policy, min_area=self.min_area, min_area_um2=self.min_area_um2))
        return super().segment_native(path)

    def segment(self, path):
        raise ValueError('bigpicture-native requires --format mask.')
