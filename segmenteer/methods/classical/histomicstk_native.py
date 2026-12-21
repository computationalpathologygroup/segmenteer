"""Direct HistomicsTK 1.4.0 tissue detection, without algorithm changes.

The array APIs do not prescribe a physical resolution. The default 20 MPP
uses Segmenteer's default sampling; other explicit resolutions are
separate configurations. Saliency returns all retained regions, not only its
largest-region output. No empty-image shortcut or extra morphology is applied.
"""
from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

import numpy as np

from segmenteer.core.base import NumpySegmenter
from segmenteer.methods.classical.histomicstk import HistomicsTKMaskType
from segmenteer.wsi.resolution import positive

_UPSTREAM_VERSION = '1.4.0'


class HistomicsTKNative(NumpySegmenter):
    APPLY_TO_GRAYSCALE = False
    _DEFAULT_TARGET_MAGNIFICATION = 0.5

    @staticmethod
    def validate_reference_params(params):
        if params.get('min_area', 0) != 0 or params.get('min_area_um2') not in (None, 0):
            raise ValueError('Native HistomicsTK prohibits additional area filtering.')
        if params.get('device') not in (None, 'cpu'):
            raise ValueError('Native HistomicsTK is a CPU algorithm.')
        if params.get('resolution_policy') not in (None, 'physical') or params.get('target_mag') is not None:
            raise ValueError('Native HistomicsTK uses physical sampling resolution.')
        if params.get('upstream_version', _UPSTREAM_VERSION) != _UPSTREAM_VERSION:
            raise ValueError(f'Native HistomicsTK requires version {_UPSTREAM_VERSION}.')
        HistomicsTKMaskType(params.get('mask_type', HistomicsTKMaskType.SALIENCY))
        for key in ('mpp', 'target_magnification'):
            if params.get(key) is not None:
                positive(params[key], key)

    def __init__(self, mpp: float = 20.0,
                 mask_type: HistomicsTKMaskType = HistomicsTKMaskType.SALIENCY,
                 upstream_version: str = _UPSTREAM_VERSION,
                 device: str | None = None, min_area: int = 0,
                 min_area_um2: float | None = None, reader=None):
        self.validate_reference_params(locals())
        try:
            installed = version('histomicstk')
        except PackageNotFoundError as exc:
            raise ImportError('Install HistomicsTK with uv sync --locked --extra histomicstk.') from exc
        if installed != upstream_version:
            raise ValueError(f'Native HistomicsTK requires {upstream_version}; installed {installed}.')
        super().__init__(mpp=mpp, min_area=min_area, min_area_um2=min_area_um2, reader=reader)
        self.mask_type = HistomicsTKMaskType(mask_type)
        self.upstream_version = installed
        self.device = 'cpu'

    @property
    def name(self):
        return 'histomicstk-native'

    @property
    def prediction_protocol(self):
        return f'histomicstk-{self.upstream_version}-{self.mask_type.value}-all-tissue-v1'

    def _segment_numpy(self, image):
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError('Native HistomicsTK requires an RGB uint8 thumbnail.')
        if self.mask_type == HistomicsTKMaskType.SIMPLE:
            from histomicstk.segmentation import simple_mask
            mask = np.asarray(simple_mask(image))
            if mask.shape != image.shape[:2] or mask.dtype.kind not in 'bui' or not np.isin(mask, (0, 1)).all():
                raise ValueError('Original HistomicsTK simple_mask returned invalid binary output.')
            return mask.astype(bool, copy=False)
        from histomicstk.saliency.tissue_detection import get_tissue_mask
        labeled, _largest = get_tissue_mask(image)
        labeled = np.asarray(labeled)
        if labeled.shape != image.shape[:2] or labeled.dtype.kind not in 'bui' or np.any(labeled < 0):
            raise ValueError('Original HistomicsTK get_tissue_mask returned invalid labels.')
        return labeled > 0

    def segment(self, path):
        raise ValueError(f'{self.name} requires --format mask.')
