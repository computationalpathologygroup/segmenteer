"""External FESI source validation and Rakhlin integration.

Bug et al. (2015) is excluded from the public catalogue because its executable
source and input contract remain unverified. Rakhlin’s colour-based adaptation
is a distinct reference, not a substitute. Neither upstream source is bundled.
"""
from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from types import ModuleType

import numpy as np

from segmenteer.model_cache import prepared_value
from segmenteer.core.base import NumpySegmenter
from segmenteer.wsi.resolution import positive


class _ExternalFESIAdapter(NumpySegmenter):
    APPLY_TO_GRAYSCALE = False
    _DEFAULT_TARGET_MAGNIFICATION = None
    _SOURCE_ENV = 'FESI_UPSTREAM_FILE'
    _HASH_ENV = 'FESI_UPSTREAM_SHA256'
    _ENTRY_ENV = 'FESI_UPSTREAM_ENTRYPOINT'
    _COLOR_ENV = 'FESI_UPSTREAM_COLOR'
    _RAKHLIN = False

    @classmethod
    def validate_reference_params(cls, params):
        if params.get('min_area', 0) != 0 or params.get('min_area_um2') not in (None, 0):
            raise ValueError('Native FESI prohibits additional area filtering.')
        if params.get('device') not in (None, 'cpu'):
            raise ValueError('Native FESI is a CPU algorithm.')
        if params.get('resolution_policy') not in (None, 'physical') or params.get('target_mag') is not None:
            raise ValueError('Native FESI uses a specified physical sampling resolution.')
        if not cls._RAKHLIN and params.get('mpp') is None and params.get('target_magnification') is None:
            raise ValueError('Original FESI has no verified fixed MPP. Specify the sampling resolution for the supplied author implementation.')
        for key in ('mpp', 'target_magnification'):
            if params.get(key) is not None:
                positive(params[key], key)
        if cls._RAKHLIN:
            if params.get('entrypoint') not in (None, 'segment_foreground') or params.get('input_color') not in (None, 'bgr'):
                raise ValueError('Rakhlin uses segment_foreground with BGR input.')

    def __init__(self, mpp: float | None = None, upstream_file: str | Path | None = None,
                 upstream_sha256: str | None = None, entrypoint: str | None = None,
                 input_color: str | None = None, device: str | None = None,
                 min_area: int = 0, min_area_um2: float | None = None, reader=None):
        self.validate_reference_params(locals())
        if mpp is None:
            raise ValueError('Specify an explicit sampling resolution.')
        super().__init__(mpp=mpp, min_area=min_area, min_area_um2=min_area_um2, reader=reader)
        self.device = 'cpu'
        source = upstream_file or (prepared_value('fesi-rakhlin-native', self._SOURCE_ENV) if self._RAKHLIN else os.getenv(self._SOURCE_ENV))
        expected = upstream_sha256 or (prepared_value('fesi-rakhlin-native', self._HASH_ENV) if self._RAKHLIN else os.getenv(self._HASH_ENV))
        if not source or not expected:
            raise ValueError(f'Supply the trusted external Python file and SHA-256 via {self._SOURCE_ENV} and {self._HASH_ENV}. No implementation is substituted.')
        if not isinstance(expected, str) or not re.fullmatch(r'[0-9a-fA-F]{64}', expected):
            raise ValueError('Expected upstream SHA-256 must contain 64 hexadecimal characters.')
        path = Path(source).expanduser().resolve(strict=True)
        if not path.is_file() or path.suffix != '.py':
            raise ValueError('FESI upstream_file must be a trusted Python source file.')
        data = path.read_bytes()
        actual = hashlib.sha256(data).hexdigest()
        if actual != expected.lower():
            raise ValueError('FESI upstream source SHA-256 mismatch.')
        if self._RAKHLIN:
            entrypoint, input_color = 'segment_foreground', 'bgr'
        else:
            entrypoint = entrypoint or os.getenv(self._ENTRY_ENV)
            input_color = input_color or os.getenv(self._COLOR_ENV)
        if not isinstance(entrypoint, str) or not entrypoint.isidentifier():
            raise ValueError('Specify the author-supplied function name via entrypoint or FESI_UPSTREAM_ENTRYPOINT.')
        if input_color not in ('rgb', 'bgr'):
            raise ValueError('Specify the author function input order (rgb or bgr) via input_color or FESI_UPSTREAM_COLOR.')
        self.upstream_file = str(path)
        self.upstream_sha256 = actual
        self.entrypoint = entrypoint
        self.input_color = input_color
        self._source = data
        self._function = None

    @property
    def name(self):
        return 'fesi-external-author-supplied'

    @property
    def prediction_protocol(self):
        return 'fesi-external-author-supplied-mask-v1'

    def _segment_numpy(self, image):
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError('External FESI requires an RGB uint8 thumbnail.')
        if self._function is None:
            path = Path(self.upstream_file)
            if hashlib.sha256(path.read_bytes()).hexdigest() != self.upstream_sha256:
                raise ValueError('FESI upstream source changed after configuration.')
            module = ModuleType('_segmenteer_fesi_external')
            module.__file__ = str(path)
            if self._RAKHLIN:
                # The published standalone function omits these two imports.
                import cv2
                module.__dict__.update(np=np, cv2=cv2)
            exec(compile(self._source, str(path), 'exec'), module.__dict__)
            function = getattr(module, self.entrypoint, None)
            if not callable(function):
                raise ValueError(f'FESI source does not expose callable {self.entrypoint!r}.')
            self._function = function
        # Convert RGB to the function's declared BGR representation only.
        source_image = image if self.input_color == 'rgb' else np.ascontiguousarray(image[..., ::-1])
        labels = np.asarray(self._function(source_image))
        if labels.shape != image.shape[:2] or labels.dtype.kind not in 'buif':
            raise ValueError('External FESI returned an invalid mask shape or dtype.')
        if not np.isin(labels, (0, 1, 255)).all():
            raise ValueError('External FESI returned non-binary labels; refusing to threshold or alter them.')
        return labels.astype(bool, copy=False)

    def segment(self, path):
        raise ValueError(f'{self.name} requires --format mask.')


class FESIRakhlinNative(_ExternalFESIAdapter):
    """Direct call to Rakhlin's modified FESI, not the Bug et al. original."""
    _DEFAULT_TARGET_MAGNIFICATION = 0.5  # Existing Segmenteer 20 MPP baseline, not an upstream specification.
    _SOURCE_ENV = 'FESI_RAKHLIN_FILE'
    _HASH_ENV = 'FESI_RAKHLIN_SHA256'
    _RAKHLIN = True

    @property
    def name(self):
        return 'fesi-rakhlin-native'

    @property
    def prediction_protocol(self):
        return 'fesi-rakhlin-external-colour-mask-v1'
