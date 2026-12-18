"""Invoke the original CirculatoryHealth EntropyMasker v1.0.0 script.

No third-party source is bundled or rewritten. The public script expects an
image file and writes a mask file; its two missing scikit-image names are
supplied in an isolated execution namespace. See the upstream CC BY-NC-ND
4.0 terms before using the method.
"""
from __future__ import annotations

import hashlib
import math
import os
import re
import sys
import tempfile
from pathlib import Path
from threading import RLock

import numpy as np
from PIL import Image

from segmenteer.model_cache import prepared_value
from segmenteer.core.base import NumpySegmenter
from segmenteer.wsi.resolution import positive

_REFERENCE_MPP = 8.36  # Approximate sampling in Song et al. (2023), not a script requirement.
_ARGV_LOCK = RLock()


class EntropyMaskerNative(NumpySegmenter):
    """Original external CLI, with no added segmentation or postprocessing."""

    APPLY_TO_GRAYSCALE = False
    _DEFAULT_TARGET_MAGNIFICATION = 10.0 / _REFERENCE_MPP

    @staticmethod
    def validate_reference_params(params):
        if params.get('min_area', 0) != 0 or params.get('min_area_um2') not in (None, 0):
            raise ValueError('Native EntropyMasker prohibits additional area filtering.')
        if params.get('device') not in (None, 'cpu'):
            raise ValueError('Native EntropyMasker is a CPU algorithm.')
        if params.get('resolution_policy') not in (None, 'physical') or params.get('target_mag') is not None:
            raise ValueError('Native EntropyMasker uses physical sampling resolution.')
        if params.get('mpp') is not None and not math.isclose(positive(params['mpp'], 'mpp'), _REFERENCE_MPP, rel_tol=0, abs_tol=1e-12):
            raise ValueError('Native EntropyMasker reference uses 8.36 MPP (published experimental sampling).')
        if params.get('target_magnification') is not None and not math.isclose(positive(params['target_magnification']), 10.0 / _REFERENCE_MPP, rel_tol=0, abs_tol=1e-12):
            raise ValueError('Native EntropyMasker reference uses 8.36 MPP (published experimental sampling).')

    def __init__(self, mpp: float = _REFERENCE_MPP, upstream_file: str | Path | None = None,
                 upstream_sha256: str | None = None, device: str | None = None,
                 min_area: int = 0, min_area_um2: float | None = None, reader=None):
        self.validate_reference_params(locals())
        super().__init__(mpp=mpp, min_area=min_area, min_area_um2=min_area_um2, reader=reader)
        self.device = 'cpu'
        source = upstream_file or prepared_value('entropy-masker-native', 'ENTROPYMASKER_UPSTREAM_FILE')
        expected = upstream_sha256 or prepared_value('entropy-masker-native', 'ENTROPYMASKER_UPSTREAM_SHA256')
        if not source or not expected:
            raise ValueError('Supply the reviewed original EntropyMaster/entropyMasker.py and its trusted SHA-256 via ENTROPYMASKER_UPSTREAM_FILE and ENTROPYMASKER_UPSTREAM_SHA256. No alternative algorithm is substituted.')
        if not isinstance(expected, str) or not re.fullmatch(r'[0-9a-fA-F]{64}', expected):
            raise ValueError('Expected upstream SHA-256 must contain 64 hexadecimal characters.')
        path = Path(source).expanduser().resolve(strict=True)
        if not path.is_file() or path.suffix != '.py':
            raise ValueError('EntropyMasker upstream_file must be the trusted Python script.')
        data = path.read_bytes()
        actual = hashlib.sha256(data).hexdigest()
        if actual != expected.lower():
            raise ValueError('EntropyMasker upstream source SHA-256 mismatch.')
        self.upstream_file = str(path)
        self.upstream_sha256 = actual
        self._source = data
        self._code = None

    @property
    def name(self):
        return 'entropy-masker-native'

    @property
    def prediction_protocol(self):
        return 'entropymasker-original-cli-mask-v1'

    def _segment_numpy(self, image):
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError('Native EntropyMasker requires an RGB uint8 thumbnail.')
        if self._code is None:
            if hashlib.sha256(Path(self.upstream_file).read_bytes()).hexdigest() != self.upstream_sha256:
                raise ValueError('EntropyMasker upstream source changed after configuration.')
            self._code = compile(self._source, self.upstream_file, 'exec')
        # The upstream CLI uses cv2.imread(..., 0) and writes a mask. PNG
        # preserves the RGB thumbnail without adding lossy recompression.
        from skimage import measure
        with tempfile.TemporaryDirectory(prefix='segmenteer-entropy-') as tmp:
            input_path = Path(tmp) / 'input.png'
            output_path = Path(tmp) / 'mask.png'
            Image.fromarray(image).save(input_path)
            # Supply the two missing imports in the verified script namespace; execute the original CLI statements.
            namespace = {'__name__': '__main__', '__file__': self.upstream_file,
                         '__package__': None, 'measure': measure, 'regionprops': measure.regionprops}
            with _ARGV_LOCK:
                old_argv = sys.argv
                try:
                    sys.argv = [self.upstream_file, '--input_img', str(input_path), '--output_img', str(output_path)]
                    exec(self._code, namespace)
                except SystemExit as exc:
                    raise RuntimeError(f'Original EntropyMasker exited with status {exc.code!r}.') from exc
                finally:
                    sys.argv = old_argv
            if not output_path.is_file():
                raise RuntimeError('Original EntropyMasker did not write its mask.')
            with Image.open(output_path) as output:
                mask = np.array(output)
        if mask.shape != image.shape[:2] or mask.dtype.kind not in 'buif':
            raise ValueError('Original EntropyMasker returned an invalid mask shape or dtype.')
        if not np.isin(mask, (0, 255)).all():
            raise ValueError('Original EntropyMasker returned non-binary labels; refusing to alter them.')
        return mask.astype(bool, copy=False)

    def segment(self, path):
        raise ValueError(f'{self.name} requires --format mask.')
