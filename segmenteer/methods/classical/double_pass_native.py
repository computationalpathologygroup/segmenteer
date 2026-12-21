"""Original Double-Pass WSI pipeline: upstream thumbnail + upstream detector.

Only adapt the original exclusive area threshold to scikit-image's new API,
verify the upstream source identity and store its returned binary raster.
"""
from __future__ import annotations

import hashlib
import inspect
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np

from segmenteer.benchmark.profiling import measure_phase
from segmenteer.benchmark.provenance import digest
from segmenteer.core.base import PathSegmenter
from segmenteer.external_assets import _file_lock
from segmenteer.io.mask_store import MaskPrediction
from segmenteer.model_cache import get_method_model_dir
from segmenteer.wsi.resolution import positive
from .double_pass import VERIFIED_UPSTREAM_COMMIT, _fetch_upstream

_FILES = ('algorithms/get_thumbnail.py', 'algorithms/combined_detector_algorithm.py')


def _verified_sources(root: Path) -> dict[str, bytes]:
    """Use exactly the two audited files from the pinned Git object, not pyc files."""
    def git(*args):
        return subprocess.check_output(['git', '-C', str(root), *args], stderr=subprocess.PIPE, timeout=30)
    if not (root / '.git').exists():
        raise ValueError(f'Double-Pass native requires a Git checkout: {root}')
    if git('rev-parse', 'HEAD').decode().strip() != VERIFIED_UPSTREAM_COMMIT:
        raise ValueError(f'Double-Pass native requires pinned revision {VERIFIED_UPSTREAM_COMMIT}.')
    sources = {}
    for name in _FILES:
        data = git('show', f'{VERIFIED_UPSTREAM_COMMIT}:{name}')
        if (root / name).read_bytes() != data:
            raise ValueError(f'Double-Pass upstream source differs from pinned revision: {name}')
        sources[name] = data
    return sources


def _load_upstream(root: Path, sources: dict[str, bytes]):
    """Load the two original files without invoking their script main blocks."""
    thumb = ModuleType('get_thumbnail')
    thumb.__file__ = str(root / _FILES[0])
    exec(compile(sources[_FILES[0]], thumb.__file__, 'exec'), thumb.__dict__)
    detector = ModuleType('_segmenteer_double_pass_native_upstream')
    detector.__file__ = str(root / _FILES[1])
    # Scope the verified get_thumbnail module to the upstream import.
    absent = object()
    old = sys.modules.get('get_thumbnail', absent)
    try:
        sys.modules['get_thumbnail'] = thumb
        exec(compile(sources[_FILES[1]], detector.__file__, 'exec'), detector.__dict__)
    finally:
        if old is absent:
            sys.modules.pop('get_thumbnail', None)
        else:
            sys.modules['get_thumbnail'] = old
    # Translate the upstream min_size=5000 threshold locally: scikit-image 0.26 may also remove equal-sized objects.
    original = detector.sk_morphology
    remove = original.remove_small_objects
    if 'max_size' in inspect.signature(remove).parameters:
        def preserve_exclusive_min_size(ar, min_size=64, **kwargs):
            return remove(ar, max_size=min_size - 1, **kwargs)
        detector.sk_morphology = SimpleNamespace(remove_small_objects=preserve_exclusive_min_size)
    return detector.generate_thumbnail, detector.DoublePass()


class DoublePassNative(PathSegmenter):
    """Authors' original OpenSlide thumbnail and DoublePass at 10 µm/px."""

    @staticmethod
    def validate_reference_params(params):
        if positive(params.get('target_magnification', 1.0)) != 1.0:
            raise ValueError('Double-Pass native uses the published 1x nominal / 10 MPP resolution.')
        if params.get('mpp') is not None and positive(params['mpp'], 'mpp') != 10.0:
            raise ValueError('Double-Pass native uses 10 MPP.')
        if params.get('resolution_policy') not in (None, 'physical') or params.get('target_mag') is not None:
            raise ValueError('Double-Pass native uses fixed physical resolution.')
        if params.get('min_area', 0) != 0 or params.get('min_area_um2') not in (None, 0):
            raise ValueError('Double-Pass native prohibits additional area filtering.')
        if params.get('device') not in (None, 'cpu'):
            raise ValueError('Double-Pass native is a CPU algorithm.')
        if params.get('revision', VERIFIED_UPSTREAM_COMMIT) != VERIFIED_UPSTREAM_COMMIT:
            raise ValueError('Double-Pass native requires the pinned upstream revision.')

    def __init__(self, upstream_dir: str | Path | None = None, revision: str = VERIFIED_UPSTREAM_COMMIT,
                 auto_checkout: bool = True, runtime_sha256: str | None = None,
                 target_magnification: float = 1.0, mpp: float | None = None,
                 resolution_policy: str = 'physical', device: str | None = None,
                 min_area: int = 0, min_area_um2: float | None = None, reader=None):
        self.validate_reference_params(locals())
        if mpp is not None and target_magnification != 1.0:
            raise ValueError('Specify only one resolution parameter.')
        super().__init__(min_area=0, reader=reader)
        if upstream_dir is None:
            root = get_method_model_dir('double-pass') / 'upstream'
            with _file_lock(root.parent / '.upstream.checkout.lock'):
                if not root.exists():
                    if not auto_checkout:
                        raise FileNotFoundError(f'Missing original Double-Pass checkout: {root}')
                    _fetch_upstream(root, revision)
        else:
            root = Path(upstream_dir).expanduser().resolve()
        root = root.resolve()
        self._sources = _verified_sources(root)
        self.runtime_sha256 = digest({n: hashlib.sha256(b).hexdigest() for n, b in self._sources.items()})
        if runtime_sha256 is not None and runtime_sha256 != self.runtime_sha256:
            raise ValueError('Double-Pass source identity differs from saved configuration.')
        self.upstream_dir = str(root)
        self.revision = revision
        self.auto_checkout = bool(auto_checkout)
        self.target_magnification = 1.0
        self.resolution_policy = 'physical'
        self.device = 'cpu'
        self.min_area_um2 = min_area_um2
        self._runtime = None

    @property
    def name(self):
        return 'double-pass-native'

    @property
    def prediction_protocol(self):
        return 'double-pass-upstream-tissue-mask-v1'

    def segment_native(self, path):
        self.validate_reference_params(vars(self))
        if self._runtime is None:
            self._runtime = _load_upstream(Path(self.upstream_dir), self._sources)
        thumbnail_fn, detector = self._runtime
        with measure_phase('image_loading'):
            # Use framework calibration only; retain upstream thumbnail interpolation and RGB conversion.
            import openslide
            slide = openslide.OpenSlide(str(path))
            try:
                width, height = map(int, slide.level_dimensions[0])
                from segmenteer.wsi.reader import NativeWSIReader
                spacing = NativeWSIReader("openslide").spacing_from_openslide(slide, path)
            finally:
                slide.close()
            image = thumbnail_fn(str(path), target_mpp=10.0)
            if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3 or not image.size:
                raise ValueError('Original Double-Pass thumbnail generation failed or returned invalid RGB.')
        with measure_phase('algorithm'):
            labels = np.asarray(detector.detect_tissue(image))
        with measure_phase('output_conversion'):
            if labels.shape != image.shape[:2] or labels.dtype.kind not in 'bui' or not np.isin(labels, (0, 1, 255)).all():
                raise ValueError('Original Double-Pass returned invalid mask labels or geometry.')
            mask = labels != 0
            self._last_resolution = dict(target_magnification=1.0, resolution_policy='physical',
                scanner_mpp=list(spacing), resolved_mpp=[10.0, 10.0 * spacing[1] / spacing[0]],
                effective_input_mpp=[width * spacing[0] / image.shape[1], height * spacing[1] / image.shape[0]],
                effective_input_mpp_source="upstream_thumbnail_grid",
                effective_mask_mpp=[width * spacing[0] / mask.shape[1], height * spacing[1] / mask.shape[0]])
            return MaskPrediction(mask, width, height, spacing)

    def segment(self, path):
        raise ValueError('double-pass-native requires --format mask.')

    def _segment_path(self, image_path, output_path):
        raise ValueError('double-pass-native stores the upstream raster directly.')
