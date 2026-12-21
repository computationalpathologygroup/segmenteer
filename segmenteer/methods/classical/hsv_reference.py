"""Virchow publication protocol for tissue segmentation.

This reference does not use a fixed physical MPP. The downsample factor is fixed;
record the actual per-slide sampling grid instead of imposing a nominal MPP.
"""
from __future__ import annotations

import numpy as np

from segmenteer.benchmark.profiling import measure_phase
from segmenteer.core.base import PathSegmenter
from segmenteer.io.mask_store import MaskPrediction


def _calibration(slide, path):
    from segmenteer.wsi.reader import NativeWSIReader
    return NativeWSIReader("openslide").spacing_from_openslide(slide, path)


class _ScannerDownsampleReference(PathSegmenter):
    _DOWNSAMPLE = 0

    @classmethod
    def validate_reference_params(cls, params):
        if any(params.get(k) is not None for k in ('mpp', 'target_magnification', 'target_mag')):
            raise ValueError('This reference uses fixed scanner-relative downsampling, not an absolute magnification or MPP.')
        if params.get('resolution_policy') not in (None, 'scanner_relative'):
            raise ValueError('This reference requires scanner_relative resolution.')
        if params.get('downsample', cls._DOWNSAMPLE) != cls._DOWNSAMPLE:
            raise ValueError(f'This reference requires {cls._DOWNSAMPLE}x downsampling.')
        if params.get('min_area', 0) != 0 or params.get('min_area_um2') not in (None, 0):
            raise ValueError('Reference methods prohibit additional area filtering.')
        if params.get('device') not in (None, 'cpu'):
            raise ValueError('Reference HSV methods are CPU algorithms.')

    def _init_reference(self, resolution_policy, downsample, device, min_area, min_area_um2, reader):
        self.validate_reference_params(locals())
        super().__init__(min_area=0, reader=reader)
        self.resolution_policy = resolution_policy or 'scanner_relative'
        self.downsample = downsample
        self.device = 'cpu'
        self.min_area_um2 = min_area_um2

    def _prediction(self, mask, dimensions, spacing, *, extent=None, **extra):
        w, h = dimensions
        ew, eh = extent or dimensions
        self._last_resolution = dict(resolution_policy=self.resolution_policy,
            target_downsample=self.downsample, scanner_mpp=list(spacing),
            resolved_mpp=[s*self.downsample for s in spacing],
            effective_input_mpp=[ew*spacing[0]/mask.shape[1], eh*spacing[1]/mask.shape[0]],
            effective_input_mpp_source="upstream_pyramid_grid" if "selected_level" in extra else "bilinear_image_grid",
            effective_mask_mpp=[ew*spacing[0]/mask.shape[1], eh*spacing[1]/mask.shape[0]], **extra)
        return MaskPrediction(mask, w, h, spacing, extent_level0=extent)

    def segment(self, path):
        raise ValueError(f'{self.name} requires --format mask.')

    def _segment_path(self, image_path, output_path):
        raise ValueError(f'{self.name} stores a binary raster directly.')


class HSVVirchow(_ScannerDownsampleReference):
    """Published pixel rule, not unpublished Virchow executable source.

    Use level-zero aligned blocks to avoid materializing a gigapixel WSI.
    Integer 16x bilinear sampling is identical to one OpenCV resize on the
    covered rectangle. Incomplete right/bottom 16-pixel cells are excluded;
    store the exact extent rather than stretching the mask across that fringe.
    """
    _DOWNSAMPLE = 16

    def __init__(self, resolution_policy='scanner_relative', downsample=16, device=None,
                 min_area=0, min_area_um2=None, reader=None):
        self._init_reference(resolution_policy, downsample, device, min_area, min_area_um2, reader)

    @property
    def name(self):
        return 'hsv-virchow'

    @property
    def prediction_protocol(self):
        return 'virchow-paper-hsv-level0-bilinear-16x-v1'

    _native_postprocessing_absent = True

    def segment_native(self, path):
        import cv2
        import openslide
        self.validate_reference_params(vars(self))
        with measure_phase('image_loading'):
            slide = openslide.OpenSlide(str(path))
        try:
            w, h = map(int, slide.level_dimensions[0])
            spacing = _calibration(slide, path)
            ow, oh = w//16, h//16
            if not ow or not oh:
                raise ValueError('Virchow reference requires at least one complete 16x16 cell.')
            mask = np.empty((oh, ow), dtype=bool)
            for y in range(0, oh, 128):
                for x in range(0, ow, 128):
                    bw, bh = min(128, ow-x), min(128, oh-y)
                    with measure_phase('image_loading'):
                        rgb = np.asarray(slide.read_region((16*x, 16*y), 0, (16*bw, 16*bh)).convert('RGB'))
                    with measure_phase('image_loading'):
                        rgb = cv2.resize(rgb, (bw, bh), interpolation=cv2.INTER_LINEAR)
                    with measure_phase('algorithm_only'):
                        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
                        mask[y:y+bh, x:x+bw] = cv2.inRange(hsv, (90,8,103), (180,255,255)) != 0
            with measure_phase('output_conversion'):
                return self._prediction(mask, (w,h), spacing, extent=(ow*16, oh*16))
        finally:
            slide.close()
