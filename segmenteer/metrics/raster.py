"""Calibrated raster overlap and contour-length-weighted surface Dice."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from affine import Affine
from rasterio.features import rasterize
from scipy.ndimage import distance_transform_edt
from shapely.geometry import box

from segmenteer.io.mask_store import MaskPrediction
from segmenteer.metrics.supervised import _polygonal_only, _positive_spacing, _union


@dataclass(frozen=True)
class EvaluationGrid:
    """Full-slide grid in level-0 pixel coordinates."""

    native_width: int
    native_height: int
    native_mpp: tuple[float, float]
    width: int
    height: int

    @property
    def transform(self):
        return Affine.scale(self.native_width / self.width, self.native_height / self.height)

    @property
    def spacing(self):
        sx, sy = self.native_mpp
        return sx * self.transform.a, sy * self.transform.e

    @property
    def shape(self):
        return self.height, self.width

    @classmethod
    def create(cls, image_size, native_mpp, *, mpp=None, shape=None):
        w, h = image_size
        sx, sy = _positive_spacing(native_mpp)
        if min(w, h) <= 0 or int(w) != w or int(h) != h:
            raise ValueError('Invalid slide dimensions')
        if shape is None:
            if mpp is None or not math.isfinite(mpp) or mpp <= 0:
                raise ValueError('A positive evaluation MPP is required')
            shape = max(1, round(h * sy / mpp)), max(1, round(w * sx / mpp))
        gh, gw = shape
        if min(gh, gw) <= 0:
            raise ValueError('Invalid evaluation grid')
        return cls(int(w), int(h), (sx, sy), int(gw), int(gh))


def rasterize_geometry(geometry, grid):
    """Rasterize using pixel-centre inclusion, preserving holes."""
    if geometry.is_empty:
        return np.zeros(grid.shape, dtype=bool)
    return rasterize([(geometry, 1)], out_shape=grid.shape, transform=grid.transform,
                     all_touched=False, dtype='uint8').view(np.bool_)


def align_mask(prediction, grid):
    """Sample full-slide pixel cells at evaluation-grid centres."""
    if (prediction.native_width, prediction.native_height) != (grid.native_width, grid.native_height):
        raise ValueError('Prediction and evaluation slide dimensions differ')
    mask = prediction.mask
    if not prediction.full_slide:
        # Sample within the native prediction rectangle; treat exterior pixels as background.
        ox, oy = prediction.origin_level0
        ew, eh = prediction.extent
        h, w = mask.shape
        # Integer arithmetic for exact pixel-centre inclusion and nearest cell.
        x = (2 * np.arange(grid.width, dtype=np.int64) + 1) * grid.native_width - 2 * grid.width * ox
        y = (2 * np.arange(grid.height, dtype=np.int64) + 1) * grid.native_height - 2 * grid.height * oy
        dx, dy = 2 * grid.width * ew, 2 * grid.height * eh
        cx, cy = np.flatnonzero((x >= 0) & (x < dx)), np.flatnonzero((y >= 0) & (y < dy))
        cols, rows = (x[cx] * w) // dx, (y[cy] * h) // dy
        result = np.zeros(grid.shape, dtype=bool)
        block = max(1, 1048576 // max(1, len(cx)))
        for start in range(0, len(cy), block):
            stop = min(start + block, len(cy))
            result[cy[start:stop, None], cx] = mask[rows[start:stop, None], cols]
        return result
    if mask.shape == grid.shape:
        return mask
    h, w = mask.shape
    rows = ((2 * np.arange(grid.height, dtype=np.int64) + 1) * h) // (2 * grid.height)
    cols = ((2 * np.arange(grid.width, dtype=np.int64) + 1) * w) // (2 * grid.width)
    result = np.empty(grid.shape, dtype=bool)
    block = max(1, 1048576 // grid.width)
    for start in range(0, grid.height, block):
        stop = min(start + block, grid.height)
        result[start:stop] = mask[rows[start:stop, None], cols]
    return result


def _contour_codes(mask):
    padded = np.pad(mask, 1, constant_values=False)
    codes = padded[:-1, :-1].astype(np.uint8)
    codes |= padded[:-1, 1:].astype(np.uint8) << 1
    codes |= padded[1:, :-1].astype(np.uint8) << 2
    codes |= padded[1:, 1:].astype(np.uint8) << 3
    return codes


def _contour_lengths(spacing):
    sx, sy = spacing
    diagonal = math.hypot(sx, sy) / 2
    return np.array([0, diagonal, diagonal, sx, diagonal, sy, 2 * diagonal,
                     diagonal, diagonal, 2 * diagonal, sy, diagonal, sx,
                     diagonal, diagonal, 0], dtype=np.float64)


def _foreground_bounds(mask):
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    return (rows[0], rows[-1]+1, cols[0], cols[-1]+1) if rows.size else None


def surface_dice(prediction, reference, spacing, tolerance_um, *, memory_bytes):
    """Length-weighted 2x2 contour-cell NSD using physical EDT distances.

    Contour cells are located at lattice vertices; distances approximate
    continuous contour distances. Slide-edge contours include exterior background.
    """
    if not math.isfinite(tolerance_um) or tolerance_um <= 0:
        raise ValueError('NSD tolerance must be positive and finite')
    pb, rb = _foreground_bounds(prediction), _foreground_bounds(reference)
    if pb is None or rb is None:
        return None if pb is None and rb is None else 0.0
    if np.array_equal(prediction, reference):
        return 1.0
    y0, y1 = min(pb[0], rb[0]), max(pb[1], rb[1])
    x0, x1 = min(pb[2], rb[2]), max(pb[3], rb[3])
    # Allow for EDT index buffers and temporary arrays, not only its output.
    if (y1-y0+2)*(x1-x0+2)*96 > memory_bytes:
        raise MemoryError('NSD grid exceeds evaluation memory estimate; use a coarser grid or larger budget')
    p = _contour_codes(prediction[y0:y1, x0:x1])
    r = _contour_codes(reference[y0:y1, x0:x1])
    lengths = _contour_lengths(spacing)
    p_edge = (p != 0) & (p != 15)
    r_edge = (r != 0) & (r != 15)
    total = np.dot(np.bincount(p.ravel(), minlength=16), lengths)
    total += np.dot(np.bincount(r.ravel(), minlength=16), lengths)
    matched = 0.0
    for codes, source, target in ((p, p_edge, r_edge), (r, r_edge, p_edge)):
        distances = distance_transform_edt(~target, sampling=spacing[::-1])
        within = source & (distances <= tolerance_um)
        matched += np.dot(np.bincount(codes[within], minlength=16), lengths)
        del distances, within
    return float(matched / total)


def evaluate_raster(prediction, reference_geometry, grid, *, tolerance_um=None,
                    memory_mb=4096, reference_cache=None):
    """Evaluate a binary mask or vector on a calibrated grid without polygonizing masks."""
    if not math.isfinite(memory_mb) or memory_mb <= 0:
        raise ValueError('Evaluation memory budget must be positive and finite')
    budget = int(memory_mb * 1024**2)
    cells = grid.height * grid.width
    source_bytes = prediction.mask.nbytes if isinstance(prediction, MaskPrediction) else 0
    if cells * 8 + source_bytes > budget:
        raise MemoryError('Raster grid exceeds evaluation memory estimate')
    if reference_cache is not None and grid not in reference_cache:
        reference_cache.clear()
    domain = box(0, 0, grid.native_width, grid.native_height)
    if isinstance(prediction, MaskPrediction):
        pred = align_mask(prediction, grid)
        outside = 0.0
    else:
        geom = _union(prediction)
        clipped = _polygonal_only(geom.intersection(domain))
        outside = max(0., geom.area - clipped.area)
        pred = rasterize_geometry(clipped, grid)
    if reference_cache is not None and grid in reference_cache:
        ref = reference_cache[grid]
    else:
        if reference_cache is not None:
            reference_cache.clear()
        ref = rasterize_geometry(reference_geometry, grid)
        if reference_cache is not None:
            reference_cache[grid] = ref
    pa, ta = int(np.count_nonzero(pred)), int(np.count_nonzero(ref))
    tp = 0
    block = max(1, 1048576 // grid.width)
    for y in range(0, grid.height, block):
        tp += int(np.count_nonzero(pred[y:y+block] & ref[y:y+block]))
    fp, fn = pa-tp, ta-tp
    both_empty = pa == ta == 0
    sx, sy = grid.spacing
    factor = sx * sy / 1e6
    nsd = None if tolerance_um is None else surface_dice(
        pred, ref, grid.spacing, tolerance_um, memory_bytes=budget-cells*8-source_bytes)
    return dict(dice=2*tp/(pa+ta) if pa+ta else 1.,
                iou=tp/(pa+ta-tp) if pa+ta-tp else 1.,
                precision=tp/pa if pa else float(both_empty),
                recall=tp/ta if ta else (1. if both_empty else None),
                over_segmentation_rate=fp/ta if ta else None,
                under_segmentation_rate=fn/ta if ta else None,
                area_bias_pct=100*(pa-ta)/ta if ta else None,
                predicted_area_mm2=pa*factor, ground_truth_area_mm2=ta*factor,
                false_positive_area_mm2=fp*factor, false_negative_area_mm2=fn*factor,
                nsd=nsd, boundary_tolerance_um=tolerance_um, boundary_step_um=None,
                prediction_outside_area_px2=outside, gt_slide_coverage_ratio=ta/cells,
                evaluation_mpp_x=sx, evaluation_mpp_y=sy,
                evaluation_width=grid.width, evaluation_height=grid.height,
                boundary_metric='contour-cell-edt-v1' if tolerance_um is not None else None)
