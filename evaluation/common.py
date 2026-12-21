"""Shared file identity, spatial calibration and raster metric utilities."""
from __future__ import annotations

import math

from segmenteer.metrics.raster import EvaluationGrid
from segmenteer.wsi.reader import NativeWSIReader


def sig(path):
    stat = path.stat()
    return {'size_bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns}


def grid_dict(grid):
    return {
        'native_width': grid.native_width,
        'native_height': grid.native_height,
        'native_mpp': list(grid.native_mpp),
        'width': grid.width,
        'height': grid.height,
    }


def from_grid(data):
    return EvaluationGrid(
        data['native_width'], data['native_height'], tuple(data['native_mpp']),
        data['width'], data['height'],
    )


def slide_grid(image, mpp):
    """Construct the evaluation grid using WSI header metadata only."""
    reader = NativeWSIReader()
    with reader.open(image) as wsi:
        grid = EvaluationGrid.create(reader.get_size(wsi, 0), reader.get_mpp(wsi, 0), mpp=mpp)
        return grid, wsi.backend


def compatible_calibration(prediction, grid):
    return (
        (prediction.native_width, prediction.native_height) == (grid.native_width, grid.native_height)
        and all(math.isclose(x, y, rel_tol=1e-6, abs_tol=0.)
                for x, y in zip(prediction.native_mpp, grid.native_mpp))
    )


def count_metrics(metrics, grid):
    """Recover integer confusion counts and compute derived metrics."""
    factor = math.prod(grid.spacing) / 1e6

    def count(key):
        value = metrics[key] / factor
        integer = round(value)
        if not math.isclose(value, integer, rel_tol=0., abs_tol=1e-5):
            raise ValueError('Non-integer area count')
        return int(integer)

    pa, ta, fp, fn = map(count, (
        'predicted_area_mm2', 'ground_truth_area_mm2',
        'false_positive_area_mm2', 'false_negative_area_mm2',
    ))
    tp = pa - fp
    tn = grid.width * grid.height - tp - fp - fn
    if tp != ta - fn or min(tp, tn, fp, fn) < 0:
        raise ValueError('Inconsistent raster counts')
    metrics['specificity'] = tn / (tn + fp) if tn + fp else None
    metrics['pixel_accuracy'] = (tp + tn) / (grid.width * grid.height)
    metrics['balanced_error_rate'] = ((fn / ta) + (fp / (tn + fp))) / 2 if ta and tn + fp else None
    return tp, tn, fp, fn
