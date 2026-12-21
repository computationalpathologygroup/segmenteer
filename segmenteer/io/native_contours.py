"""Output representation only: rasterize upstream level-0 contours without repair.

Use pixel-centre GDAL rasterization. Empty geometries have no
spatial support. Topology is diagnostic, not an additional segmentation gate.
Nonempty invalid polygons are passed unchanged to GDAL; their original WKB and
all returned geometries are retained for review if conversion succeeds.
"""
from __future__ import annotations

import hashlib
import numpy as np


def rasterize_native_contours(contours, shape, width, height, *, diagnostics=None):
    from affine import Affine
    from rasterio.features import rasterize

    geometries = list(contours.geometry) if len(contours) else []
    if any(g is None for g in geometries):
        raise ValueError('Native contour output contains a null geometry; representation conversion unavailable.')
    empty = [i for i, g in enumerate(geometries) if g.is_empty]
    nonempty = [g for g in geometries if not g.is_empty]
    invalid = [i for i, g in enumerate(geometries) if not g.is_empty and not g.is_valid]
    if diagnostics is not None:
        diagnostics.update(contour_count=len(geometries), empty_geometry_indices=empty,
                           invalid_geometry_indices=invalid,
                           topology_review_required=bool(invalid),
                           rasterization_policy='gdal-pixel-centre-no-topology-repair')
        if empty or invalid:
            # Keep diagnostic payload below the existing checkpoint metadata limit.
            # The budget affects only diagnostic copies, never the predicted mask.
            hashes, payload, size = [], [], 0
            for geometry in geometries:
                raw = geometry.wkb
                hashes.append(hashlib.sha256(raw).hexdigest())
                size += len(raw) * 2
                if size <= 1024 * 1024:
                    payload.append(raw.hex().upper())
            diagnostics['native_geometry_wkb_sha256'] = hashes
            diagnostics['native_geometry_wkb_hex'] = payload if len(payload) == len(geometries) else None
    if empty or invalid:
        print(f'NATIVE CONTOUR WARNING | empty={len(empty)} | invalid={len(invalid)} | '
              'no topology repair; inspect geometry diagnostics in successful checkpoint metadata', flush=True)
    if not nonempty:
        return np.zeros(shape, dtype=bool)
    # Rasterize contours using the calibrated mask grid.
    # Do not silently skip a nonempty malformed geometry or substitute a mask.
    return rasterize(
        ((g, 1) for g in nonempty), out_shape=shape,
        transform=Affine.scale(width / shape[1], height / shape[0]),
        fill=0, all_touched=False, dtype='uint8', skip_invalid=False,
    ).view(np.bool_)
