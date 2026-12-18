"""Translate public magnification into a calibrated physical sampling grid.

Physical policies use TRIDENT's nominal 10 µm/px at 1x convention;
scanner-relative policies use the slide's actual objective and pixel spacing.
"""
from __future__ import annotations

import math
from numbers import Real

PHYSICAL = 'physical'
SCANNER_RELATIVE = 'scanner_relative'
POLICIES = (PHYSICAL, SCANNER_RELATIVE)


def positive(value, name='target_magnification') -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value <= 0:
        raise ValueError(f'{name} must be positive and finite.')
    return float(value)


def validate_policy(policy):
    if policy not in POLICIES:
        raise ValueError(f'Unsupported resolution_policy {policy!r}; use {POLICIES}.')
    return policy


def nominal_mpp(magnification):
    return positive(10.0 / positive(magnification), 'resolved MPP')


def nominal_magnification(mpp):
    return positive(10.0 / positive(mpp, 'mpp'))


def resolve_target_mpp(magnification, policy=PHYSICAL, *, scanner_mpp=None, objective=None):
    mag = positive(magnification)
    if validate_policy(policy) == PHYSICAL:
        mpp = nominal_mpp(mag)
        return mpp, mpp
    if scanner_mpp is None or objective is None:
        raise ValueError('Scanner-relative magnification requires calibrated level-0 MPP and objective power.')
    objective = positive(objective, 'scanner objective power')
    return tuple(positive(positive(v, 'scanner MPP') * objective / mag, 'resolved MPP') for v in scanner_mpp)


# Maximum relative difference between the two calibrated axes, relative to their mean.
SCALAR_MPP_RELATIVE_TOLERANCE = 0.001


def scalar_mpp(spacing):
    """Approximate near-isotropic calibration for scalar-only upstream readers.

    This is not a change to the original physical calibration or output extent.
    Material anisotropy remains an error rather than being silently averaged.
    """
    x, y = (positive(v, 'scanner MPP') for v in spacing)
    mean = x / 2 + y / 2
    if abs(x - y) / mean > SCALAR_MPP_RELATIVE_TOLERANCE:
        raise ValueError(f'TRIDENT cannot represent anisotropic spacing {spacing!r} '
                         f'(relative axis difference exceeds {SCALAR_MPP_RELATIVE_TOLERANCE:.1%}).')
    return mean


def scalar_calibration_metadata(spacing, upstream_mpp=None):
    """Record the scalar policy separately from the true two-axis calibration."""
    mean = scalar_mpp(spacing)
    return dict(native_mpp=list(spacing), mean_mpp=mean,
                relative_axis_difference=abs(spacing[0] - spacing[1]) / mean,
                relative_tolerance=SCALAR_MPP_RELATIVE_TOLERANCE,
                approximation_applied=spacing[0] != spacing[1],
                upstream_mpp=upstream_mpp)



# Explicit defaults for the pinned TRIDENT adapters, independent of weight loading.
TRIDENT_DEFAULTS = {
    'hest': (10.0, PHYSICAL),
    'grandqc': (1.0, PHYSICAL),
    'pathprofiler': (2.5, PHYSICAL),  # LazySlide-exported checkpoint: 4 µm/px
    'cpg': (2.5, PHYSICAL),
    'rtlucassen': (1.25, SCANNER_RELATIVE),
    'rtlucassen_v2': (1.25, SCANNER_RELATIVE),
}
