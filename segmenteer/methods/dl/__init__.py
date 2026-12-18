from __future__ import annotations
from importlib import import_module
from typing import Any

_EXPORTS = {
    "BigPictureNative": ("bigpicture_native", "BigPictureNative"),
    "BigPictureSegmenter": ("bigpicture", "BigPictureSegmenter"),
    "FastSAMSegmenter": ("fastsam", "FastSAMSegmenter"),
    "GrandQCSegmenter": ("grandqc", "GrandQCSegmenter"),
    "GrandQCPatchwiseSegmenter": ("grandqc_patchwise", "GrandQCPatchwiseSegmenter"),
    "GrandQCNative": ("grandqc_native", "GrandQCNative"),
    "PathProfilerNative": ("pathprofiler_native", "PathProfilerNative"),
    "NKIAllStainsNative": ("nki_all_stains_native", "NKIAllStainsNative"),
    "NKIAllStainsSegmenter": ("nki_all_stains", "NKIAllStainsSegmenter"),
    "HESTSegmenter": ("hest", "HESTSegmenter"),
    "SlideSegmenterNative": ("rtlucassen_original", "SlideSegmenterNative"),
    "RTLucassenOriginalSegmenter": ("rtlucassen_original", "RTLucassenOriginalSegmenter"),
    "RTLucassenSlideSegmenterV2": ("rtlucassen_v2", "RTLucassenSlideSegmenterV2"),
    "TRIDENTRTLucassenSlideSegmenterV2": ("trident", "TRIDENTRTLucassenSlideSegmenterV2"),
    "RTLucassenSlideSegmenter": ("rtlucassen", "RTLucassenSlideSegmenter"),
    "AtlasPatchSAM2Native": ("atlaspatch_sam2", "AtlasPatchSAM2Native"),
    "AtlasPatchSAM2Segmenter": ("atlaspatch_sam2", "AtlasPatchSAM2Segmenter"),
    "TRIDENTGrandQCSegmenter": ("trident", "TRIDENTGrandQCSegmenter"),
    "TRIDENTHESTSegmenter": ("trident", "TRIDENTHESTSegmenter"),
    "TRIDENTPathProfilerSegmenter": ("trident", "TRIDENTPathProfilerSegmenter"),
    "TRIDENTCPGSegmenter": ("trident", "TRIDENTCPGSegmenter"),
    "TRIDENTRTLucassenSlideSegmenterSegmenter": (
        "trident",
        "TRIDENTRTLucassenSlideSegmenterSegmenter",
    ),
    "ICGINnUNetV2Native": ("icgi_native", "ICGINnUNetV2Native"),
    "ICGIResEncNative": ("icgi_native", "ICGIResEncNative"),
    "ICGINnUNetV2Segmenter": ("icgi", "ICGINnUNetV2Segmenter"),
    "ICGIResEncSegmenter": ("icgi", "ICGIResEncSegmenter"),
    "CxTissueSegNative": ("cx_tissue_seg", "CxTissueSegNative"),
    "CxTissueSegSegmenter": ("cx_tissue_seg", "CxTissueSegSegmenter"),
}


def __getattr__(name: str) -> Any:
    try:
        module, attribute = _EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(name) from exc
    result = getattr(import_module(f"{__name__}.{module}"), attribute)
    globals()[name] = result
    return result


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS))


__all__ = list(_EXPORTS)
