"""Registry of public segmentation methods and deferred TRIDENT adapters."""
from __future__ import annotations

NATIVE_EXPORT_METHODS = frozenset((
    'slidesegmenter-native', 'nki-all-stains-native', 'cx-tissue-seg-native',
    'atlaspatch-sam2-native', 'pathprofiler-native', 'grandqc-native', 'hest-native',
    'bigpicture-native', 'icgi-nnunetv2-native', 'icgi-resenc-native', 'double-pass-native',
    'tissueqc-native', 'fesi-rakhlin-native', 'entropy-masker-native', 'histomicstk-native', 'hsv-virchow',
))


# Map stable CLI names to lazy public exports.
METHODS: dict[str, str] = {
    # Classical methods
    "li": "LiTissueSegmenter",
    "otsu": "OtsuTissueSegmenter",
    "yen": "YenTissueSegmenter",
    "morphological": "MorphologicalSegmenter",
    "watershed": "WatershedTissueSegmenter",
    "hsv-virchow": "HSVVirchow",
    "hsv-threshold": "HSVThresholdSegmenter",
    "hsv-threshold-v2": "HSVThreshold_v2",
    "fesi-rakhlin-native": "FESIRakhlinNative",
    "fesi": "FESISegmenter",
    "fesi-basic": "FESISegmenter",  # Named preset: improved=False
    "entropy-masker-native": "EntropyMaskerNative",
    "entropy-masker": "EntropyMaskerSegmenter",
    "histomicstk-native": "HistomicsTKNative",
    "histomicstk": "HistomicsTKTissueSegmenter",
    "double-pass-native": "DoublePassNative",
    "double-pass": "DoublePassSegmenter",
    "canny-foreground": "CannyForegroundSegmenter",
    "background-subtractor": "BackgroundSubtractorMOG2Segmenter",
    # Standalone models
    "atlaspatch-sam2": "AtlasPatchSAM2Segmenter",
    "atlaspatch-sam2-native": "AtlasPatchSAM2Native",
    "grandqc-native": "GrandQCNative",
    "grandqc": "GrandQCSegmenter",
    "grandqc-patchwise": "GrandQCPatchwiseSegmenter",
    "nki-all-stains": "NKIAllStainsSegmenter",
    "nki-all-stains-native": "NKIAllStainsNative",
    "pathprofiler-native": "PathProfilerNative",
    "fastsam": "FastSAMSegmenter",
    "bigpicture": "BigPictureSegmenter",
    "bigpicture-native": "BigPictureNative",
    "rtlucassen": "RTLucassenSlideSegmenter",
    "rtlucassen-original": "RTLucassenOriginalSegmenter",
    "slidesegmenter-native": "SlideSegmenterNative",
    "rtlucassen-v2": "RTLucassenSlideSegmenterV2",
    "hest": "HESTSegmenter",
    "tissueqc-native": "TissueQCNative",
    "hest-native": "HESTNative",
    "cx-tissue-seg": "CxTissueSegSegmenter",
    "cx-tissue-seg-native": "CxTissueSegNative",
    "icgi-nnunetv2-native": "ICGINnUNetV2Native",
    "icgi-resenc-native": "ICGIResEncNative",
    "icgi-nnunetv2": "ICGINnUNetV2Segmenter",
    "icgi-resenc": "ICGIResEncSegmenter",
    # TRIDENT adapters (not standalone constructors)
    "trident-hest": "TRIDENTHESTSegmenter",
    "trident-grandqc": "TRIDENTGrandQCSegmenter",
    "trident-pathprofiler": "TRIDENTPathProfilerSegmenter",
    "trident-cpg": "TRIDENTCPGSegmenter",
    "trident-rtlucassen": "TRIDENTRTLucassenSlideSegmenterSegmenter",
    "trident-rtlucassen-v2": "TRIDENTRTLucassenSlideSegmenterV2",
}

# TRIDENT model identifiers persisted in config.yaml.
TRIDENT_MODEL_IDS: dict[str, str] = {
    "trident-hest": "HEST",
    "trident-grandqc": "GrandQC",
    "trident-pathprofiler": "PathProfiler",
    "trident-cpg": "CPG",
    "trident-rtlucassen": "rtlucassen",
    "trident-rtlucassen-v2": "rtlucassen_v2",
}

_TRIDENT_CLASS_PATH = "segmenteer.core.base.TRIDENTSegmenter"


def get_class(name: str):
    """Return a native class or deferred TRIDENT instance.

    Method listing does not resolve or initialize this export.
    """
    import segmenteer

    return getattr(segmenteer, METHODS[name])


def name_from_class_path(class_path: str, params: dict | None = None) -> str:
    """Resolve a stored config from an *allowlist*, without importing its path.

    All TRIDENT variants serialize as the same class, so model_id is required
    to select the correct adapter. FESI basic also shares a class with FESI.
    """
    import segmenteer

    params = params or {}
    if class_path == _TRIDENT_CLASS_PATH:
        model_id = params.get("model_id")
        if not isinstance(model_id, str):
            raise ValueError(
                "Saved TRIDENT configuration requires params.model_id to identify the model."
            )
        for name, stored_id in TRIDENT_MODEL_IDS.items():
            if model_id.casefold() == stored_id.casefold():
                return name
        raise ValueError(f"Unsupported saved TRIDENT model_id {model_id!r}.")
    for name, export in METHODS.items():
        if name in TRIDENT_MODEL_IDS:
            continue
        path = ".".join(segmenteer._LAZY_EXPORTS[export])
        if path == class_path:
            if export == "FESISegmenter":
                return "fesi-basic" if params.get("improved") is False else "fesi"
            return name
    raise ValueError(
        f"Unsupported saved method class {class_path!r}; choose a method from 'segmenteer list-methods'."
    )
