"""Local checkpoint resolution for the pinned TRIDENT adapters."""
import os
from pathlib import Path
from unittest.mock import patch

from segmenteer.external_assets import atomic_https_download, sha256
from segmenteer.model_cache import get_method_model_dir, get_models_root, local_checkpoint

GRANDQC_REPO = 'MahmoodLab/hest-tissue-seg'
GRANDQC_REVISION = '48dbfb9e2cd66da5ad4d3287cf37b9a52cc99dfa'
GRANDQC_FILENAME = 'Tissue_Detection_MPP10.pth'
GRANDQC_SHA256 = '0e3577628a553774419a5b87a2947531988e07175b9e1a8048f53b6188f4d76e'


def prepare_hest_checkpoint(checkpoint_path=None) -> Path:
    from segmenteer.methods.dl.hest_native import MODEL_FILE, MODEL_URL, MODEL_SHA256
    if checkpoint_path is not None:
        return local_checkpoint(checkpoint_path, MODEL_SHA256)
    return atomic_https_download(MODEL_URL, get_method_model_dir('hest-native') / MODEL_FILE,
                                 asset='Official HEST checkpoint', expected_sha256=MODEL_SHA256)


def prepare_grandqc_checkpoint(checkpoint_path=None) -> Path:
    if checkpoint_path is not None:
        return local_checkpoint(checkpoint_path, GRANDQC_SHA256)
    # Only reuse the native Zenodo artifact if it is byte-identical to TRIDENT's release.
    native = get_method_model_dir('grandqc-native') / GRANDQC_FILENAME
    if native.is_file() and sha256(native) == GRANDQC_SHA256:
        return native
    return atomic_https_download(
        f'https://huggingface.co/{GRANDQC_REPO}/resolve/{GRANDQC_REVISION}/{GRANDQC_FILENAME}',
        get_method_model_dir('trident') / GRANDQC_FILENAME,
        asset='Official TRIDENT GrandQC tissue checkpoint', expected_sha256=GRANDQC_SHA256)


def prepare_slidesegmenter_checkpoint(model_dir=None) -> Path:
    from segmenteer.methods.dl._rtlucassen_original_assets import (
        MODEL_FOLDER, cache_root, prepare_assets, verify_assets,
    )
    root = Path(model_dir).expanduser().resolve(strict=True) if model_dir is not None else cache_root()
    if model_dir is not None:
        verify_assets(root)
        return root
    if (root / MODEL_FOLDER).is_dir():
        verify_assets(root)
    else:
        prepare_assets()
    return root


def load_hest_model(checkpoint_path=None):
    # Load the complete HEST checkpoint without redundant backbone downloads.
    from segmenteer.methods.dl.hest_native import _load_upstream_model
    return _load_upstream_model(prepare_hest_checkpoint(checkpoint_path) if checkpoint_path is not None else prepare_hest_checkpoint())


def load_grandqc_model(checkpoint_path=None):
    from trident.segmentation_models import load
    path = prepare_grandqc_checkpoint(checkpoint_path) if checkpoint_path is not None else prepare_grandqc_checkpoint()
    def local_path(model_type, model_name):
        if (model_type, model_name) != ('seg', 'grandqc'):
            raise RuntimeError(f'Unexpected TRIDENT checkpoint request: {model_type}/{model_name}')
        return str(path)
    with patch.object(load, 'get_weights_path', local_path):
        return load.GrandQCSegmenter()


def cpg_checkpoint(checkpoint_path=None) -> Path:
    supplied = checkpoint_path or os.environ.get("CPG_MODEL_PATH")
    if supplied is not None:
        return local_checkpoint(supplied)
    path = get_models_root() / 'cpg' / 'cpg.onnx'
    if not path.is_file() or not path.stat().st_size:
        raise FileNotFoundError(f'CPG requires the original cpg.onnx checkpoint at {path}. No public download is configured.')
    return path
