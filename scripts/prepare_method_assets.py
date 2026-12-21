"""Run within the selected prepared interpreter. Import/asset checks only."""
from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path
import tempfile
import sys

# Restore the helper import path excluded by PYTHONSAFEPATH.
sys.path.insert(0,str(Path(__file__).resolve().parent))
from prepare_install import atomic_json, PATHPROFILER_HASH, SOURCES, verify_checkout
from segmenteer.external_assets import atomic_https_download, sha256, _file_lock
from segmenteer.model_cache import get_method_model_dir


def imports(*names):
    return [importlib.import_module(n) for n in names]


def save_values(method, values, **provenance):
    atomic_json(get_method_model_dir(method)/'prepared.json', {'values':values, **provenance})


def checked_gdrive(target, file_id, digest):
    target=Path(target)
    target.parent.mkdir(parents=True,exist_ok=True)
    with _file_lock(target.with_name(target.name+'.prepare.lock')):
        if target.exists():
            if sha256(target)!=digest: raise ValueError(f'Checkpoint SHA-256 mismatch: {target}')
            return target
        import gdown
        with tempfile.TemporaryDirectory(prefix='.download-',dir=target.parent) as tmp:
            stage=Path(tmp)/target.name
            result=gdown.download(id=file_id,output=str(stage),quiet=False)
            if not result or not stage.is_file() or sha256(stage)!=digest:
                raise ValueError(f'Official download differs from the supplied checkpoint: {target.name}')
            stage.replace(target)
    return target


def prepare(method, accelerator):
    imports('numpy','scipy','skimage','PIL','geojson','yaml','shapely','rasterio','affine','tifffile','psutil','openslide','matplotlib','requests')
    from segmenteer.cli.registry import get_class
    cls=get_class(method)
    cache=get_method_model_dir(method)
    upstream=cache/'upstream'
    revision=None
    if method in SOURCES:
        revision=verify_checkout(upstream,SOURCES[method])
    if method=='pathprofiler-native':
        imports('torch','torchvision','cv2','tqdm','openslide')
        from segmenteer.methods.dl.pathprofiler_native import _load_upstream
        path=checked_gdrive(cache/'checkpoint_ts.pth','1otWor5WnaJ4W9ynTOF1XS755CsxEa4qj',PATHPROFILER_HASH)
        save_values(method,{'PATHPROFILER_CHECKPOINT_SHA256':PATHPROFILER_HASH},source_revision=revision,checkpoint_hash_origin='user-supplied official download')
        # Load only upstream imports and argument definitions.
        _load_upstream(upstream,path,1.25,'cpu')
        cls(device='cpu')
    elif method=='trident-pathprofiler':
        imports('trident.segmentation_models.load','torch','torchvision')
        from segmenteer.methods.dl.pathprofiler import prepare_pathprofiler_checkpoint, MODEL_REVISION, MODEL_SHA256
        prepare_pathprofiler_checkpoint()
        save_values(method,{},model_revision=MODEL_REVISION,checkpoint_sha256=MODEL_SHA256)
    elif method in ('trident-hest', 'trident-grandqc', 'trident-rtlucassen', 'trident-rtlucassen-v2', 'trident-cpg'):
        imports('trident.segmentation_models.load','torch','torchvision')
        from segmenteer.methods.dl import _trident_assets as assets
        if method=='trident-hest':
            assets.prepare_hest_checkpoint()
        elif method=='trident-grandqc':
            imports('segmentation_models_pytorch')
            assets.prepare_grandqc_checkpoint()
        elif method=='trident-cpg':
            imports('onnxruntime')
            assets.cpg_checkpoint()
        else:
            imports('slidesegmenter')
            assets.prepare_slidesegmenter_checkpoint()
    elif method=='grandqc-native':
        from segmenteer.methods.dl.grandqc_native import _checkpoint_identity,_load_script,MODEL_FILENAME,MODEL_URL,OFFICIAL_MD5
        path=cache/MODEL_FILENAME
        with _file_lock(cache/'.checkpoint.prepare.lock'):
            if not path.exists():
                with tempfile.TemporaryDirectory(prefix='.download-',dir=cache) as tmp:
                    stage=Path(tmp)/MODEL_FILENAME
                    atomic_https_download(MODEL_URL,stage,asset='GrandQC Zenodo release',pinned=True)
                    _checkpoint_identity(stage)
                    stage.replace(path)
            digest=_checkpoint_identity(path)
        save_values(method,{},source_revision=revision,checkpoint_sha256=digest,official_md5=OFFICIAL_MD5)
        _load_script(upstream)  # parse/compile, imports only; do not execute model setup
        cls(device='cpu')
    elif method=='tissueqc-native':
        from segmenteer.methods.dl import tissueqc_native as m
        from trident.segmentation_models.load import TissueQCSegmenter
        if (TissueQCSegmenter.HF_REPO,TissueQCSegmenter.HF_REVISION,TissueQCSegmenter.CKPT_NAME)!=(m.MODEL_REPO,m.MODEL_RELEASE,m.MODEL_FILE):
            raise ValueError('Unexpected TissueQC upstream release.')
        path=cache/m.MODEL_FILE
        manifest=cache/'prepared.json'
        if manifest.is_file():
            old=json.loads(manifest.read_text())['values']
            model_rev,digest=old['TISSUEQC_MODEL_REVISION'],old['TISSUEQC_CHECKPOINT_SHA256']
        else: model_rev,digest=m._official_identity()
        atomic_https_download(f'https://huggingface.co/{m.MODEL_REPO}/resolve/{model_rev}/{m.MODEL_FILE}',path,asset='TissueQC official release',expected_sha256=digest)
        save_values(method,{'TISSUEQC_MODEL_REVISION':model_rev,'TISSUEQC_CHECKPOINT_SHA256':digest},source_revision=revision)
        cls(device='cpu')
    elif method=='nki-all-stains-native':
        from aifocore.model_loader import ModelPackage
        from aifocore.segmentation import ProcessImage
        cls(device='cpu')
    elif method in ('entropy-masker-native','fesi-rakhlin-native'):
        imports('cv2')
        if method=='entropy-masker-native':
            import numpy as np
            if np.__version__.split('.')[0] != '1':
                raise RuntimeError('Original EntropyMasker needs NumPy 1.x for its unchanged integer-promotion behavior.')
            file='EntropyMaster/entropyMasker.py'; key='ENTROPYMASKER_UPSTREAM'
        else: file='segment_foreground.py'; key='FESI_RAKHLIN'
        digest=SOURCES[method]['files'][file]['sha256']
        compile((upstream/file).read_bytes(),str(upstream/file),'exec')
        save_values(method,{key+'_FILE':{'relative_path':'upstream/'+file},key+'_SHA256':digest},source_revision=revision)
        cls()
    elif method=='double-pass-native':
        imports('cv2','sklearn','tqdm')
        cls()  # Original verified Git fetch; no segmentation.
    elif method=='slidesegmenter-native':
        imports('slidesegmenter','torch','torchvision')
        from segmenteer.methods.dl._rtlucassen_original_assets import prepare_assets
        prepare_assets(); cls(device='cpu')
    elif method=='atlaspatch-sam2-native':
        imports('atlas_patch','sam2','torch','torchvision')
        cls(device='cpu')._verified_checkpoint()
    elif method=='cx-tissue-seg-native':
        import onnxruntime as ort
        imports('conflux_segmentation')
        cls(device='cpu')._resolve_model_path()
        if accelerator=='cuda' and 'CUDAExecutionProvider' not in ort.get_available_providers():
            raise RuntimeError('CUDAExecutionProvider is not exposed by installed ONNX Runtime. Driver execution must be checked on the GPU node.')
    elif method=='hest-native':
        imports('trident.segmentation_models.load','torch','torchvision')
        cls(device='cpu')
    elif method=='bigpicture-native':
        imports('tensorflow','tissue_segmentation')
        cls(device='cpu')
    elif method in ('icgi-nnunetv2-native','icgi-resenc-native'):
        from segmenteer.methods.dl.icgi import get_icgi_model_dir,_REQUIRED,_ASSET_MANIFEST,_missing_model_files
        from segmenteer.methods.dl.icgi_native import _load_runtime
        root=get_method_model_dir('icgi')
        manifest=root/_ASSET_MANIFEST
        # The upstream Drive asset has no published checksum.
        # Record the hash on first preparation and verify subsequent uses; scope approval to this asset.
        if not manifest.exists() and any((root/v/n).exists() for v,files in _REQUIRED.items() for n in files):
            raise ValueError('Unverified existing ICGI cache: preserve it separately before provisioning official assets.')
        if not manifest.exists():
            old=os.environ.get('SEGMENTEER_ALLOW_UNPINNED_DOWNLOADS')
            try:
                os.environ['SEGMENTEER_ALLOW_UNPINNED_DOWNLOADS']='1'
                get_icgi_model_dir(next(iter(_REQUIRED)))
            finally:
                if old is None: os.environ.pop('SEGMENTEER_ALLOW_UNPINNED_DOWNLOADS',None)
                else: os.environ['SEGMENTEER_ALLOW_UNPINNED_DOWNLOADS']=old
        if not manifest.is_file() or any(_missing_model_files(root,v) for v in _REQUIRED):
            raise ValueError('ICGI model cache incomplete or changed.')
        _load_runtime(); cls(device='cpu')
        save_values(method,{},checkpoint_hash_origin='First official Drive download; no independently published checksum')
    elif method=='fastsam':
        imports('ultralytics')
        # Official release asset digest, published on GitHub v8.4.0.
        atomic_https_download('https://github.com/ultralytics/assets/releases/download/v8.4.0/FastSAM-x.pt',cache/'FastSAM-x.pt',asset='Official FastSAM-X',expected_sha256='752cadc2828edb1cd4bc4f9eb587100631af06ea2108f4c9ed56df4755701e76')
    elif method=='histomicstk-native':
        from histomicstk.saliency.tissue_detection import get_tissue_mask
        from histomicstk.segmentation import simple_mask
        cls()
    else:
        if method in ('hsv-threshold','hsv-threshold-v2','hsv-virchow','fesi','fesi-basic','background-subtractor','canny-foreground'): imports('cv2')
        if method=='entropy-masker': imports('dask')
        cls()
    print(f'{method}: asset/import preflight passed (no segmentation or model loading).',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('method'); p.add_argument('--accelerator',choices=('cpu','cuda'),required=True)
    args=p.parse_args(); prepare(args.method,args.accelerator)
