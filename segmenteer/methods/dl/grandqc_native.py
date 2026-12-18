"""GrandQC's original OpenSlide tissue detection script, without visualization.

The upstream project exposes a command-line script, not a callable WSI API.
Execute its original mask-producing statements from a trusted checkout. Do not
copy or reimplement its preprocessing, tile loop, argmax, or stitching.
"""
from __future__ import annotations

import ast
import hashlib
import os
import runpy
from pathlib import Path

import numpy as np

from segmenteer.benchmark.profiling import measure_phase
from segmenteer.benchmark.provenance import digest, file_digest
from segmenteer.core.base import PathSegmenter
from segmenteer.core.runtime import resolve_torch_device
from segmenteer.io.mask_store import MaskPrediction
from segmenteer.model_cache import get_method_model_dir
from segmenteer.wsi.resolution import positive

UPSTREAM_REPOSITORY = 'https://github.com/cpath-ukk/grandqc'
UPSTREAM_FOLDER = '01_WSI_inference_OPENSLIDE_QC'
SCRIPT = 'wsi_tis_detect.py'
HELPER = 'wsi_tis_detect_helper_fx.py'
MODEL_FILENAME = 'Tissue_Detection_MPP10.pth'
MODEL_URL = 'https://zenodo.org/records/14507273/files/Tissue_Detection_MPP10.pth'
# Published by the authors on Zenodo record 14507273 (v1).
OFFICIAL_MD5 = '25ccb2592f5d44b4f30143501390e078'


class _CalibratedSlide:
    """Expose calibrated TIFF spacing to the upstream OpenSlide script."""

    def __init__(self, slide, spacing):
        self._slide = slide
        self.properties = dict(slide.properties)
        for axis, value in zip(('x', 'y'), spacing):
            if self.properties.get(f'openslide.mpp-{axis}') is None:
                self.properties[f'openslide.mpp-{axis}'] = str(value)

    def __getattr__(self, name):
        return getattr(self._slide, name)


def _source_identity(root):
    folder = Path(root) / UPSTREAM_FOLDER
    files = [folder / name for name in (SCRIPT, HELPER)]
    if not all(p.is_file() for p in files):
        raise FileNotFoundError(f'Expected a trusted GrandQC checkout at {root}; see {UPSTREAM_REPOSITORY}.')
    return digest({p.name: file_digest(p)['sha256'] for p in files})


def _checkpoint_identity(path):
    if not path.is_file():
        raise FileNotFoundError(f'Missing original GrandQC checkpoint: {path}. Download {MODEL_URL}')
    before = path.stat()
    md5 = hashlib.md5(usedforsecurity=False)
    sha = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            md5.update(block)
            sha.update(block)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError('GrandQC checkpoint changed during verification.')
    if md5.hexdigest() != OFFICIAL_MD5:
        raise ValueError('GrandQC checkpoint does not match the official Zenodo MD5.')
    return sha.hexdigest()


def _assigned(node):
    if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
        return node.targets[0].id
    return None


class _WithoutVisualization(ast.NodeTransformer):
    """Remove only the audited parallel color-map / visualization statements."""
    color_names = {'class_mask', 'temp_image_class_map', 'end_image_class_map', 'overlay'}

    def visit_Assign(self, node):
        if _assigned(node) in self.color_names:
            return None
        return self.generic_visit(node)

    def visit_Expr(self, node):
        if isinstance(node.value, ast.Call):
            func = node.value.func
            if isinstance(func, ast.Attribute) and func.attr == 'save':
                return None
            if isinstance(func, ast.Name) and func.id == 'print':
                return None
        return self.generic_visit(node)


def _compile_nodes(nodes, path):
    return compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), str(path), 'exec')


def _load_script(root):
    """Extract the original top-level setup and single-slide mask loop.

    Fail closed if its expected structure changes. No source on disk is edited.
    OpenSlide ownership, CLI arguments and output files belong to Segmenteer.
    The only model setup change is skipping the encoder's redundant ImageNet
    download; the complete original checkpoint is loaded strictly afterwards.
    """
    folder = Path(root) / UPSTREAM_FOLDER
    path = folder / SCRIPT
    tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    assignments = {_assigned(n): n for n in tree.body if _assigned(n) is not None}
    constants = {'MPP_MODEL_TD': 10, 'M_P_S_MODEL_TD': 512,
                 'ENCODER_MODEL_TD': 'timm-efficientnet-b0', 'ENCODER_MODEL_TD_WEIGHTS': 'imagenet',
                 'MODEL_TD_NAME': MODEL_FILENAME, 'colors': [[50, 50, 250], [128, 128, 128]]}
    for key, expected in constants.items():
        if key not in assignments or ast.literal_eval(assignments[key].value) != expected:
            raise ValueError(f'GrandQC upstream constant {key} differs from the audited script.')
    loops = [n for n in tree.body if isinstance(n, ast.For) and isinstance(n.target, ast.Name)
             and n.target.id == 'slide_name' and isinstance(n.iter, ast.Name) and n.iter.id == 'slide_names']
    if len(loops) != 1:
        raise ValueError('Unsupported GrandQC upstream slide-loop structure.')
    blocks = [n for n in loops[0].body if isinstance(n, ast.Try)]
    if len(blocks) != 1:
        raise ValueError('Unsupported GrandQC upstream try-block structure.')
    body = blocks[0].body
    # Execute the upstream body directly to propagate failures, close the slide,
        # and validate the output grid.
    if [_assigned(n) for n in body[:2]] != ['path_slide', 'slide']:
        raise ValueError('Unsupported GrandQC upstream slide-opening structure.')
    body = body[2:]
    names = [_assigned(n) for n in body]
    required = ('mpp', 'reduction_factor', 'image_or', 'wi_n', 'he_n')
    if not all(k in names for k in required):
        raise ValueError('Unsupported GrandQC upstream thumbnail structure.')
    tile_loops = [n for n in body if isinstance(n, ast.For)]
    if len(tile_loops) != 1 or not any(isinstance(n, ast.Name) and n.id == 'end_image' for n in ast.walk(tile_loops[0])):
        raise ValueError('Unsupported GrandQC upstream mask assembly structure.')
    # Split before the patch loop, retaining JPEG and thumbnail/patch-grid calculations.
    split = body.index(tile_loops[0])
    prefix = ast.Module(body=body[:split], type_ignores=[])
    loop = ast.Module(body=[tile_loops[0]], type_ignores=[])
    # Check for mask postprocessing after the patch loop.
    tail = ast.Module(body=body[split + 1:], type_ignores=[])
    strip = _WithoutVisualization()
    if strip.visit(tail).body:
        raise ValueError('Unexpected GrandQC postprocessing; review upstream before running.')
    prefix, loop = strip.visit(prefix), strip.visit(loop)
    for tree_part in (prefix, loop):
        if any(isinstance(n, ast.Name) and n.id in strip.color_names for n in ast.walk(tree_part)):
            raise ValueError('GrandQC visualization unexpectedly participates in mask computation.')
    if 'preprocessing_fn' not in assignments or 'model' not in assignments:
        raise ValueError('Unsupported GrandQC upstream model setup.')
    model = assignments['model']
    if not isinstance(model.value, ast.Call) or ast.unparse(model.value.func) != 'smp.UnetPlusPlus':
        raise ValueError('GrandQC upstream architecture changed.')
    weights = [kw for kw in model.value.keywords if kw.arg == 'encoder_weights']
    model_kwargs = {kw.arg: ast.unparse(kw.value) for kw in model.value.keywords}
    if model_kwargs != {'encoder_name': 'ENCODER_MODEL_TD', 'encoder_weights': 'ENCODER_MODEL_TD_WEIGHTS',
                        'classes': '2', 'activation': 'None'} or len(weights) != 1:
        raise ValueError('GrandQC upstream encoder initialization changed.')
    weights[0].value = ast.Constant(None)
    helper = runpy.run_path(str(folder / HELPER), run_name='_segmenteer_grandqc_helper')
    import cv2
    import torch
    import segmentation_models_pytorch as smp
    from PIL import Image
    from openslide import OpenSlide
    namespace = dict(constants, cv2=cv2, torch=torch, smp=smp, Image=Image,
                     OpenSlide=OpenSlide, np=np, os=os,
                     get_preprocessing=helper['get_preprocessing'])
    setup = _compile_nodes([assignments['preprocessing_fn'], model], path)
    return namespace, setup, _compile_nodes(prefix.body, path), _compile_nodes(loop.body, path)


class GrandQCNative(PathSegmenter):
    """Original GrandQC 10 MPP OpenSlide tissue detector, lossless mask only."""

    @staticmethod
    def validate_reference_params(params):
        if positive(params.get('target_magnification', 1.0)) != 1.0:
            raise ValueError('GrandQC native requires 1x nominal (10 MPP).')
        if any(params.get(k) is not None for k in ('mpp', 'target_mag', 'resolution_policy')):
            raise ValueError('GrandQC native preserves upstream fixed 10 MPP; use target_magnification=1.')
        if params.get('min_area', 0) != 0 or params.get('min_area_um2') not in (0, None):
            raise ValueError('GrandQC native prohibits additional area filtering.')
        if params.get('tile_size', 512) != 512 or params.get('batch_size', 1) != 1 or params.get('jpeg_quality', 80) != 80:
            raise ValueError('GrandQC native retains the original 512-pixel patches, batch size 1 and JPEG quality 80.')

    def __init__(self, upstream_root: str | None = None, checkpoint_path: str | None = None,
                 checkpoint_sha256: str | None = None, runtime_sha256: str | None = None,
                 target_magnification: float = 1.0, device: str | None = None,
                 min_area: int = 0, reader=None):
        self.validate_reference_params(dict(target_magnification=target_magnification, min_area=min_area))
        super().__init__(min_area=0, reader=reader)
        cache = get_method_model_dir('grandqc-native')
        self.upstream_root = str(Path(upstream_root or os.environ.get('GRANDQC_ROOT') or cache / 'upstream').expanduser().resolve())
        self.checkpoint_path = str(Path(checkpoint_path or os.environ.get('GRANDQC_CHECKPOINT') or cache / MODEL_FILENAME).expanduser().resolve())
        self.runtime_sha256 = _source_identity(self.upstream_root)
        if runtime_sha256 is not None and runtime_sha256 != self.runtime_sha256:
            raise ValueError('GrandQC upstream runtime differs from the saved configuration.')
        self.checkpoint_sha256 = _checkpoint_identity(Path(self.checkpoint_path))
        expected = checkpoint_sha256 or os.environ.get('GRANDQC_CHECKPOINT_SHA256')
        if expected is not None and self.checkpoint_sha256 != expected.lower():
            raise ValueError('GrandQC checkpoint SHA-256 mismatch.')
        self.target_magnification = float(target_magnification)
        self.device = resolve_torch_device(device)
        self._runtime = None
        self._model = None

    @property
    def name(self):
        return 'grandqc-native'

    @property
    def prediction_protocol(self):
        return 'grandqc-upstream-openslide-tissue-mask-in-slide-v2'

    @property
    def resolution_policy(self):
        return 'physical'

    def _get_runtime(self):
        if self._runtime is None:
            with measure_phase('model_initialization'):
                if _source_identity(self.upstream_root) != self.runtime_sha256:
                    raise ValueError('GrandQC upstream runtime changed after configuration.')
                if _checkpoint_identity(Path(self.checkpoint_path)) != self.checkpoint_sha256:
                    raise ValueError('GrandQC checkpoint changed after configuration.')
                ns, setup, prefix, loop = _load_script(self.upstream_root)
                torch = ns['torch']
                exec(setup, ns)
                model = ns['model']
                model.load_state_dict(torch.load(self.checkpoint_path, map_location='cpu', weights_only=True), strict=True)
                model.to(self.device)
                model.eval()
                ns['DEVICE'] = self.device
                self._model = model
                self._runtime = (ns, prefix, loop)
        return self._runtime

    def segment_native(self, path):
        self.validate_reference_params(dict(target_magnification=self.target_magnification, min_area=self.min_area))
        shared, prefix, loop = self._get_runtime()
        ns = dict(shared)  # discard slide-local arrays after each prediction
        with measure_phase('image_loading'):
            with ns['OpenSlide'](str(path)) as slide:
                width, height = map(int, slide.level_dimensions[0])
                from segmenteer.wsi.reader import NativeWSIReader
                spacing = NativeWSIReader("openslide").spacing_from_openslide(slide, path)
                ns['slide'] = (_CalibratedSlide(slide, spacing)
                               if any(slide.properties.get(f'openslide.mpp-{a}') is None for a in ('x', 'y'))
                               else slide)
                exec(prefix, ns)
            ns.pop('slide', None)
            expected = (int(ns['height']), int(ns['width']))
        with measure_phase('algorithm'):
            exec(loop, ns)
        with measure_phase('output_conversion'):
            labels = np.asarray(ns['end_image'])
            # The audited upstream loop anchors its final patch at width/height - 512.
            # When an axis is shorter than 512, PIL pads on the left/top, and the
            # first stitched row/column retains the complete patch. Crop only
            # this known out-of-slide extent, never resize or change in-slide labels.
            raw_shape = labels.shape
            padded_shape = tuple(max(512, n) for n in expected)
            if min(expected) <= 0 or raw_shape != padded_shape or labels.dtype != np.int8 or not np.isin(labels, (0, 1)).all():
                raise ValueError(f'Unexpected original GrandQC label grid {raw_shape}; expected {padded_shape} and int8 classes 0/1.')
            padding = tuple(a-b for a,b in zip(raw_shape,expected))
            mask = labels[padding[0]:, padding[1]:] == 0
        self._last_resolution = dict(target_magnification=1.0, resolution_policy='physical',
                                     scanner_mpp=list(spacing), upstream_rounded_mpp=ns['mpp'],
                                     resolved_mpp=[v * ns['reduction_factor'] for v in spacing],
                                     requested_mpp=10.0,
                                     upstream_label_shape=list(raw_shape),
                                     output_crop_top_left=list(padding),
                                     effective_input_mpp=[width * spacing[0] / expected[1], height * spacing[1] / expected[0]],
                                     effective_input_mpp_source="upstream_thumbnail_grid",
                                     effective_mask_mpp=[width * spacing[0] / expected[1], height * spacing[1] / expected[0]])
        return MaskPrediction(mask, width, height, spacing)

    def segment(self, path):
        raise ValueError('grandqc-native requires --format mask.')

    def _segment_path(self, image_path, output_path):
        raise ValueError('grandqc-native stores the upstream binary mask directly.')
