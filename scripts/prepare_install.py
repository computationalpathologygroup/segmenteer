"""Prepare dependencies and verified model assets without executing inference.

Match upstream source snapshots to Git commits and retain isolated dependency locks.
Third-party sources and checkpoints are fetched during preparation.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE_MANIFEST = ROOT / 'scripts/upstream-sources.json'
SOURCES = json.loads(SOURCE_MANIFEST.read_text())
PATHPROFILER_HASH = '8b9cc2d68db930fc7766b31beece0b492ca36ac2160ae322075a92f4c73c75a5'
ISOLATED = {'nki-all-stains-native': 'nki', 'grandqc-native': 'grandqc', 'tissueqc-native': 'tissueqc', 'entropy-masker-native': 'entropy'}
MAIN_METHODS = ('otsu', 'li', 'yen', 'morphological', 'watershed', 'hsv-threshold', 'hsv-threshold-v2',
                'hsv-virchow', 'fesi', 'fesi-basic', 'entropy-masker', 'canny-foreground', 'background-subtractor',
                'histomicstk-native', 'fesi-rakhlin-native', 'double-pass-native',
                'slidesegmenter-native', 'cx-tissue-seg-native', 'atlaspatch-sam2-native', 'pathprofiler-native',
                'hest-native', 'bigpicture-native', 'icgi-nnunetv2-native', 'icgi-resenc-native', 'fastsam',
                'trident-pathprofiler', 'trident-hest', 'trident-rtlucassen', 'trident-rtlucassen-v2')


def sha256(path):
    with Path(path).open('rb') as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, stage = tempfile.mkstemp(prefix='.'+path.name+'-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as f:
            json.dump(value, f, indent=2, sort_keys=True)
            f.write('\n'); f.flush(); os.fsync(f.fileno())
        os.replace(stage, path)
    finally:
        Path(stage).unlink(missing_ok=True)


def run(*args, capture=False, env=None, check=True):
    args = [str(x) for x in args]
    if not capture:
        print('+', ' '.join(args), flush=True)
    return subprocess.run(args, cwd=ROOT, check=check, text=True, capture_output=capture, env=env)


def git(root, *args):
    return run('git', '-C', root, *args, capture=True).stdout.strip()


def git_tree(root, revision):
    raw = git(root, 'ls-tree', '-r', '-z', revision)
    result = {}
    for row in raw.split('\0'):
        if row:
            mode_type_id, name = row.split('\t', 1)
            mode, kind, oid = mode_type_id.split(' ')
            if kind == 'blob' and mode in ('100644', '100755'):
                result[name] = oid
    return result


def relevant_source(name):
    p = Path(name)
    if any(x.startswith('.') or x == '__pycache__' for x in p.parts):
        return False
    return p.suffix in ('.py', '.toml', '.cfg', '.yaml', '.yml', '.json') or (p.name.startswith('requirements') and p.suffix == '.txt')


def tree_matches(tree, spec):
    expected = spec['files']
    actual = {k:v for k,v in tree.items() if relevant_source(k)}
    return set(actual) == set(expected) and all(actual[k] == v['git_blob'] for k,v in expected.items())


def verify_checkout(root, spec, revision=None):
    head = git(root, 'rev-parse', 'HEAD')
    if not re.fullmatch(r'[0-9a-f]{40}', head) or (revision and revision != head):
        raise ValueError(f'Unexpected Git revision in {root}: {head}')
    if not tree_matches(git_tree(root, head), spec):
        raise ValueError(f'Committed source differs from the reviewed archive: {root}')
    # Reject unexpected tracked/untracked Python source or changed dependency inputs.
    for name, info in spec['files'].items():
        p = root/name
        if p.is_symlink() or not p.is_file() or sha256(p) != info['sha256']:
            raise ValueError(f'Upstream working tree changed: {p}')
    for p in root.rglob('*'):
        if not p.is_file() or '.git' in p.relative_to(root).parts:
            continue
        name = p.relative_to(root).as_posix()
        if relevant_source(name) and name not in spec['files']:
            raise ValueError(f'Unexpected upstream source: {p}')
    return head


def provision_source(root, spec, revision=None):
    root = Path(root)
    if root.exists():
        return verify_checkout(root, spec, revision)
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.checkout-', dir=root.parent) as tmp:
        stage = Path(tmp)/'repo'
        run('git', '-c', 'core.autocrlf=false', 'clone', '--quiet', '--depth=1', '--filter=blob:none',
            '--no-checkout', '--single-branch', '--branch', spec['branch'], spec['repo'], stage)
        candidates = [revision] if revision else [git(stage,'rev-parse','HEAD')]
        if revision and revision != git(stage,'rev-parse','HEAD'):
            run('git','-C',stage,'fetch','--depth=1','origin',revision)
        match = next((c for c in candidates if tree_matches(git_tree(stage,c),spec)), None)
        if match is None and not revision:
            # Resolve snapshot Git blobs against a bounded commit history.
            run('git','-C',stage,'fetch','--deepen=128','origin',spec['branch'])
            for c in git(stage,'log','-n','129','--format=%H',f'origin/{spec["branch"]}').splitlines():
                if tree_matches(git_tree(stage,c),spec):
                    match = c; break
        if not match:
            raise RuntimeError('No matching upstream revision in recent history; refusing changed source.')
        run('git','-C',stage,'-c','core.autocrlf=false','checkout','--quiet','--detach',match)
        verify_checkout(stage,spec,match)
        stage.rename(root)
        return match


def main_runtime():
    """Use the already synchronized main environment; never resync during inference."""
    from importlib.metadata import distributions, version
    names = {d.metadata.get('Name', '').lower().replace('_', '-') for d in distributions()}
    expected = 'onnxruntime-gpu' if (platform.system(), platform.machine()) == ('Linux', 'x86_64') else 'onnxruntime'
    if names & {'onnxruntime', 'onnxruntime-gpu'} != {expected}:
        raise RuntimeError(f'Expected only {expected}; create a clean environment with uv sync --extra all.')
    if version('tensorflow') != '2.21.0':
        raise RuntimeError('Expected locked TensorFlow 2.21.0; run uv sync --locked --extra all.')
    if expected == 'onnxruntime-gpu' and (version('torch'), version('torchvision')) != ('2.11.0+cu128', '0.26.0+cu128'):
        raise RuntimeError('Expected the locked cu128 PyTorch and TorchVision builds.')
    return Path(sys.executable)


def bridge_requirements():
    # Use shared-lock versions for orchestration dependencies.
    import tomllib
    pkgs = tomllib.loads((ROOT/'uv.lock').read_text())['package']
    versions = {p['name']:p['version'] for p in pkgs}
    names = ('geojson','rasterio','affine','pyyaml','requests','openslide-python','psutil','rich','shapely','matplotlib','tifffile')
    # Upstream numerical and imaging dependency constraints take precedence.
    reqs = [f'{n}=={versions[n]}' for n in names if n not in ('rich','shapely','matplotlib','tifffile','rasterio')]
    reqs += ['rich','shapely','matplotlib','tifffile','rasterio']
    if platform.system() == 'Linux': reqs.append(f'nvidia-ml-py=={versions["nvidia-ml-py"]}')
    return reqs


# PyTorch 2.0.1 may mislabel macOS ARM64 wheels as x86_64.
# Accept this diagnostic only after a successful CPU tensor operation.
_GRANDQC_CHECK = 'The package `torch` was built for a different platform'


def check_isolated_dependencies(alias, python, accelerator, uv_prefix):
    check = run(*uv_prefix, 'pip', 'check', '--python', python, capture=True, check=False)
    output = (check.stdout or '') + (check.stderr or '')
    if output.strip():
        print(output.rstrip(), flush=True)
    result = {'returncode': check.returncode, 'output': output, 'accepted_exception': None}
    if check.returncode == 0:
        return result
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    # Require an exact diagnostic match; reject additional dependency errors.
    remaining = [line for line in lines if not (
        line.startswith('Using Python ') or
        re.fullmatch(r'Checked \d+ packages? in .+', line) or
        line == 'Found 1 incompatibility'
    )]
    if (alias == 'grandqc' and platform.system() == 'Darwin' and
            platform.machine() == 'arm64' and accelerator == 'cpu' and
            check.returncode == 1 and 'Found 1 incompatibility' in lines and
            remaining == [_GRANDQC_CHECK]):
        probe = """import importlib.metadata as md
import platform
import torch
import torchvision
assert platform.system() == 'Darwin' and platform.machine() == 'arm64'
assert md.version('torch') == '2.0.1' and torch.__version__ == '2.0.1'
assert md.version('torchvision') == '0.15.2' and torchvision.__version__ == '0.15.2'
assert 'Tag: cp310-cp310-macosx_11_0_x86_64' in md.distribution('torch').read_text('WHEEL').splitlines()
assert (torch.ones(3, device='cpu') + 1).tolist() == [2.0, 2.0, 2.0]
print('Pinned GrandQC CPU tensor smoke test passed')
"""
        verified = run(python, '-c', probe, capture=True, check=False)
        details = (verified.stdout or '') + (verified.stderr or '')
        if verified.returncode == 0:
            result['accepted_exception'] = 'grandqc-torch-2.0.1-macos-arm64-wheel-tag'
            result['runtime_probe'] = details
            print(details.rstrip(), flush=True)
            print('Accepted known GrandQC wheel metadata defect; no model inference performed.', flush=True)
            return result
        raise RuntimeError(f'GrandQC platform-tag exception rejected: runtime probe failed.\n{output}\n{details}')
    raise RuntimeError(f'Isolated {alias} dependency check failed (exit {check.returncode}):\n{output}')


def isolated_runtime(method, upstream, revision, locks, accelerator, diagnostics=None):
    alias = ISOLATED[method]
    version = '3.10' if alias in ('grandqc','entropy') else '3.12'
    envdir = ROOT/f'.venv-{alias}-native'
    python = envdir/'bin/python'
    if not python.is_file():
        run('uv','python','install',version)
        run('uv','venv','--python',version,envdir)
    reqs = bridge_requirements()
    blackwell = accelerator == 'cuda' and alias in ('grandqc', 'tissueqc')
    # Resolve CUDA wheels and remaining packages from their configured indexes.
    index_args = ['--index', 'https://download.pytorch.org/whl/cu128',
                  '--default-index', 'https://pypi.org/simple',
                  '--index-strategy', 'unsafe-best-match'] if blackwell else []
    if alias == 'grandqc':
        reqs = [x.split('==')[0] for x in reqs]
        # Use the upstream CPU dependencies or the pinned CUDA stack.
        if blackwell:
            original = (upstream/'requirements.txt').read_text().splitlines()
            reqs += [line for line in original if not re.match(r'^\s*(torch|torchvision)\s*[=<>!~]', line, re.I)]
            reqs += ['torch==2.11.0+cu128', 'torchvision==0.26.0+cu128', 'openslide-bin', 'numcodecs<0.16']
        else:
            reqs += [f'-r {upstream}/requirements.txt','torchvision==0.15.2','openslide-bin','numcodecs<0.16']
    elif alias == 'entropy':
        # NumPy 2 rejects the upstream 255 * int8 expression; retain NumPy 1.23.1 and scikit-image 0.19.3.
        # Use the modern OpenSlide binding for the unused import; scikit-image supplies skimage.
        reqs = [x.split('==')[0] for x in reqs if not x.startswith('openslide-python')]
        original = (upstream/'EntropyMaster/requirements.txt').read_text().splitlines()
        reqs += [x.strip() for x in original if x.strip() and not x.lower().startswith(('openslide_python==','skimage=='))]
        reqs += ['openslide-python>=1.4,<2','openslide-bin']
    elif alias == 'nki':
        reqs += [f'-r {upstream}/requirements.txt']
    else:
        reqs += ['trident @ '+upstream.as_uri(), 'pyvips[binary]', 'torch==2.11.0','torchvision==0.26.0', 'opencv-python']
    # TissueQC requires full OpenCV independently of the main headless environment.
    if blackwell and alias == 'tissueqc':
        reqs = [x.replace('torch==2.7.1', 'torch==2.11.0+cu128').replace('torchvision==0.22.1', 'torchvision==0.26.0+cu128') for x in reqs]
    uv_prefix = ('uv', '--no-config') if alias == 'tissueqc' or blackwell else ('uv',)
    resolution_policy = 'independent-opencv-v2' if alias == 'tissueqc' else None
    # Reuse the platform-specific transitive dependency lock.
    locks.mkdir(parents=True,exist_ok=True)
    stem = f'{alias}-{platform.system()}-{platform.machine()}-{accelerator}-py{version}'
    # Include the OpenCV policy in the runtime lock identity.
    if resolution_policy:
        stem += '-opencv-v2'
    if blackwell:
        stem += '-cu128-index-v2'
    lockdir = locks/stem
    lock = lockdir/'requirements.txt'
    identity = lockdir/'identity.json'
    record = {'revision':revision,'requirements':reqs,'python':version,'accelerator':accelerator}
    if resolution_policy:
        record['resolution_policy'] = resolution_policy
    if blackwell:
        record['index_args'] = index_args
    if lockdir.exists() and not (lock.exists() and identity.exists()):
        raise RuntimeError(f'Incomplete runtime lock: {lock}; inspect before retrying.')
    if identity.exists():
        previous=json.loads(identity.read_text())
        if previous.get('inputs') != record or previous.get('sha256') != sha256(lock):
            raise RuntimeError(f'Runtime lock inputs or contents changed: {lock}; use a fresh runtime lock directory if the dependency inputs change.')
    else:
        with tempfile.TemporaryDirectory(prefix='.compile-',dir=locks) as tmp:
            src=Path(tmp)/'requirements.in'; dst=Path(tmp)/'requirements.txt'
            # Embed upstream requirements to avoid relative includes from temporary directories.
            lines=[]
            for item in reqs:
                if item.startswith('-r '): lines.append(Path(item[3:]).read_text())
                else: lines.append(item)
            src.write_text('\n'.join(lines)+'\n')
            args=[*uv_prefix,'pip','compile','--python',python,'--output-file',dst,'--no-header',*index_args,src]
            # Resolve against the selected index policy.
            run(*args)
            publish=Path(tmp)/'published'; publish.mkdir()
            os.replace(dst,publish/'requirements.txt')
            atomic_json(publish/'identity.json',{'inputs':record,'sha256':sha256(publish/'requirements.txt')})
            publish.rename(lockdir)
    run(*uv_prefix,'pip','sync','--python',python,*index_args,lock)
    if blackwell:
        run(python, '-c', 'import torch, torchvision; assert torch.__version__ == "2.11.0+cu128"; assert torchvision.__version__ == "0.26.0+cu128"; assert torch.version.cuda == "12.8"')
    if alias=='nki':
        run('uv','pip','install','--python',python,'--no-deps','-e',upstream)
    dependency_check = check_isolated_dependencies(alias, python, accelerator, uv_prefix)
    if diagnostics is not None:
        diagnostics[method] = dependency_check
    if alias == 'tissueqc':
        # Never allow multiple wheels to overwrite the shared cv2 namespace.
        run(python, '-c', "import importlib.metadata as m; import cv2; names={d.metadata.get('Name','').lower().replace('_','-') for d in m.distributions()}; assert names & {'opencv-python','opencv-python-headless','opencv-contrib-python','opencv-contrib-python-headless'} == {'opencv-python'}, names; print('OpenCV:', cv2.__version__)")
    atomic_json(lockdir/'installed.json',{'freeze':run(*uv_prefix,'pip','freeze','--python',python,capture=True).stdout.splitlines(),'python':run(python,'--version',capture=True).stdout.strip(), 'dependency_check':dependency_check})
    return python


def worker(python, method, model_root, accelerator):
    env=os.environ.copy()
    # Validate only the managed runtime.
    for key in tuple(env):
        if key.startswith(('FESI_RAKHLIN_', 'ENTROPYMASKER_UPSTREAM_', 'PATHPROFILER_', 'GRANDQC_', 'TISSUEQC_', 'HEST_CHECKPOINT', 'SEGMENTEER_ICGI_HOME')):
            env.pop(key, None)
    env.setdefault('TORCH_HOME', str(model_root/'torch'))
    env.setdefault('HF_HOME', str(model_root/'huggingface'))
    env.update(HF_HUB_OFFLINE='0',TRANSFORMERS_OFFLINE='0',SEGMENTEER_ALLOW_UNPINNED_DOWNLOADS='0',PYTHONPATH=str(ROOT),PYTHONSAFEPATH='1',SEGMENTEER_MODELS_DIR=str(model_root),SEGMENTEER_OFFLINE='0',SEGMENTEER_DEVICE='cpu')
    # Verify sources and dependencies before asset preparation and import checks.
    run(python,ROOT/'scripts/prepare_method_assets.py',method,'--accelerator',accelerator,env=env)


def main(argv=None):
    ap=argparse.ArgumentParser(prog='segmenteer prepare', description='Prepare model assets and any required isolated native environments; run uv sync --extra all first.')
    ap.add_argument('method', nargs='?', choices=sorted((*MAIN_METHODS, *ISOLATED, 'trident-grandqc', 'trident-cpg')), help='Prepare only this method (default: all)')
    ap.add_argument('--accelerator',choices=('cpu','cuda'),default=os.environ.get('SEGMENTEER_INSTALL_ACCELERATOR') or ('cuda' if platform.system()=='Linux' else 'cpu'))
    modes = ap.add_mutually_exclusive_group()
    modes.add_argument('--runtimes-only', action='store_true', help=argparse.SUPPRESS)
    modes.add_argument('--assets-only', action='store_true', help='Prepare assets using already installed method environments')
    args=ap.parse_args(argv)
    if args.runtimes_only and args.method and args.method not in ISOLATED:
        ap.error('--runtimes-only applies only to isolated native methods.')
    system,machine=platform.system(),platform.machine()
    if (system,machine) not in (('Linux','x86_64'),('Darwin','arm64')) or (system=='Darwin' and args.accelerator=='cuda'):
        ap.error('Supported targets: Linux x86_64 and macOS ARM64 (CPU/MPS).')
    if os.environ.get('SEGMENTEER_OFFLINE','').strip().lower() in ('1','true','yes','on'):
        ap.error('Preparation requires network access. Disable offline mode before preparing missing assets.')
    models=Path(os.environ.get('SEGMENTEER_MODELS_DIR',ROOT/'models')).expanduser().resolve()
    models.mkdir(parents=True,exist_ok=True)
    requested=[args.method] if args.method else (list(ISOLATED) if args.runtimes_only else [*MAIN_METHODS,*ISOLATED])
    # Prepare GrandQC's TRIDENT adapter after the native release, to reuse identical weights.
    if not args.method and not args.runtimes_only:
        requested.append('trident-grandqc')
        if os.environ.get('CPG_MODEL_PATH') or (models/'cpg'/'cpg.onnx').is_file():
            requested.append('trident-cpg')
    success_status='runtime-prepared' if args.runtimes_only else 'prepared-not-inference-tested'
    main_python=main_runtime()
    with (ROOT/'.install.lock').open('a+b') as handle, (models/'.prepare.lock').open('a+b') as assets_lock:
        fcntl.flock(handle.fileno(),fcntl.LOCK_EX); fcntl.flock(assets_lock.fileno(),fcntl.LOCK_EX)
        report_path=models/'installation-report.json'
        old=json.loads(report_path.read_text()) if report_path.exists() else {}
        report={'platform':system,'architecture':machine,'accelerator':args.accelerator,
                'source_revisions':dict(old.get('source_revisions',{})), 'methods':dict(old.get('methods',{})),
                'isolated_dependency_checks':dict(old.get('isolated_dependency_checks',{})),
                'uv_lock_sha256':sha256(ROOT/'uv.lock'),'upstream_manifest_sha256':sha256(SOURCE_MANIFEST),
                'notes':['Preflight only: no model inference or warm-up.']}
        def save(): atomic_json(report_path,report)
        def attempt(name, fn, status='prepared-not-inference-tested'):
            try:
                result=fn(); report['methods'][name]={'status':status,'accelerator':args.accelerator}; return result
            except Exception as exc:
                report['methods'][name]={'status':'failed','error':str(exc)}; print(f'FAILED {name}: {exc}',file=sys.stderr,flush=True)
            finally: save()
        report['methods']['main-runtime']={'status':'prepared-not-inference-tested'}
        if not args.method and not args.runtimes_only and 'trident-cpg' not in requested:
            (models/'cpg').mkdir(exist_ok=True)
            report['methods']['trident-cpg']={'status':'requires-local-checkpoint', 'error':'Supply the original cpg.onnx in the cpg model directory.'}
            print('trident-cpg: original local cpg.onnx required; no public download configured.', flush=True)
        save()
        for method in requested:
            if method in SOURCES:
                def source():
                    rev=provision_source(models/method/'upstream',SOURCES[method],report['source_revisions'].get(method))
                    report['source_revisions'][method]=rev
                    return rev
                if attempt(method+':source',source) is None:
                    report['methods'][method]={'status':'blocked','error':'Upstream source preparation failed.'}; save(); continue
            def prepare():
                python=main_python
                if method in ISOLATED:
                    if args.assets_only:
                        python=ROOT/f'.venv-{ISOLATED[method]}-native/bin/python'
                        if not python.is_file():
                            raise RuntimeError(f'Missing method environment: {python}. Run preparation without --assets-only first.')
                    else:
                        python=isolated_runtime(method,models/method/'upstream',report['source_revisions'][method],ROOT/'.install/runtime-locks',args.accelerator,report['isolated_dependency_checks'])
                if not args.runtimes_only:
                    worker(python,method,models,args.accelerator)
            attempt(method,prepare,status=success_status)
            if method == 'hest-native' and report['methods'][method]['status'] == 'prepared-not-inference-tested':
                report['methods'][method]['supported_target_magnifications']=[10.0,5.0]; save()
        print(f'Installation report: {report_path}',flush=True)
        for name in requested: print(f'{name}: {report["methods"][name]["status"]}')
        return int(any(report['methods'][name]['status']!=success_status for name in requested))


if __name__=='__main__':
    raise SystemExit(main())
