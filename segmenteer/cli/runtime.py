"""Select a prepared isolated interpreter for the public inference CLI."""
from __future__ import annotations

import os
from pathlib import Path
import sys
import json
import subprocess

ROOT = Path(__file__).resolve().parents[2]
CONTAINER_WEIGHTS = Path("/weights")
ISOLATED = {
    'nki-all-stains-native': ('nki', 'NKI_NATIVE_PYTHON'),
    'grandqc-native': ('grandqc', 'GRANDQC_NATIVE_PYTHON'),
    'tissueqc-native': ('tissueqc', 'TISSUEQC_NATIVE_PYTHON'),
    'entropy-masker-native': ('entropy', 'ENTROPYMASKER_NATIVE_PYTHON'),
}


def is_container() -> bool:
    """Identify a container with managed runtime libraries."""
    return (ROOT / '.container-runtime').is_file() or (ROOT / '.container-model-manifest.sha256').is_file()


def select_interpreter(method: str) -> Path | None:
    """Select the prepared or explicitly configured interpreter."""
    if method not in ISOLATED:
        return None
    alias, override = ISOLATED[method]
    configured = os.environ.get(override)
    target = Path(configured).expanduser() if configured else ROOT / f'.venv-{alias}-native/bin/python'
    # Compare virtual-environment paths without dereferencing shared interpreter symlinks.
    target = Path(os.path.abspath(target))
    if target.is_file() and os.access(target, os.X_OK):
        return target
    if not configured and method == 'tissueqc-native' and os.environ.get('TISSUEQC_TRIDENT_ROOT'):
        return None  # Explicitly managed external TRIDENT runtime.
    raise ValueError(f'{method}: missing prepared interpreter {target}. Run uv run --no-sync segmenteer prepare {method} first.')


# Methods requiring explicit runtime or asset preparation.
PREPARE_ON_USE = set(ISOLATED) | {
    'fesi-rakhlin-native', 'pathprofiler-native',
    'slidesegmenter-native', 'icgi-nnunetv2-native', 'icgi-resenc-native', 'trident-pathprofiler', 'trident-hest', 'trident-grandqc',
    'trident-rtlucassen', 'trident-rtlucassen-v2', 'trident-cpg',
}


def prepare_if_needed(method: str, argv: list[str], device: str | None = None) -> None:
    """Prepare only the selected method, outside inference timing."""
    from segmenteer.external_assets import offline
    if offline() or is_container():
        return
    method = {'rtlucassen-original': 'slidesegmenter-native'}.get(method, method)
    if method not in PREPARE_ON_USE:
        return
    if method in ISOLATED and os.environ.get(ISOLATED[method][1]):
        return  # Explicitly managed external interpreter.
    if method == 'tissueqc-native' and os.environ.get('TISSUEQC_TRIDENT_ROOT'):
        return
    # Respect explicit opt-out and user-managed assets. Do not fetch default
    # weights when a custom path or auto_download=false was supplied.
    overrides = [a.split('=', 1)[-1] if a.startswith('--set=') else a
                 for a in argv if '=' in a]
    path_flags = ('--checkpoint', '--checkpoint-path', '--model-dir')
    if (any(a == flag or a.startswith(flag+'=') for a in argv for flag in path_flags)
            or (method == 'trident-cpg' and os.environ.get('CPG_MODEL_PATH'))
            or any(v.lower() == 'auto_download=false' or v.split('=',1)[0].endswith(('_path','_file','_dir','_root')) for v in overrides)):
        return
    models = Path(os.environ.get('SEGMENTEER_MODELS_DIR', ROOT / 'models')).expanduser().resolve()
    report = models / 'installation-report.json'
    status = json.loads(report.read_text()).get('methods', {}).get(method, {}) if report.is_file() else {}
    target = ROOT / f'.venv-{ISOLATED[method][0]}-native/bin/python' if method in ISOLATED else None
    if status.get('status') == 'prepared-not-inference-tested' and (target is None or target.is_file()):
        if not (device and device.startswith('cuda') and method in ISOLATED and status.get('accelerator') == 'cpu'):
            return
    # Always launch preparation with the main interpreter, never an isolated one.
    main_python = ROOT / '.venv/bin/python'
    env = os.environ.copy()
    env.setdefault('SEGMENTEER_MODELS_DIR', str(models))
    env.setdefault('TORCH_HOME', str(models / 'torch'))
    env.setdefault('HF_HOME', str(models / 'huggingface'))
    env.pop('PYTHONSAFEPATH', None)
    env['PYTHONPATH'] = os.pathsep.join(filter(None, (str(ROOT), env.get('PYTHONPATH'))))
    command = [str(main_python) if main_python.is_file() else sys.executable, str(ROOT / 'scripts/prepare_install.py'), method]
    if device and device.startswith('cuda'):
        command += ['--accelerator', 'cuda']
    elif device == 'cpu':
        command += ['--accelerator', 'cpu']
    if subprocess.call(command, env=env) != 0:
        raise ValueError(f'{method}: asset preparation failed; see output above.')


def dispatch_isolated(method: str, argv: list[str]) -> None:
    verify_container_assets()
    selected = select_interpreter(method)
    container = is_container()
    target = selected or Path(os.path.abspath(sys.executable))
    same_python = os.path.abspath(sys.executable) == str(target)
    marker = f'{method}:{target}'
    if same_python and (not container or os.environ.get('SEGMENTEER_RUNTIME_LIBS_READY') == marker):
        return
    env = os.environ.copy()
    paths = [str(ROOT)]
    if method == 'tissueqc-native' and env.get('TISSUEQC_TRIDENT_ROOT'):
        paths.insert(0, env['TISSUEQC_TRIDENT_ROOT'])
    if env.get('PYTHONPATH'):
        paths.append(env['PYTHONPATH'])
    env['PYTHONPATH'] = os.pathsep.join(paths)
    env['PYTHONSAFEPATH'] = '1'
    if container:
        env['SEGMENTEER_RUNTIME_LIBS_READY'] = marker
        script = 'source "$1"; container_runtime_libs "$2" "$3"; shift 2; exec "$@"'
        os.execve('/bin/bash', ['/bin/bash', '-c', script, 'segmenteer',
                  str(ROOT / 'scripts/container_runtime_libs.sh'), method,
                  str(target), '-m', 'segmenteer.cli', 'inference', *argv], env)
    else:
        os.execve(str(target), [str(target), '-m', 'segmenteer.cli', 'inference', *argv], env)


def verify_container_assets() -> None:
    """Check the container asset location and any required cache manifest."""
    import hashlib
    manifest = ROOT / '.container-model-manifest.sha256'
    if not is_container():
        return
    models = Path(os.environ.get('SEGMENTEER_MODELS_DIR', str(CONTAINER_WEIGHTS))).resolve()
    if models != CONTAINER_WEIGHTS.resolve():
        raise ValueError('Container model cache must be mounted at /weights.')
    if not models.is_dir():
        raise ValueError(f'Model cache directory not found: {models}')
    if not manifest.is_file():
        return
    report = models / 'installation-report.json'
    expected = manifest.read_text().split()[0]
    if not report.is_file() or hashlib.sha256(report.read_bytes()).hexdigest() != expected:
        raise ValueError('Model cache is missing or does not match the image.')


from contextlib import contextmanager


@contextmanager
def inference_environment(output_dir: Path):
    """Isolate transient runtime state in a short, process-private temporary directory.

    Unix-domain sockets require short paths on a socket-capable filesystem.
    Predictions remain on the experiment filesystem; resource settings and
    prepared model lookup paths are preserved.
    """
    import tempfile
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    # Do not inherit a potentially long or network-mounted TMPDIR on POSIX.
    root = '/tmp' if os.name == 'posix' else tempfile.gettempdir()
    with tempfile.TemporaryDirectory(prefix='sg-', dir=root) as work:
        work = Path(work)
        locations = {
            'TMPDIR': 'tmp', 'TMP': 'tmp', 'TEMP': 'tmp', 'SQLITE_TMPDIR': 'tmp',
            'SEGMENTEER_TEMP_DIR': 'tmp', 'SEGMENTEER_RUNTIME_DIR': '.',
            'XDG_CACHE_HOME': 'cache', 'XDG_CONFIG_HOME': 'config',
            'XDG_DATA_HOME': 'data', 'XDG_STATE_HOME': 'state', 'XDG_RUNTIME_DIR': 'xdg-runtime',
            'MPLCONFIGDIR': 'cache/matplotlib', 'NUMBA_CACHE_DIR': 'cache/numba',
            'TRITON_CACHE_DIR': 'cache/triton', 'TORCHINDUCTOR_CACHE_DIR': 'cache/torchinductor',
            'TORCH_EXTENSIONS_DIR': 'cache/torch-extensions', 'CUDA_CACHE_PATH': 'cache/cuda',
            'YOLO_CONFIG_DIR': 'config/ultralytics', 'KERAS_HOME': 'cache/keras',
            'HF_ASSETS_CACHE': 'cache/hf-assets', 'HF_XET_CACHE': 'cache/hf-xet',
        }
        # Keep prepared model caches readable while isolating mutable Hugging Face and home directories.
        # Native installations retain their configured lookup paths.
        if is_container():
            locations.update(HOME='home', HF_HOME='cache/huggingface')
        values = {key: str(work / rel) for key, rel in locations.items()}
        for path in set(values.values()):
            Path(path).mkdir(parents=True, exist_ok=True, mode=0o700)
        if 'HF_HOME' in locations:
            hf_read = os.environ.get('HF_HUB_CACHE') or os.environ.get('HUGGINGFACE_HUB_CACHE') or str(Path(os.environ.get('HF_HOME', CONTAINER_WEIGHTS / 'huggingface')) / 'hub')
            values['HF_HUB_CACHE'] = hf_read
            values['HUGGINGFACE_HUB_CACHE'] = hf_read
        values['PYTHONDONTWRITEBYTECODE'] = '1'
        values['JAVA_TOOL_OPTIONS'] = (os.environ.get('JAVA_TOOL_OPTIONS', '') + f' -Djava.io.tmpdir="{work / "tmp"}"').strip()
        keys = set(values) | {'SEGMENTEER_SQLITE_SCRATCH'}
        previous = {key: os.environ.get(key) for key in keys}
        previous_tmp = tempfile.tempdir
        previous_bytecode = sys.dont_write_bytecode
        try:
            os.environ.update(values)
            # Write public inference results directly to the output filesystem.
            os.environ.pop('SEGMENTEER_SQLITE_SCRATCH', None)
            tempfile.tempdir = str(work / 'tmp')
            sys.dont_write_bytecode = True
            yield work
        finally:
            tempfile.tempdir = previous_tmp
            sys.dont_write_bytecode = previous_bytecode
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
