"""Execution provenance for single-configuration inference."""
from __future__ import annotations

import hashlib
import importlib.metadata as metadata
import json
import os
import platform
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

PROTOCOL = 'inference-provenance-v2'
ENV_KEYS = (
    'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
    'CUDA_VISIBLE_DEVICES', 'NVIDIA_VISIBLE_DEVICES', 'CUBLAS_WORKSPACE_CONFIG',
    'PYTORCH_CUDA_ALLOC_CONF', 'PYTORCH_ALLOC_CONF', 'PYTHONHASHSEED',
    'SEGMENTEER_DEVICE', 'SEGMENTEER_TRIDENT_DEVICE', 'WSI_READER', 'WSI_NATIVE_MPP', 'WSI_OBJECTIVE_POWER',
    'SEGMENTEER_MAX_DECODE_PIXELS', 'SEGMENTEER_MODELS_DIR', 'TRIDENT_HOME',
    'SEGMENTEER_SQLITE_SCRATCH', 'SEGMENTEER_SQLITE_SHARED_OK', 'SLURM_TMPDIR',
    'APPTAINER_CONTAINER', 'SINGULARITY_CONTAINER', 'SEGMENTEER_CONTAINER_DIGEST',
    'SLURM_JOB_ID', 'SLURM_ARRAY_JOB_ID', 'SLURM_ARRAY_TASK_ID', 'SLURM_JOB_PARTITION',
    'SLURM_JOB_NODELIST', 'SLURM_CPUS_PER_TASK', 'SLURM_CPUS_ON_NODE',
    'SLURM_MEM_PER_NODE', 'SLURM_MEM_PER_CPU', 'SLURM_JOB_GPUS', 'SLURM_STEP_GPUS',
    'SLURM_GPUS_ON_NODE', 'SLURM_NTASKS', 'SLURM_JOB_NUM_NODES',
)
COMPUTATION_ENV = ('WSI_READER', 'WSI_NATIVE_MPP', 'WSI_OBJECTIVE_POWER', 'SEGMENTEER_MAX_DECODE_PIXELS')


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_digest(path):
    """Hash file contents, rejecting changes observed during hashing."""
    path = Path(path)
    before = path.stat()
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError(f'File changed during hashing: {path}')
    return {'size_bytes': after.st_size, 'mtime_ns': after.st_mtime_ns, 'sha256': h.hexdigest()}


def _command(*args, cwd=None):
    try:
        return subprocess.check_output(args, cwd=cwd, stderr=subprocess.DEVNULL,
                                       text=True, timeout=5).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _read_text(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def source_identity():
    package = Path(__file__).resolve().parents[1]
    root = package.parent
    files = {p.relative_to(package).as_posix(): file_digest(p)['sha256']
             for p in sorted(package.rglob('*.py'))}
    commit = _command('git', 'rev-parse', 'HEAD', cwd=root) if (root / '.git').exists() else None
    dirty = _command('git', 'status', '--porcelain', '--untracked-files=normal', cwd=root) if commit else None
    return {'package_source_sha256': digest(files), 'source_files': len(files),
            'git_commit': commit, 'git_dirty': None if dirty is None else bool(dirty),
            'pyproject_sha256': file_digest(root / 'pyproject.toml')['sha256'] if (root / 'pyproject.toml').is_file() else None,
            'lock_sha256': file_digest(root / 'uv.lock')['sha256'] if (root / 'uv.lock').is_file() else None}


def dependencies():
    """Record installed distribution versions and available VCS revisions."""
    packages = {}
    for dist in metadata.distributions():
        name = dist.metadata.get('Name')
        if not name:
            continue
        key = name.lower().replace('_', '-')
        entry = {'version': dist.version}
        try:
            direct = json.loads(dist.read_text('direct_url.json') or '{}')
            vcs = direct.get('vcs_info', {})
            if vcs.get('commit_id'):
                entry['vcs_commit'] = vcs['commit_id']
            if direct.get('archive_info', {}).get('hash'):
                entry['archive_hash'] = direct['archive_info']['hash']
        except (ValueError, OSError):
            pass
        packages.setdefault(key, []).append(entry)
    return {k: sorted(v, key=canonical) for k, v in sorted(packages.items())}


def hardware(device):
    """Collect host and accelerator details outside measured inference."""
    cpuinfo = _read_text('/proc/cpuinfo') or ''
    cpu = next((line.split(':', 1)[1].strip() for line in cpuinfo.splitlines()
                if line.split(':', 1)[0].strip() == 'model name' and ':' in line), None)
    try:
        ram = os.sysconf('SC_PHYS_PAGES') * os.sysconf('SC_PAGE_SIZE')
        ram = ram if ram > 0 else None
    except (ValueError, OSError, AttributeError):
        ram = None
    affinity = sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None
    env = {k: os.environ.get(k) for k in ENV_KEYS}
    info = {'host': platform.node(), 'cpu': cpu or platform.processor() or None,
            'architecture': platform.machine(), 'os': platform.platform(),
            'python': platform.python_version(), 'logical_cpus': os.cpu_count(),
            'affinity': affinity, 'allocated_logical_cpus': len(affinity) if affinity is not None else None,
            'system_ram_bytes': ram, 'cgroup_memory_limit_raw': None,
            'device': device, 'environment': env, 'threads': env['OMP_NUM_THREADS'],
            'reader': env['WSI_READER'] or 'auto'}
    membership = _read_text('/proc/self/cgroup')
    info['cgroup_membership'] = membership
    if membership:
        for line in membership.splitlines():
            parts = line.split(':', 2)
            if len(parts) != 3:
                continue
            _, controllers, relative = parts
            if controllers == '':
                limit = Path('/sys/fs/cgroup') / relative.lstrip('/') / 'memory.max'
            elif 'memory' in controllers.split(','):
                limit = Path('/sys/fs/cgroup/memory') / relative.lstrip('/') / 'memory.limit_in_bytes'
            else:
                continue
            value = _read_text(limit)
            if value is not None:
                info.update(cgroup_memory_limit_raw=value, cgroup_memory_limit_path=str(limit))
                break
    if 'torch' in sys.modules:
        try:
            import torch
            info.update(torch=str(torch.__version__), cuda=torch.version.cuda,
                        cudnn=torch.backends.cudnn.version(), torch_threads=torch.get_num_threads(),
                        torch_interop_threads=torch.get_num_interop_threads(),
                        torch_initial_seed=torch.initial_seed(),
                        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                        cudnn_benchmark=torch.backends.cudnn.benchmark,
                        cudnn_deterministic=torch.backends.cudnn.deterministic,
                        float32_matmul_precision=torch.get_float32_matmul_precision(),
                        matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                        cudnn_allow_tf32=torch.backends.cudnn.allow_tf32)
            if str(device).startswith('cuda') and torch.cuda.is_initialized():
                props = torch.cuda.get_device_properties(device)
                info.update(gpu=props.name, gpu_total_bytes=props.total_memory,
                            gpu_compute_capability=[props.major, props.minor],
                            gpu_uuid=str(props.uuid) if getattr(props, 'uuid', None) else None,
                            gpu_multiprocessors=props.multi_processor_count,
                            gpu_identity_source='cuda_visible_device')
                try:
                    info['gpu_allocator_backend'] = torch.cuda.get_allocator_backend()
                    info['gpu_free_total_bytes_at_session_observation'] = list(torch.cuda.mem_get_info(device))
                except (RuntimeError, AttributeError):
                    pass
        except Exception as exc:
            info['torch_metadata_error'] = type(exc).__name__
    if str(device).startswith(('cuda', 'auto')) or env['CUDA_VISIBLE_DEVICES']:
        info['nvidia_smi_devices'] = _command('nvidia-smi', '-L')
        info['nvidia_smi_inventory'] = _command('nvidia-smi', '--query-gpu=index,uuid,name,driver_version,memory.total', '--format=csv,noheader,nounits')
        # Collect inventory without initializing CUDA; exclude physical UUIDs from hardware grouping.
        rows = [tuple(part.strip() for part in line.split(','))
                for line in (info['nvidia_smi_inventory'] or '').splitlines()]
        rows = [row for row in rows if len(row) == 5]
        info['nvidia_driver_versions'] = sorted({row[3] for row in rows}) or None
        info['gpu_inventory_models'] = sorted({(row[2], row[4]) for row in rows}) or None
        visible = env['CUDA_VISIBLE_DEVICES']
        # CUDA ordinals may differ from NVML indices. Identify the GPU only by UUID or homogeneous inventory.
        if 'gpu' not in info and str(device).startswith('cuda'):
            index = int(device.split(':', 1)[1]) if ':' in device and device.split(':', 1)[1].isdigit() else 0
            entries = visible.split(',') if visible is not None else []
            selected = entries[index].strip() if index < len(entries) else None
            matches = [row for row in rows if selected and selected.startswith('GPU-') and row[1].startswith(selected)]
            models = {(row[2], row[4]) for row in (matches or rows)}
            if len(models) == 1 and 'MIG' not in (info['nvidia_smi_devices'] or ''):
                info['gpu_identity_source'] = 'physical_inventory_only'
                name, memory = next(iter(models))
                info['gpu'] = name
                try:
                    info['gpu_total_bytes'] = int(memory) * 1024**2
                except ValueError:
                    pass
    return info


def timing_group(info, computation, policy):
    """Group comparable recorded environments without node-specific identifiers."""
    env = info['environment']
    keys = ('cpu', 'architecture', 'os', 'python', 'allocated_logical_cpus', 'system_ram_bytes',
            'cgroup_memory_limit_raw', 'device', 'gpu', 'gpu_total_bytes', 'gpu_compute_capability',
            'torch', 'cuda', 'cudnn', 'gpu_allocator_backend', 'nvidia_driver_versions', 'gpu_inventory_models', 'torch_threads', 'torch_interop_threads',
            'deterministic_algorithms', 'cudnn_benchmark', 'cudnn_deterministic',
            'float32_matmul_precision', 'matmul_allow_tf32', 'cudnn_allow_tf32')
    return digest({'hardware': {k: info.get(k) for k in keys}, 'computation': computation,
                   'thread_environment': {k: env.get(k) for k in ENV_KEYS if 'THREAD' in k or k in ('SLURM_CPUS_PER_TASK', 'SLURM_MEM_PER_NODE', 'SLURM_MEM_PER_CPU')},
                   'policy': policy})


def declared_artifacts(paths):
    return [{'path': str(Path(p).expanduser().resolve()), **file_digest(Path(p).expanduser())}
            for p in paths]


def model_file_identity(path):
    """Record file metadata without reading checkpoint contents."""
    path = Path(path).expanduser().resolve()
    stat = path.stat()
    return {'path': str(path), 'size_bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns}


def input_manifest(images, *, content_hash=False):
    entries = []
    for image in images:
        path = Path(image).resolve()
        stat = path.stat()
        item = {'filename': path.name, 'path': str(path), 'size_bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns}
        if content_hash:
            item.update(file_digest(path))
        entries.append(item)
    return entries


def loaded_torch_identity(segmenter):
    """Hash accessible loaded Torch state without claiming checkpoint-file identity."""
    torch = sys.modules.get('torch')
    if torch is None:
        return None
    seen = set()
    pending = [segmenter]
    while pending:
        obj = pending.pop(0)
        if obj is None or id(obj) in seen:
            continue
        seen.add(id(obj))
        if isinstance(obj, torch.nn.Module):
            try:
                state = obj.state_dict()
                if not state:
                    continue
                h = hashlib.sha256()
                for key, tensor in sorted(state.items()):
                    if not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided or tensor.is_quantized:
                        return None
                    header = canonical([key, str(tensor.dtype), list(tensor.shape)]).encode()
                    h.update(len(header).to_bytes(8, 'little')); h.update(header)
                    raw = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
                    h.update(memoryview(raw))
                return {'kind': 'torch_state_dict_sha256_v1', 'sha256': h.hexdigest(), 'tensors': len(state),
                        'class': f'{type(obj).__module__}.{type(obj).__qualname__}'}
            except Exception:
                return None
        for name in ('model', '_model', 'segmenter', '_segmenter', '_service', 'predictor'):
            # Inspect loaded state without invoking lazy properties or factories.
            value = getattr(obj, '__dict__', {}).get(name)
            if value is not None:
                pending.append(value)
    return None


def create_session(con, payload):
    """Create a session and its ordered input manifest in one transaction."""
    con.execute('INSERT INTO execution_sessions(id,started_at_utc,status,computation_fingerprint,timing_group,payload) VALUES(?,?,?,?,?,?)',
                (payload['session_id'], payload['started_at_utc'], 'running', payload['computation_fingerprint'], payload['timing_group'], canonical(payload)))


def read_sessions(con):
    if not con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='execution_sessions'").fetchone():
        return []
    return [{**json.loads(row['payload']), 'status': row['status'], 'ended_at_utc': row['ended_at_utc']}
            for row in con.execute('SELECT * FROM execution_sessions ORDER BY started_at_utc,id')]


class ExecutionSession:
    """One invocation of the single-method inference workflow."""
    def __init__(self, method_dir, segmenter, images, configuration, options, *, output_format, warmup_slides):
        self.method_dir = method_dir
        self.segmenter = segmenter
        self.started = time.perf_counter()
        self.options = options
        self.checkpoint_time_s = 0.0
        self.observed = False
        self.warmup_successes = 0
        self.warmup_failures = 0
        self.prior_model_digests = set()
        self.model_identity_wall_time_s = 0.0
        self.new_successes = 0
        self.new_failures = 0
        self.database_commit_time_s = 0.0
        self.attempt_commit_times = {}
        self.reused = 0
        source = source_identity()
        deps = dependencies()
        best = getattr(segmenter, "_best_device", None)
        device = best() if callable(best) else getattr(segmenter, "device", "cpu")
        info = hardware(str(device))
        paths = list(options.get('model_artifacts', []))
        discovered = []
        for attr in ('checkpoint_path', 'model_path'):
            value = getattr(segmenter, attr, None)
            if isinstance(value, (str, Path)) and Path(value).is_file() and str(value) not in paths:
                discovered.append(str(value))
        artifacts = declared_artifacts(paths)
        model_files = [model_file_identity(path) for path in sorted(set(discovered))]
        verify_model = bool(options.get('require_loaded_model_identity'))
        cohort = input_manifest(images, content_hash=options.get('hash_inputs', False))
        self.inputs_by_name = {item['filename']: item for item in cohort}
        reader = getattr(segmenter, 'reader', None)
        reader_class = f'{type(reader).__module__}.{type(reader).__qualname__}' if reader is not None else None
        reader_settings = {'class': reader_class, 'backend': getattr(reader, 'backend', None),
                           'fallback_mpp': getattr(reader, 'fallback_mpp', None)}
        from segmenteer.io.hpc_store import CHECKPOINT_ATTEMPTS, CHECKPOINT_SECONDS
        from segmenteer.benchmark.profiling import DECOMPOSITION_PROTOCOL
        policy = {'protocol': PROTOCOL, 'timing_decomposition_protocol': DECOMPOSITION_PROTOCOL, 'output_format': output_format, 'warmup_requested': warmup_slides,
                  'slide_order': options.get('slide_order'), 'input_content_hashing': options.get('hash_inputs', False),
                  'random_seed_policy': 'not_set_by_inference_cli',
                  'profiling_mode': options.get('profiling_mode', 'standard'),
                  'synchronization': ('initialized-torch-device-and-exclusive-phases' if options.get('profiling_mode') == 'detailed' else 'initialized-torch-call-and-model-init-boundaries'),
                  'memory_sampling': 'process-tree-rss-and-nvml-compute-processes-100ms-v1',
                  'compression': 'packbits-zlib3-v1' if output_format == 'mask' else None,
                  'sqlite_journal': 'DELETE', 'sqlite_synchronous': 'FULL',
                  'attempt_commit': 'atomic-v1', 'serialization': 'encoding-or-file-only',
                  'checkpoint_policy': (f'{CHECKPOINT_ATTEMPTS} attempts or {CHECKPOINT_SECONDS} seconds at attempt boundaries' if os.environ.get('SEGMENTEER_SQLITE_SCRATCH') else 'direct transaction commit per attempt'),
                  'loaded_model_hashing': verify_model,
                  'sqlite_local_staging': bool(os.environ.get('SEGMENTEER_SQLITE_SCRATCH'))}
        computation = digest({'source': source['package_source_sha256'], 'dependencies': deps,
                              'configuration': configuration, 'reader': reader_settings,
                              'environment': {k: info['environment'][k] for k in COMPUTATION_ENV},
                              'artifacts': sorted(a['sha256'] for a in artifacts),
                              'discovered_model_files': model_files, 'loaded_model_hashing': verify_model})
        comparable_environment = digest({'source': source['package_source_sha256'], 'dependencies': deps,
                                         'environment': {k: info['environment'][k] for k in COMPUTATION_ENV}})
        self.payload = {'session_id': uuid.uuid4().hex, 'started_at_utc': utc_now(), 'protocol': PROTOCOL,
                        'configuration': configuration, 'options': options, 'source': source, 'dependencies': deps,
                        'hardware': info, 'policy': policy, 'reader': reader_settings,
                        'declared_model_artifacts': artifacts, 'discovered_model_files': model_files,
                        'loaded_model_identity': None,
                        'model_identity_status': 'not_observed' if verify_model else 'not_requested', 'constructor_time_s': getattr(segmenter, '_constructor_time_s', None),
                        'cohort': cohort, 'cohort_fingerprint': digest(cohort),
                        'computation_fingerprint': computation, 'timing_group': timing_group(info, comparable_environment, policy)}

    def validate_existing(self):
        """Validate prior provenance under the configuration lock, read-only."""
        from segmenteer.io.mask_store import database, FINALIZED_SQL
        from segmenteer.io.hpc_store import db_path
        if not db_path(self.method_dir).is_file():
            return
        with database(self.method_dir) as con:
            prior = read_sessions(con)
            if con.execute('SELECT 1 FROM attempts WHERE session_id IS NULL LIMIT 1').fetchone():
                raise ValueError('Existing attempts lack execution provenance; use a new inference output directory.')
            for session in prior:
                if self.options.get('require_loaded_model_identity') and session.get('model_identity_status') != 'loaded_torch_state_verified' and con.execute("SELECT 1 FROM attempts WHERE session_id=? AND status='success' LIMIT 1", (session['session_id'],)).fetchone():
                    raise ValueError('Previous successful attempts lack a verified loaded model identity.')
                if session['computation_fingerprint'] != self.payload['computation_fingerprint']:
                    raise ValueError('Source, dependencies, configuration, reader or declared model artifacts changed; use a new inference output directory.')
                model = session.get('loaded_model_identity')
                if model and session.get('model_identity_status') == 'loaded_torch_state_verified' and con.execute(f"SELECT 1 FROM attempts a WHERE session_id=? AND status='success' AND {FINALIZED_SQL} LIMIT 1", (session['session_id'],)).fetchone():
                    self.prior_model_digests.add(model['sha256'])
                old_inputs = {v['filename']: v for v in session.get('cohort', [])}
                for new in self.payload['cohort']:
                    old = old_inputs.get(new['filename'])
                    if old is None:
                        continue
                    if (old['size_bytes'], old['mtime_ns']) != (new['size_bytes'], new['mtime_ns']) or (old.get('sha256') or new.get('sha256')) and old.get('sha256') != new.get('sha256'):
                        raise ValueError(f'Input identity or hashing policy changed: {new["filename"]}; use a new output directory.')
    def begin(self, *, validated=False):
        from segmenteer.io.mask_store import database
        if not validated:
            self.validate_existing()
        with database(self.method_dir, write=True) as con:
            create_session(con, self.payload)
            con.commit()

    def observe(self, result, *, warmup=False):
        from segmenteer.io.mask_store import database
        expected = self.inputs_by_name[Path(result.image_path).name]
        current = Path(result.image_path).stat()
        if (current.st_size, current.st_mtime_ns) != (expected['size_bytes'], expected['mtime_ns']):
            raise ValueError(f'Input changed during inference: {result.image_path}')
        result.session_id = self.payload['session_id']
        result.timing_group = self.payload['timing_group']
        result.hardware = None  # Stored once in execution_sessions.
        if warmup:
            self.warmup_successes += int(not result.failed)
            self.warmup_failures += int(result.failed)
        if self.options.get('require_loaded_model_identity') and not self.observed and not result.failed:
            started = time.perf_counter()
            model = loaded_torch_identity(self.segmenter)
            self.model_identity_wall_time_s += time.perf_counter() - started
            self.payload['loaded_model_identity'] = model
            self.payload['model_identity_status'] = 'loaded_torch_state_verified' if model else 'not_available'
            if self.options.get('require_loaded_model_identity') and not model:
                raise ValueError('Loaded PyTorch model identity is unavailable for this method.')
            if self.prior_model_digests and (not model or self.prior_model_digests != {model['sha256']}):
                self.payload['model_identity_status'] = 'resume_mismatch'
                raise ValueError('Loaded model identity differs from previous sessions; use a new inference output directory.')
            self.observed = True
            # Persist identity before a prediction can reference this session.
            with database(self.method_dir, write=True) as con:
                con.execute('UPDATE execution_sessions SET payload=? WHERE id=?', (canonical(self.payload), result.session_id))
                con.commit()

    def finish(self, status):
        from segmenteer.io.mask_store import database
        self.payload.update(warmup_successes=self.warmup_successes, warmup_failures=self.warmup_failures,
                            model_identity_wall_time_s=self.model_identity_wall_time_s,
                            n_requested=len(self.payload['cohort']), n_reused=self.reused,
                            n_new_successes=self.new_successes, n_new_failures=self.new_failures,
                            session_wall_time_s=time.perf_counter()-self.started,
                            checkpoint_wall_time_s=self.checkpoint_time_s, database_commit_wall_time_s=self.database_commit_time_s,
                            attempt_commit_times=self.attempt_commit_times)
        with database(self.method_dir, write=True) as con:
            con.execute('UPDATE execution_sessions SET status=?,ended_at_utc=?,payload=? WHERE id=?',
                        (status, utc_now(), canonical(self.payload), self.payload['session_id']))
            con.commit()
