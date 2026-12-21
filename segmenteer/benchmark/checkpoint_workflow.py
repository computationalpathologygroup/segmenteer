"""Single-configuration inference with independent lossless WSI files."""
from __future__ import annotations

from pathlib import Path
import time
from segmenteer.benchmark.compute_measurements import MeasurementStore, DIRECTORY

from segmenteer.benchmark.console import BenchmarkReporter
from segmenteer.benchmark.locking import claim_method_locks
from segmenteer.benchmark.provenance import ExecutionSession, COMPUTATION_ENV, digest, timing_group, loaded_torch_identity, hardware, source_identity
from segmenteer.benchmark.runner import BenchmarkRunner
from segmenteer.benchmark.slide_identity import validate_unique_slide_stems
from segmenteer.benchmark.termination import deferred_termination, InferenceInterrupted
from segmenteer.core.base import segmenter_config_dict
from segmenteer.io.checkpoints import CheckpointStore, IncompatibleCheckpoint, LAYOUT


from segmenteer.cli.registry import NATIVE_EXPORT_METHODS

class CheckpointSession(ExecutionSession):
    """Collect execution provenance once per measurement session."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        policy = self.payload['policy']
        for name in ('sqlite_journal', 'sqlite_synchronous', 'sqlite_local_staging'):
            policy.pop(name, None)
        policy.update(compression=LAYOUT, attempt_commit='atomic-rename',
                      checkpoint_policy='prediction per WSI; compute archive every 25 attempts or 60 seconds at attempt boundaries', serialization='prediction encoding and file write; commit covers flush, fsync, close and rename')
        policy['compression'] = LAYOUT if self.payload['policy']['output_format'] == 'mask' else None
        self._runtime_observed = False
        info = self.payload['hardware']
        comparable = digest({'source': self.payload['source']['package_source_sha256'],
                             'dependencies': self.payload['dependencies'],
                             'environment': {k: info['environment'][k] for k in COMPUTATION_ENV}})
        self.payload['timing_group'] = timing_group(info, comparable, policy)

    def observe(self, result, *, warmup=False):
        expected = self.inputs_by_name[Path(result.image_path).name]
        current = Path(result.image_path).stat()
        if (current.st_size, current.st_mtime_ns) != (expected['size_bytes'], expected['mtime_ns']):
            raise IncompatibleCheckpoint(f'Input changed during inference: {result.image_path}')
        # GPU initialization is lazy. Record the actual CUDA-visible MIG device
        # and runtime once, after the first attempted inference, outside its timer.
        if not self._runtime_observed:
            info = self.payload['hardware']
            if str(result.device).startswith('cuda'):
                info = hardware(result.device)
                self.payload['hardware'] = info
            comparable = digest({'source': self.payload['source']['package_source_sha256'],
                                 'dependencies': self.payload['dependencies'],
                                 'environment': {k: info['environment'][k] for k in COMPUTATION_ENV}})
            self.payload['timing_group'] = timing_group(info, comparable, self.payload['policy'])
            self._runtime_observed = True
        result.session_id = self.payload['session_id']
        result.timing_group = self.payload['timing_group']
        if self.options.get('require_loaded_model_identity') and not self.observed and not result.failed:
            started = time.perf_counter()
            model = loaded_torch_identity(self.segmenter)
            self.model_identity_wall_time_s += time.perf_counter() - started
            if not model or (self.prior_model_digests and self.prior_model_digests != {model['sha256']}):
                raise IncompatibleCheckpoint('Loaded model identity is unavailable or has changed.')
            self.payload.update(loaded_model_identity=model, model_identity_status='loaded_torch_state_verified')
            self.observed = True

def run_checkpoint_inference(segmenter, images, *, output_dir, output_format='mask',
                             benchmark=False, profiling_mode=None, reader=None, reporter=None):
    """Publish each prediction before the runner advances to the next slide."""
    images = [Path(p) for p in images]
    validate_unique_slide_stems(images, context='inference dataset')
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    config = segmenter_config_dict(segmenter)
    params = config['params']
    mag = params.get('target_magnification')
    resolution = f'__{mag:g}x' if isinstance(mag, (int, float)) else ''
    reporter = reporter or BenchmarkReporter()
    options = getattr(segmenter, '_inference_provenance', None) or {}
    identity = getattr(segmenter, '_prediction_options', None) or options
    method = identity.get('method', segmenter.name)
    run_id = f'{method}{resolution}__cfg={digest(config)[:12]}'
    native = output_format == 'mask' or method in NATIVE_EXPORT_METHODS
    with deferred_termination() as check_stop, claim_method_locks(root, [run_id]):
        session = CheckpointSession(root / 'predictions' / run_id, segmenter, images, config, options,
                                    output_format=output_format, warmup_slides=0) if benchmark else None
        measurements = MeasurementStore(root / DIRECTORY / (run_id + '.npz'), session) if session else None
        source = session.payload['source'] if session else source_identity()
        store = CheckpointStore(root, benchmark=benchmark, profiling_mode=profiling_mode, reader=reader,
                                session=session, method=method, parameters=identity.get('explicit_parameters', params),
                                source_sha256=source['package_source_sha256'], output_format=output_format,
                                measurement_store=measurements)
        runner = BenchmarkRunner(reporter=reporter, result_callback=store, native_masks=native,
                                 benchmark=benchmark, profiling_mode=profiling_mode or 'standard')
        if session is not None:
            runner.session_ids.add(run_id)
        store.prepare({run_id: config})
        status = 'interrupted'
        try:
            runner.run_dataset([segmenter], images, resume_store=store, run_ids=[run_id],
                               retain_geometries=False, stop_requested=check_stop)
            if runner.results and all(r.failed for r in runner.results):
                raise RuntimeError('All requested slides failed; failed slides remain eligible for retry.')
            status = 'completed'
        except InferenceInterrupted:
            raise
        except Exception:
            status = 'failed'
            raise
        finally:
            if measurements is not None:
                session.payload.update(n_requested=len(images), n_reused=store.stats.reused,
                                       n_new_successes=sum(not r.failed and not r.reused for r in runner.results),
                                       n_new_failures=sum(r.failed and not r.reused for r in runner.results))
                measurements.flush(status=status)
        if store.stats.reused or store.stats.invalid_artifacts:
            print(f'Output reuse: {store.stats.reused} reused, {store.stats.invalid_artifacts} rebuilt.', flush=True)
    suffix = 'npz' if output_format == 'mask' else output_format
    saved = [f'predictions/{run_id}/configuration.yaml', f'predictions/{run_id}/*.{suffix}']
    if measurements is not None and measurements.path.exists():
        saved.append(f'{DIRECTORY}/{run_id}.npz')
    reporter.print_saved(root, saved)
    return root
