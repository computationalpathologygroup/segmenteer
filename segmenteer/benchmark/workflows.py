from __future__ import annotations
import json
from collections.abc import Callable
from pathlib import Path
from segmenteer.benchmark.console import BenchmarkReporter
from segmenteer.benchmark.termination import deferred_termination, InferenceInterrupted
from segmenteer.io.hpc_store import stage_databases, checkpoint
from segmenteer.benchmark.locking import claim_method_locks, dataset_metadata_lock
from segmenteer.benchmark.output import PredictionOutputWriter
from segmenteer.benchmark.resume import DatasetResumeStore
from segmenteer.benchmark.runner import BenchmarkRunner, make_run_ids
from segmenteer.benchmark.slide_identity import validate_unique_slide_stems
from segmenteer.io.atomic import write_json_atomic
from segmenteer.io.predictions import normalize_prediction_format
from segmenteer.io.utils import DEFAULT_EXPERIMENT_NAME


def _resolve_dataset_output_dir(
    *, output_root: str | Path, output_dir: str | Path | None
) -> Path:
    selected = (
        Path(output_dir).expanduser()
        if output_dir is not None
        else Path(output_root).expanduser() / DEFAULT_EXPERIMENT_NAME
    )
    if selected.exists() and (not selected.is_dir()):
        raise NotADirectoryError(
            f"Output path exists but is not a directory: {selected}"
        )
    selected.mkdir(parents=True, exist_ok=True)
    return selected


def _persist_dataset_manifest(
    output_dir: Path, images: list[Path], output_format: str = "mask", *, flat_masks: bool = False, benchmark: bool = True
) -> Path:
    output_format = normalize_prediction_format(output_format)
    validate_unique_slide_stems(images, context="requested dataset cohort")
    layout = "flat" if flat_masks and output_format == "mask" else "nested"
    discovered = {Path(image).name for image in images}
    path = output_dir / "dataset_manifest.json"
    with dataset_metadata_lock(output_dir):
        existing_names: set[str] = set()
        if path.exists():
            try:
                existing = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise RuntimeError(
                    f"Existing dataset manifest is unreadable: {path}"
                ) from exc
            if isinstance(existing, dict) and isinstance(existing.get("slides"), list):
                existing_names = {
                    str(name) for name in existing["slides"] if str(name).strip()
                }
            if existing.get('benchmark_protocol_version') != 4:
                raise ValueError('Legacy experiment detected. Use a new --output-dir for benchmark protocol 4; legacy results remain readable.')
            if existing.get("benchmark_enabled", True) != benchmark:
                raise ValueError("Inference and benchmark outputs must use separate --output-dir directories; existing predictions are preserved.")
            saved_format = (
                existing.get("prediction_format", "geojson")
                if isinstance(existing, dict)
                else "geojson"
            )
            if saved_format == "mask" and existing.get("storage_layout", "nested") != layout:
                raise ValueError("Mask storage layout differs; use a new --output-dir or the original workflow.")
            if saved_format != output_format:
                raise ValueError(
                    f"Experiment {output_dir} already uses {saved_format} predictions; select a new --output-dir to use {output_format}."
                )
        names = sorted(existing_names | discovered, key=str.casefold)
        validate_unique_slide_stems(names, context=f"experiment {output_dir}")
        manifest = {
                "n_slides": len(names),
                "slides": names,
                "prediction_format": output_format,
                "benchmark_protocol_version": 4,
                "benchmark_enabled": benchmark,
                **({"storage_layout": layout} if output_format == "mask" else {}),
            }
        if not path.exists() or existing != manifest:
            write_json_atomic(path, manifest)
    return path


def prepare_dataset_output(
    *,
    images: list[Path] | None = None,
    output_root: str | Path = "outputs",
    output_dir: str | Path | None = None,
    output_format: str = "mask",
    flat_masks: bool = False,
    benchmark: bool = True,
) -> Path:
    if images is not None:
        validate_unique_slide_stems(images, context="requested dataset cohort")
    selected = _resolve_dataset_output_dir(
        output_root=output_root, output_dir=output_dir
    )
    if images is not None:
        _persist_dataset_manifest(
            selected, [Path(image) for image in images], output_format=output_format, flat_masks=flat_masks, benchmark=benchmark
        )
    return selected


def run_single_image(
    segmenters: list,
    path: Path,
    output_root: str | Path = "outputs",
    output_format: str = "mask",
    output_dir: str | Path | None = None,
    flat_masks: bool = False,
) -> Path:
    path = Path(path)
    output_dir = _resolve_dataset_output_dir(
        output_root=output_root, output_dir=output_dir
    )
    _persist_dataset_manifest(output_dir, [path], output_format=output_format, flat_masks=flat_masks)
    reporter = BenchmarkReporter()
    writer = PredictionOutputWriter(output_dir, output_format=output_format, flat_masks=flat_masks)
    runner = BenchmarkRunner(reporter=reporter, result_callback=writer, native_masks=output_format == "mask")
    ids = make_run_ids(segmenters)
    with claim_method_locks(output_dir, ids), stage_databases(output_dir, ids, flat=flat_masks and output_format == "mask"):
        results = runner.run_multiple(segmenters, path)
    saved = ["dataset_manifest.json"]
    if output_format == "mask":
        from segmenteer.io.hpc_store import persistent_db_path
        saved.extend(str(persistent_db_path(output_dir / run_id).relative_to(output_dir.resolve()))
                     for run_id in ids if persistent_db_path(output_dir / run_id).is_file())
    else:
        saved.extend(["<method>/config.yaml", "<method>/benchmark.sqlite"])
    if any(path.is_dir() for path in output_dir.glob("*/timings")):
        saved.append("<method>/timings/")
    if reporter is not None:
        reporter.print_saved(output_dir, saved)
    return output_dir


def run_dataset(
    segmenters: list,
    images: list[Path],
    output_root: str | Path = "outputs",
    output_dir: str | Path | None = None,
    output_ready_callback: Callable[[Path], None] | None = None,
    shared_method_workers: bool = False,
    warmup_slides: int = 0,
    output_format: str = "mask",
    flat_masks: bool = False,
    rebuild_reports: bool = False,
    fail_if_all_failed: bool = False,
    benchmark: bool = True,
    reporter: BenchmarkReporter | None = None,
) -> Path:
    if rebuild_reports:
        raise ValueError("Inference does not aggregate timings. Run segmenteer report separately during evaluation.")
    if warmup_slides:
        raise ValueError("Warm-up inference is disabled")
    images = [Path(image) for image in images]
    validate_unique_slide_stems(images, context="requested dataset cohort")
    output_dir = prepare_dataset_output(
        images=images,
        output_root=output_root,
        output_dir=output_dir,
        output_format=output_format,
        flat_masks=flat_masks, benchmark=benchmark,
    )
    if output_ready_callback is not None:
        output_ready_callback(output_dir)
    run_ids = make_run_ids(segmenters)
    reporter = None if shared_method_workers else (reporter or BenchmarkReporter())
    with deferred_termination() as check_stop, claim_method_locks(output_dir, run_ids, shared=shared_method_workers), stage_databases(output_dir, run_ids, shared_workers=shared_method_workers, flat=flat_masks and output_format == "mask"):
        writer = PredictionOutputWriter(output_dir, output_format=output_format, flat_masks=flat_masks)
        resume_store = DatasetResumeStore(output_dir, output_format=output_format)
        runner = BenchmarkRunner(reporter=reporter, result_callback=writer, native_masks=output_format == "mask", benchmark=benchmark)
        from segmenteer.benchmark.provenance import ExecutionSession
        from segmenteer.core.base import segmenter_config_dict
        from types import SimpleNamespace

        sessions = []
        pending_sessions = {}
        status = 'failed'
        try:
            for segmenter, run_id in zip(segmenters, run_ids):
                options = getattr(segmenter, '_inference_provenance', None)
                if not benchmark or options is None:
                    continue
                config = segmenter_config_dict(segmenter)
                # The runner validates saved configurations before any writes.
                method_dir = output_dir / run_id
                session = ExecutionSession(method_dir, segmenter, images, config, options,
                                           output_format=output_format, warmup_slides=warmup_slides)
                session.validate_existing()
                pending_sessions[run_id] = (session, config)
                runner.session_ids.add(run_id)

            def before_inference(run_id):
                check_stop()
                if run_id not in pending_sessions:
                    return
                session, config = pending_sessions.pop(run_id)
                method_dir = output_dir / run_id
                writer._configure(SimpleNamespace(run_id=run_id, segmenter_config=config), method_dir)
                session.begin(validated=True)
                sessions.append(session)
                writer.sessions[run_id] = session

            runner.run_dataset(
                segmenters,
                images,
                resume_store=resume_store,
                run_ids=run_ids,
                retain_geometries=False,
                warmup_slides=0, stop_requested=check_stop, before_inference=before_inference,
            )
            status = 'completed_with_failures' if any(r.failed for r in runner.results) else 'completed'
        except BaseException as exc:
            if isinstance(exc, InferenceInterrupted):
                status = "interrupted"
            for session in sessions:
                session.payload['session_error'] = f'{type(exc).__name__}: {exc}'
            raise
        finally:
            for session in sessions:
                session.reused = sum(r.reused and r.run_id == session.method_dir.name for r in runner.results)
                session.finish(status)
            for run_id in run_ids:
                checkpoint(output_dir / run_id, force=True)
        if fail_if_all_failed and runner.results and all(r.failed for r in runner.results):
            raise RuntimeError("All requested slides failed; attempts were persisted for retry.")
        stats = resume_store.stats
        if not shared_method_workers and (
            stats.reused or stats.invalid_artifacts or stats.invalidated_methods
        ):
            print(
                f"Output reuse: {stats.reused} reused, {stats.invalid_artifacts} rebuilt."
            )
    saved = ["dataset_manifest.json"]
    if output_format == "mask":
        from segmenteer.io.hpc_store import persistent_db_path
        saved.extend(str(persistent_db_path(output_dir / run_id).relative_to(output_dir.resolve()))
                     for run_id in run_ids if persistent_db_path(output_dir / run_id).is_file())
    else:
        saved.extend(["<method>/config.yaml", "<method>/benchmark.sqlite"])
    if any(path.is_dir() for path in output_dir.glob("*/timings")):
        saved.append("<method>/timings/")
    if reporter is not None:
        reporter.print_saved(output_dir, saved)
    return output_dir
