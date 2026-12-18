from __future__ import annotations
from segmenteer.io.hpc_store import db_path
import csv
import io
import json
import math
import os
import statistics
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from segmenteer.io.atomic import write_json_atomic, write_text_atomic
from segmenteer.methods.identity import architecture_label

TIMINGS_DIR = "timings"
TIMINGS_CSV = "benchmark_timings.csv"
SUMMARY_CSV = "benchmark_summary.csv"
SCHEMA_VERSION = 4
from segmenteer.io.mask_store import DB_NAME, DURATION_FIELDS, database, records as db_records, latest_record, insert_attempt, method_directories, is_finalized
DURATIONS = DURATION_FIELDS
from segmenteer.benchmark.profiling import DECOMPOSITION_FIELDS, DECOMPOSITION_DURATIONS
# Store supplementary timing metadata in the attempt record.
PROFILE_FIELDS = (
    *DECOMPOSITION_FIELDS,
    "profiling_mode", "segmentation_without_initialization_time_s", "segmentation_seconds_per_native_megapixel",
    "host_memory_baseline_bytes", "host_memory_source", "host_memory_samples",
    "peak_gpu_process_memory_bytes", "gpu_process_memory_baseline_bytes",
    "gpu_process_memory_source", "gpu_process_memory_samples",
    "gpu_allocator_memory_source", "memory_sample_interval_s", "total_with_commit_time_s",
)
PROFILE_DURATION_FIELDS = (*DECOMPOSITION_DURATIONS, "segmentation_without_initialization_time_s", "segmentation_seconds_per_native_megapixel", "total_with_commit_time_s")
COLUMNS = (
    "filename",
    "segmentation_method",
    "run_id",
    *DURATIONS,
    *PROFILE_FIELDS,
    "seconds_per_native_megapixel",
    "native_pixels",
    "native_spacing_um_per_px_x",
    "native_spacing_um_per_px_y",
    "magnification_used",
    "target_magnification", "resolution_policy", "scanner_magnification",
    "resolved_mpp_x", "resolved_mpp_y", "effective_mask_mpp_x", "effective_mask_mpp_y",
    "effective_input_mpp_x", "effective_input_mpp_y", "effective_input_mpp_source", "trident_target_mag",
    "device",
    "measurement_phase",
    "measured_at_utc",
    "worker_pid",
    "timing_provenance",
    "timing_origin_prediction_format",
    "status", "error", "failed_phase", "processed_pixels", "peak_gpu_memory_bytes",
    "peak_gpu_reserved_bytes", "peak_host_memory_bytes", "compressed_size_bytes",
    "hardware", "gpu_model", "cpu_model", "schema_version", "atomic_attempt_version", "warmup_completed", "session_id", "timing_group", "session_status", "model_identity_status",
)
MEASURES = (
    *DECOMPOSITION_DURATIONS,
    "image_loading_time_s", "preprocessing_time_s", "polygon_conversion_time_s",
    "serialization_time_s", "encoding_time_s",
    "initialization_time_s",
    "algorithm_time_s",
    "total_processing_time_s",
    "segmentation_call_time_s",
    "segmentation_without_initialization_time_s",
    "segmentation_seconds_per_native_megapixel",
    "commit_time_s",
    "total_with_commit_time_s",
    "seconds_per_native_megapixel",
)
SUMMARY_COLUMNS = (
    "segmentation_method",
    "run_id",
    "n_slides",
    "n_initializations",
    "n_attempted", "n_failed", "completion_rate", "n_expected", "n_pending", "completion_rate_cohort", "n_timing_groups", "mixed_timing_groups",
    *[f"{name}_{suffix}" for name in MEASURES for suffix in ("mean", "std", "n", "median", "q1", "q3", "p95")],
)


def timing_path(output_dir: Path | str, run_id: str, stem: str) -> Path:
    return Path(output_dir) / run_id / TIMINGS_DIR / f"{stem}.json"


def _nonnegative(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _read_record(path: Path) -> dict | None:
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeDecodeError):
        return None
    if not isinstance(record, dict) or record.get("schema_version") not in (3, SCHEMA_VERSION):
        return None
    if any(
        record.get(name) is not None and not _nonnegative(record[name])
        for name in (*DURATIONS, *PROFILE_DURATION_FIELDS, "seconds_per_native_megapixel")
    ):
        return None
    if not _nonnegative(record.get("total_processing_time_s")) or not _nonnegative(
        record.get("segmentation_call_time_s")
    ):
        return None
    if not isinstance(record.get("run_id"), str) or not isinstance(
        record.get("filename"), str
    ):
        return None
    return record


def timing_payload(result: Any, *, prediction_file: Path | None = None, image_signature=None) -> dict:
    """Build an attempt record with configuration and slide provenance.

    Resolution metadata distinguishes the requested/resolved sampling, the
    effective slide-image grid used for inference (X/Y, before internal model
    tensor transforms), and the stored mask grid. The input-MPP source records
    whether the grid was observed directly or derived from upstream geometry.
    Historical records without input geometry are not backfilled from masks.
    """
    from segmenteer.benchmark.resume import fingerprint, image_fingerprint

    path = Path(result.image_path)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "run_id": result.run_id,
        "prediction_protocol": result.prediction_protocol,
        "method_name": result.method_name,
        "filename": path.name,
        "config_fingerprint": fingerprint(result.segmenter_config),
        "image_fingerprint": image_signature if image_signature is not None else image_fingerprint(path),
        **{name: getattr(result, name, None) for name in (*DURATIONS, *PROFILE_FIELDS)},
        "seconds_per_native_megapixel": result.seconds_per_pixel * 1000000
        if result.seconds_per_pixel is not None
        else None,
        "native_pixels": result.native_pixels,
        "native_spacing_um_per_px": result.native_spacing,
        "magnification_used": result.magnification_used,
        "resolution": getattr(result, "resolution", None),
        "device": result.device,
        "raw_phase_times_s": getattr(result, "raw_phase_times_s", None),
        "cpu_process_time_s": getattr(result, "cpu_process_time_s", None),
        "prediction_file_size_bytes": getattr(result, "prediction_file_size_bytes", None),
        "slide_dimensions": getattr(result, "slide_dimensions", None),
        "slide_read_geometry": getattr(result, "slide_read_geometry", None),
        "prediction_shape": getattr(result, "prediction_shape", None),
        "measurement_phase": result.measurement_phase,
        "measured_at_utc": datetime.now(timezone.utc).isoformat(),
        "worker_pid": os.getpid(),
        "status": "failed" if result.failed else "success",
        "error": result.error,
        **{name: getattr(result, name, None) for name in ("failed_phase", "hardware", "warmup_completed", "session_id", "timing_group", "processed_pixels", "peak_gpu_memory_bytes", "peak_gpu_reserved_bytes", "peak_host_memory_bytes", "compressed_size_bytes")},
    }
    payload["benchmark_enabled"] = getattr(result, "benchmark_enabled", True)
    if not payload["benchmark_enabled"]:
        # Only prediction identity, geometry and retry status; no benchmark metadata.
        keep = {"schema_version", "run_id", "prediction_protocol", "method_name", "filename",
                "config_fingerprint", "image_fingerprint", "native_pixels", "native_spacing_um_per_px",
                "magnification_used", "resolution", "status", "error", "benchmark_enabled"}
        payload = {key: value for key, value in payload.items() if key in keep}
    if prediction_file is not None:
        prediction_stat = Path(prediction_file).stat()
        payload["prediction_signature"] = {
            "size_bytes": prediction_stat.st_size,
            "mtime_ns": prediction_stat.st_mtime_ns,
            "suffix": Path(prediction_file).suffix.casefold(),
        }
    return payload


def persist_timing(output_dir, result, *, prediction_file=None):
    """Commit an attempt record without a prediction BLOB."""
    payload = timing_payload(result, prediction_file=prediction_file)
    with database(Path(output_dir)/result.run_id, write=True) as con:
        insert_attempt(con, Path(result.image_path).stem, payload)
        con.commit()


def read_record_for_slide(output_dir, run_id, stem):
    """Read SQLite timing data, falling back to legacy JSON."""
    return latest_record(Path(output_dir)/run_id, stem) or _read_record(timing_path(output_dir,run_id,stem))


def load_timing(
    output_dir: Path | str, *, run_id: str, image_path: Path, config: dict
) -> dict | None:
    """Validate a finalized timing record against the current slide and configuration."""
    record = read_record_for_slide(output_dir, run_id, image_path.stem)
    return validate_timing(record, run_id=run_id, image_path=image_path, config=config)


def validate_timing(record, *, run_id, image_path, config):
    from segmenteer.benchmark.resume import fingerprint, image_fingerprint
    if (
        not isinstance(record, dict)
        or record.get("status", "success") != "success"
        or record.get("schema_version") != SCHEMA_VERSION
        or not is_finalized(record)
        or record.get("run_id") != run_id
        or record.get("filename") != image_path.name
    ):
        return None
    if any(record.get(name) is not None and not _nonnegative(record[name]) for name in (*DURATIONS, *PROFILE_DURATION_FIELDS, 'seconds_per_native_megapixel')):
        return None
    if record.get('benchmark_enabled', True):
        if not _nonnegative(record.get('segmentation_call_time_s')) or not _nonnegative(record.get('total_processing_time_s')):
            return None
    spacing = record.get('native_spacing_um_per_px')
    if spacing is not None and (not isinstance(spacing, (list, tuple)) or len(spacing) != 2 or any(not _nonnegative(v) or v == 0 for v in spacing)):
        return None
    if record.get("config_fingerprint") != fingerprint(config):
        return None
    try:
        if record.get("image_fingerprint") != image_fingerprint(image_path):
            return None
    except OSError:
        return None
    return record


def collect_timings(output_dir: Path | str) -> list[dict]:
    """Collect latest measured attempts, with legacy JSON fallback."""
    root = Path(output_dir)
    records = []
    if not root.is_dir():
        raise NotADirectoryError(root)
    from segmenteer.benchmark.compute_measurements import archives, latest_records
    if archives(root):
        return sorted(latest_records(root), key=lambda r: (r['run_id'], r['filename']))
    for method_dir in method_directories(root):
        if db_path(method_dir).is_file():
            for record in db_records(method_dir):
                if not record.get("benchmark_enabled", True):
                    continue
                if record.get('status') == 'success' and not is_finalized(record):
                    record['status'] = 'incomplete'
                    record['total_processing_time_s'] = None
                records.append(record)
            continue
        prediction_dir = method_dir / "predictions"
        if not method_dir.is_dir() or not prediction_dir.is_dir():
            continue
        for prediction in prediction_dir.iterdir():
            if not prediction.is_file() or prediction.suffix.casefold() not in (
                ".geojson",
                ".xml",
            ):
                continue
            record = _read_record(timing_path(root, method_dir.name, prediction.stem))
            if record is not None and record["run_id"] == method_dir.name:
                records.append(record)
    records.sort(key=lambda record: (record["run_id"], record["filename"]))
    return records


def summary_rows(records: list[dict]) -> list[dict]:
    """Summarize successful timings and completion among recorded slides."""
    grouped = defaultdict(list)
    for record in records:
        if record.get("benchmark_enabled", True):
            grouped[record["run_id"]].append(record)
    output = []
    for run_id, entries in sorted(grouped.items()):
        successes = [e for e in entries if e.get("status", "success") == "success"]
        result = {
            "segmentation_method": architecture_label(
                run_id=run_id, formal_name=entries[0]["method_name"]
            ),
            "run_id": run_id,
            "n_slides": len(successes),
            "n_attempted": len(entries),
            "n_failed": len(entries)-len(successes),
            "completion_rate": len(successes)/len(entries),
            "n_timing_groups": len({e.get("timing_group") or "untracked" for e in successes}),
            "mixed_timing_groups": len({e.get("timing_group") or "untracked" for e in successes}) > 1,
            "n_initializations": sum(
                item.get("initialization_time_s") is not None for item in entries
            ),
        }
        for name in MEASURES:
            values = [
                float(entry[name]) for entry in successes if _nonnegative(entry.get(name))
            ]
            result[f"{name}_n"] = len(values)
            result[f"{name}_median"] = statistics.median(values) if values else None
            quartiles = statistics.quantiles(values, n=4, method="inclusive") if len(values) > 1 else None
            result[f"{name}_q1"] = quartiles[0] if quartiles else (values[0] if values else None)
            result[f"{name}_q3"] = quartiles[2] if quartiles else (values[0] if values else None)
            result[f"{name}_p95"] = sorted(values)[math.ceil(.95*len(values))-1] if values else None
            result[f"{name}_mean"] = statistics.mean(values) if values else None
            result[f"{name}_std"] = (
                statistics.stdev(values) if len(values) > 1 else None
            )
        output.append(result)
    return output


def _export_record(record):
    """Keep session metadata out of per-attempt CSV rows."""
    hardware = record.get('hardware') or {}
    return {**record, 'gpu_model': hardware.get('gpu'), 'cpu_model': hardware.get('cpu'),
            'hardware': None if record.get('session_id') else record.get('hardware')}


def _write_csv(path: Path, columns: tuple, rows: list[dict]) -> None:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns)
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {key: "" if row.get(key) is None else row[key] for key in columns}
        )
    write_text_atomic(path, stream.getvalue())


def rebuild_timing_csv(output_dir: Path | str) -> list[dict]:
    """Export consolidated timing and summary CSVs under the output index lock."""
    from segmenteer.benchmark.locking import output_index_lock
    with output_index_lock(output_dir):
        return _rebuild_timing_csv(output_dir)


def _rebuild_timing_csv(output_dir: Path | str) -> list[dict]:
    root = Path(output_dir)
    records = collect_timings(root)
    detailed = []
    for record in records:
        spacing = record.get("native_spacing_um_per_px")
        resolution = record.get('resolution') or {}
        axes = {f'{key}_{axis}': values[i] for key in ('resolved_mpp', 'effective_mask_mpp', 'effective_input_mpp')
                if isinstance(values := resolution.get(key), (tuple, list)) and len(values) == 2
                for i, axis in enumerate(('x', 'y'))}
        detailed.append(
            {
                **{key: record.get(key) for key in COLUMNS},
                "filename": record["filename"],
                "segmentation_method": architecture_label(
                    run_id=record["run_id"], formal_name=record["method_name"]
                ),
                "run_id": record["run_id"],
                **{name: record.get(name) for name in DURATIONS},
                "seconds_per_native_megapixel": record.get(
                    "seconds_per_native_megapixel"
                ),
                "native_pixels": record.get("native_pixels"),
                "native_spacing_um_per_px_x": spacing[0]
                if isinstance(spacing, (list, tuple)) and len(spacing) == 2
                else None,
                "native_spacing_um_per_px_y": spacing[1]
                if isinstance(spacing, (list, tuple)) and len(spacing) == 2
                else None,
                "magnification_used": record.get("magnification_used"),
                **{k: resolution.get(k) for k in ("target_magnification", "resolution_policy", "scanner_magnification", "effective_input_mpp_source", "trident_target_mag")},
                **axes,
                "device": record.get("device"),
                "measurement_phase": record.get("measurement_phase"),
                "measured_at_utc": record.get("measured_at_utc"),
                "worker_pid": record.get("worker_pid"),
                "timing_provenance": record.get(
                    "timing_provenance", "direct_measurement"
                ),
                "timing_origin_prediction_format": record.get(
                    "timing_origin_prediction_format"
                ),
            }
        )
    summary = summary_rows(records)
    from segmenteer.io.mask_store import records as all_records
    attempts = []
    for method_dir in method_directories(root):
        if db_path(method_dir).is_file():
            attempts.extend(r for r in all_records(method_dir, all_attempts=True) if r.get("benchmark_enabled", True))
    if attempts:
        _write_csv(root/'benchmark_attempts.csv', COLUMNS, [_export_record({**r, 'segmentation_method': r.get('method_name')}) for r in attempts])
    _write_csv(root / TIMINGS_CSV, COLUMNS, [_export_record(r) for r in detailed])
    session_rows = []
    from segmenteer.benchmark.provenance import read_sessions
    for method_dir in method_directories(root):
        if db_path(method_dir).is_file():
            with database(method_dir) as con:
                for session in read_sessions(con):
                    session_rows.append({'run_id': method_dir.name, **session})
    if session_rows:
        session_columns = ('run_id', 'session_id', 'started_at_utc', 'ended_at_utc', 'status',
                           'timing_group', 'computation_fingerprint', 'model_identity_status',
                           'warmup_successes', 'warmup_failures', 'n_requested', 'n_reused', 'n_new_successes', 'n_new_failures',
                           'constructor_time_s', 'session_wall_time_s', 'checkpoint_wall_time_s', 'model_identity_wall_time_s', 'database_commit_wall_time_s',
                           'hardware', 'source', 'policy', 'cohort_fingerprint')
        _write_csv(root / 'benchmark_sessions.csv', session_columns, [
            {**r, **{k: json.dumps(r[k], sort_keys=True) for k in ('hardware', 'source', 'policy')}} for r in session_rows])
        groups = defaultdict(list)
        for record in records:
            if record.get('session_id') and record.get('timing_group') and record.get('warmup_completed') and record.get('status') == 'success':
                groups[(record['run_id'], record['timing_group'])].append(record)
        grouped = [{**row, 'timing_group': group} for (_, group), entries in sorted(groups.items()) for row in summary_rows(entries)]
        metric_columns = ('timing_group', 'segmentation_method', 'run_id', 'n_slides',
                          *[c for c in SUMMARY_COLUMNS if c.endswith(('_mean', '_std', '_n', '_median', '_q1', '_q3', '_p95'))])
        if grouped:  # Historical warmed runs only.
            _write_csv(root / 'benchmark_warmed_summary.csv', metric_columns, grouped)
        expected = defaultdict(set)
        for session in session_rows:
            expected[session['run_id']].update(item['filename'] for item in session.get('cohort', []))
        for row in summary:
            if row['run_id'] in expected:
                row['n_expected'] = len(expected[row['run_id']])
                row['n_pending'] = max(0, row['n_expected'] - row['n_attempted'])
                row['completion_rate_cohort'] = row['n_slides'] / row['n_expected'] if row['n_expected'] else None
    _write_csv(root / SUMMARY_CSV, SUMMARY_COLUMNS, summary)
    return summary
