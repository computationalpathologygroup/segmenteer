from __future__ import annotations
import os
import tempfile
import time
from pathlib import Path
from segmenteer.io.hpc_store import checkpoint
import yaml
from segmenteer.benchmark.runner import BenchmarkResult
from segmenteer.io.predictions import (
    normalize_prediction_format,
    prediction_path,
    save_prediction,
)

PREDICTIONS_DIR = "predictions"
CONFIG_FILE = "config.yaml"


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", dir=path.parent, text=True
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


class PredictionOutputWriter:
    """Persist predictions and attempt records in the configured output format."""
    def __init__(self, output_dir: Path | str, output_format: str = "mask", *, flat_masks: bool = False) -> None:
        self.output_dir = Path(output_dir)
        self.output_format = normalize_prediction_format(output_format)
        self.flat_masks = flat_masks and self.output_format == "mask"
        self._configured: set[str] = set()
        self.sessions = {}

    def _configure(self, result: BenchmarkResult, method_dir: Path) -> None:
        if result.run_id in self._configured:
            return
        if self.flat_masks:
            from segmenteer.io.mask_store import ensure_configuration
            if not isinstance(result.segmenter_config, dict):
                raise ValueError('Mask output requires a segmenter configuration')
            ensure_configuration(method_dir, result.segmenter_config)
        elif result.segmenter_config is not None:
            _write_text_atomic(method_dir / CONFIG_FILE, yaml.safe_dump(result.segmenter_config, sort_keys=False))
        self._configured.add(result.run_id)

    def _checkpoint(self, method_dir, run_id):
        started = time.perf_counter() if run_id in self.sessions else None
        checkpoint(method_dir)
        if run_id in self.sessions:
            self.sessions[run_id].checkpoint_time_s += time.perf_counter() - started

    def __call__(self, result: BenchmarkResult) -> None:
        """Persist a measured attempt and finalize its timing record.

        Serialization covers encoding or file output. Database insert+commit
        time is stored in the session at finish, not in a second per-slide commit.
        """
        from segmenteer.io.mask_store import MaskPrediction, database, encode_prediction, insert_attempt
        from segmenteer.benchmark.timing import timing_payload, read_record_for_slide
        if result.image_path is None:
            raise ValueError("Runner result is missing image_path.")
        method_dir = self.output_dir / result.run_id
        self._configure(result, method_dir)
        stem = result.image_path.stem
        # Reject ambiguous slide stems for direct callers.
        existing = read_record_for_slide(self.output_dir, result.run_id, stem) if self.output_format != "mask" else None
        if existing and existing['filename'] != result.image_path.name:
            raise ValueError(f"Ambiguous slide stem: {stem}")
        if result.run_id in self.sessions:
            self.sessions[result.run_id].observe(result)
        encoded = None
        saved_prediction = None
        measured = result.benchmark_enabled
        start = time.perf_counter() if measured else None
        if not result.failed:
            if self.output_format == 'mask':
                if not isinstance(result.geojson, MaskPrediction):
                    raise ValueError('Mask output requires a native binary prediction; vector fallback is not allowed.')
                encoded = encode_prediction(result.geojson)
                if measured:
                    result.encoding_time_s = time.perf_counter() - start
                result.compressed_size_bytes = len(encoded[0])
            else:
                saved_prediction = prediction_path(method_dir / PREDICTIONS_DIR, stem, self.output_format)
                if saved_prediction.exists() and existing is None:
                    raise ValueError(f"Existing prediction without verifiable slide identity: {saved_prediction}")
                save_prediction(result.geojson, saved_prediction)
                result.compressed_size_bytes = saved_prediction.stat().st_size
            if measured:
                result.serialization_time_s = time.perf_counter() - start
                result.total_processing_time_s = result.segmentation_call_time_s + result.serialization_time_s
        payload = timing_payload(result, prediction_file=saved_prediction)
        payload['atomic_attempt_version'] = 1
        with database(method_dir, write=True) as con:
            db_start = time.perf_counter() if measured else None
            attempt_id = insert_attempt(con, stem, payload, encoded)
            con.commit()
            if measured:
                result.commit_time_s = time.perf_counter() - db_start
        if result.total_processing_time_s is not None:
            result.total_with_commit_time_s = result.total_processing_time_s + result.commit_time_s
        if result.run_id in self.sessions:
            session = self.sessions[result.run_id]
            session.attempt_commit_times[str(attempt_id)] = result.commit_time_s
            session.database_commit_time_s += result.commit_time_s
            session.new_successes += int(not result.failed)
            session.new_failures += int(result.failed)
        self._checkpoint(method_dir, result.run_id)
