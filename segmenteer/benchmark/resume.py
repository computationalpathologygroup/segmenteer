from __future__ import annotations
from segmenteer.io.hpc_store import db_path
import hashlib
import json
import shutil
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from segmenteer.io.predictions import (
    normalize_prediction_format,
    prediction_path,
    read_prediction,
)
from segmenteer.benchmark.timing import TIMINGS_DIR, load_timing, timing_path, validate_timing
from segmenteer.io.atomic import write_json_atomic
from segmenteer.io.mask_store import DB_NAME, read_configuration, completed_row, record_from_row, validate_encoded, decode_prediction, MaskPrediction
import yaml

PREDICTIONS_DIR = "predictions"
CONFIG_FILE = "config.yaml"


def canonical_json(data: Any) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def fingerprint(data: Any) -> str:
    return hashlib.sha256(canonical_json(data).encode("utf-8")).hexdigest()


def image_fingerprint(image_path: Path | str) -> dict[str, int]:
    stat = Path(image_path).stat()
    return {"size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


@dataclass(frozen=True)
class ResumeArtifact:
    geojson: dict
    timing: dict | None = None


@dataclass
class ResumeStats:
    reused: int = 0
    invalid_artifacts: int = 0
    invalidated_methods: list[str] = field(default_factory=list)


class DatasetResumeStore:
    """Validate existing prediction and timing records before reuse."""
    def __init__(self, output_dir: Path | str, output_format: str = "mask") -> None:
        self.output_dir = Path(output_dir)
        self.output_format = normalize_prediction_format(output_format)
        self.stats = ResumeStats()
        self._config_cache: dict[str, tuple[tuple[int, int], str | None]] = {}

    def prepare(self, configurations: dict[str, dict]) -> None:
        for run_id, expected in configurations.items():
            method_dir = self.output_dir / run_id
            prediction_dir = method_dir / PREDICTIONS_DIR
            if not prediction_dir.exists() and not db_path(method_dir).exists():
                continue
            saved = read_configuration(method_dir) if self.output_format == "mask" else self._read_yaml(method_dir / CONFIG_FILE)
            if saved is not None and fingerprint(saved) == fingerprint(expected):
                continue
            raise ValueError(f"Configuration mismatch for {run_id}; choose a new experiment directory rather than deleting previous results.")

    @staticmethod
    def _compatible_mode(timing, expected_benchmark, expected_profiling_mode):
        measured = timing.get("benchmark_enabled", True)
        if expected_benchmark is not None and measured != expected_benchmark:
            return False
        if measured and expected_profiling_mode is not None:
            return timing.get("profiling_mode", "standard") == expected_profiling_mode
        return True

    def load_completed(
        self,
        *,
        run_id: str,
        image_path: Path,
        expected_config: dict,
        expected_method_name: str,
        retain_geometry: bool = True,
        expected_prediction_protocol: str | None = None,
        expected_benchmark: bool | None = None,
        expected_profiling_mode: str | None = None,
    ) -> tuple[ResumeArtifact | None, str]:
        del expected_method_name
        path = prediction_path(
            self.output_dir / run_id / PREDICTIONS_DIR,
            image_path.stem,
            self.output_format,
        )
        if self.output_format == 'mask':
            row = completed_row(self.output_dir / run_id, image_path.stem)
            if row is None or row['status'] != 'success':
                return None, 'not yet written'
            try:
                if row['filename'] != image_path.name:
                    raise ValueError('Slide identity mismatch')
                timing = validate_timing(record_from_row(row), run_id=run_id,
                                         image_path=image_path, config=expected_config)
                if timing is None:
                    raise ValueError('Missing or incompatible timing')
                if not self._compatible_mode(timing, expected_benchmark, expected_profiling_mode):
                    return None, "incompatible measurement mode"
                if expected_prediction_protocol is not None and timing.get('prediction_protocol') != expected_prediction_protocol:
                    raise ValueError('Outdated prediction protocol')
                meta = validate_encoded(row['prediction_blob'], row['prediction_metadata'], row['prediction_checksum'])
                if meta.get('kind') != 'mask':
                    raise ValueError('Existing prediction is a vector, not a native binary mask.')
                prediction = {'type':'FeatureCollection','features':[]}
                if retain_geometry:
                    prediction = decode_prediction(row['prediction_blob'], meta)
            except (OSError, ValueError, TypeError, KeyError, OverflowError, RuntimeError, zlib.error):
                self.stats.invalid_artifacts += 1
                return None, 'invalid stored prediction'
            self.stats.reused += 1
            return ResumeArtifact(prediction,timing), 'completed'
        if not path.exists():
            return (None, "not yet written")
        try:
            prediction_stat = path.stat()
        except OSError:
            self.stats.invalid_artifacts += 1
            return (None, f"prediction {self.output_format} is unreadable")
        if prediction_stat.st_size == 0:
            self.stats.invalid_artifacts += 1
            return (None, f"prediction {self.output_format} is empty")
        config_path = self.output_dir / run_id / CONFIG_FILE
        try:
            stat = config_path.stat()
        except OSError:
            self.stats.invalid_artifacts += 1
            return (None, "segmenter configuration missing")
        config_signature = (stat.st_size, stat.st_mtime_ns)
        cached = self._config_cache.get(run_id)
        if cached is None or cached[0] != config_signature:
            saved_config = self._read_yaml(config_path)
            saved_fingerprint = (
                fingerprint(saved_config) if saved_config is not None else None
            )
            self._config_cache[run_id] = (config_signature, saved_fingerprint)
        if self._config_cache[run_id][1] != fingerprint(expected_config):
            self.stats.invalid_artifacts += 1
            return (None, "segmenter configuration changed")
        timing = load_timing(
            self.output_dir,
            run_id=run_id,
            image_path=image_path,
            config=expected_config,
        )
        if timing is None:
            self.stats.invalid_artifacts += 1
            return (None, "missing or invalid benchmark timing")
        if not self._compatible_mode(timing, expected_benchmark, expected_profiling_mode):
            return None, "incompatible measurement mode"
        if (
            expected_prediction_protocol is not None
            and timing.get("prediction_protocol") != expected_prediction_protocol
        ):
            self.stats.invalid_artifacts += 1
            return (
                None,
                "outdated mask-to-polygon conversion; prediction must be regenerated",
            )
        prediction_signature = {
            "size_bytes": prediction_stat.st_size,
            "mtime_ns": prediction_stat.st_mtime_ns,
            "suffix": path.suffix.casefold(),
        }
        recorded_signature = timing.get("prediction_signature")
        if (
            recorded_signature is not None
            and recorded_signature != prediction_signature
        ):
            self.stats.invalid_artifacts += 1
            return (None, "prediction changed since completion")
        if retain_geometry or recorded_signature is None:
            try:
                prediction = read_prediction(path)
            except (OSError, UnicodeDecodeError, ValueError, TypeError):
                self.stats.invalid_artifacts += 1
                return (None, f"prediction {self.output_format} is invalid")
        else:
            prediction = {"type": "FeatureCollection", "features": []}
        if recorded_signature is None:
            timing["prediction_signature"] = prediction_signature
            write_json_atomic(
                timing_path(self.output_dir, run_id, image_path.stem), timing
            )
        self.stats.reused += 1
        return (ResumeArtifact(prediction, timing), "completed")

    def discard_partial(self, run_id: str, image_stem: str) -> None:
        if self.output_format == "mask":
            return  # transactional replacement on next success; retain attempt history
        try:
            prediction_path(
                self.output_dir / run_id / PREDICTIONS_DIR,
                image_stem,
                self.output_format,
            ).unlink()
        except FileNotFoundError:
            pass
        try:
            timing_path(self.output_dir, run_id, image_stem).unlink()
        except FileNotFoundError:
            pass

    @staticmethod
    def _read_json(path: Path) -> Any | None:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return None

    @staticmethod
    def _read_yaml(path: Path) -> dict | None:
        try:
            payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, yaml.YAMLError):
            return None
        return payload if isinstance(payload, dict) else None

    @staticmethod
    def _valid_geojson(payload: Any) -> bool:
        return (
            isinstance(payload, dict)
            and payload.get("type") == "FeatureCollection"
            and isinstance(payload.get("features"), list)
        )

    @staticmethod
    def _clear_method_outputs(method_dir: Path) -> None:
        db_path(method_dir).unlink(missing_ok=True)
        predictions = method_dir / PREDICTIONS_DIR
        if predictions.exists():
            shutil.rmtree(predictions)
        timings = method_dir / TIMINGS_DIR
        if timings.exists():
            shutil.rmtree(timings)
        try:
            (method_dir / CONFIG_FILE).unlink()
        except FileNotFoundError:
            pass
