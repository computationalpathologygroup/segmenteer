"""Lossless, independently published WSI predictions."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
import yaml

from segmenteer.benchmark.resume import ResumeArtifact, ResumeStats, fingerprint, image_fingerprint
from segmenteer.benchmark.timing import timing_payload
from segmenteer.io.atomic import write_text_atomic
from segmenteer.io.mask_store import MaskPrediction

LAYOUT = 'npz-packbits-v1'


class IncompatibleCheckpoint(ValueError):
    """Existing prediction belongs to a different input or configuration."""


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _record(archive):
    """Read only the small record; never read packed mask data during resume."""
    if set(archive.namelist()) != {'mask.npy', 'record.npy'} or len(archive.namelist()) != 2:
        raise ValueError('Invalid prediction archive members')
    info = archive.getinfo('record.npy')
    if info.file_size > 16 * 1024 * 1024:
        raise ValueError('Prediction metadata exceeds size limit')
    with archive.open(info) as handle:
        raw = np.lib.format.read_array(handle, allow_pickle=False)
    if raw.dtype != np.uint8 or raw.ndim != 1:
        raise ValueError('Invalid prediction metadata encoding')
    record = json.loads(raw.tobytes())
    if record.get('layout') != LAYOUT:
        raise ValueError('Unknown prediction layout')
    meta = record['mask']
    h, w = meta['shape']
    if type(h) is not int or type(w) is not int or min(h, w) <= 0:
        raise ValueError('Invalid mask dimensions')
    size = (h * w + 7) // 8
    member = archive.getinfo('mask.npy')
    if member.compress_type != zipfile.ZIP_STORED or not size < member.file_size <= size + 65536:
        raise ValueError('Invalid packed mask size')
    # Central-directory bounds detect truncation without reading the mask.
    if member.header_offset + member.file_size + 30 > archive.start_dir:
        raise ValueError('Truncated packed mask')
    if record.get('packed_mask_bytes') != size:
        raise ValueError('Invalid packed mask metadata')
    return record


def read_checkpoint_record(path):
    """Read spatial metadata and optional measurements without decoding the mask."""
    with zipfile.ZipFile(path) as archive:
        return _record(archive)


def read_checkpoint_prediction(path):
    """Verify packed bytes and reconstruct the exact binary raster."""
    with zipfile.ZipFile(path) as archive:
        record = _record(archive)
        with archive.open('mask.npy') as handle:
            packed = np.lib.format.read_array(handle, allow_pickle=False)
    if packed.dtype != np.uint8 or packed.shape != (record['packed_mask_bytes'],):
        raise ValueError('Invalid packed mask array')
    meta = record['mask']
    if hashlib.sha256(packed).hexdigest() != record['mask_sha256']:
        raise ValueError('Packed mask checksum mismatch')
    h, w = meta['shape']
    mask = np.unpackbits(packed, count=h*w, bitorder='little').reshape(h, w).view(np.bool_)
    return MaskPrediction(mask, meta['native_width'], meta['native_height'], tuple(meta['native_mpp']),
                          tuple(meta['origin_level0']), tuple(meta['extent_level0']))


def _write_array(archive, name, array):
    with archive.open(name, 'w', force_zip64=True) as handle:
        np.lib.format.write_array(handle, array, allow_pickle=False)


class CheckpointStore:
    """Prediction-only files plus an optional independent measurement archive."""
    def __init__(self, output_dir, *, benchmark=False, profiling_mode=None, reader=None,
                 session=None, method=None, parameters=None, source_sha256=None,
                 output_format='mask', measurement_store=None):
        self.output_dir = Path(output_dir)
        self.predictions_dir = self.output_dir / 'predictions'
        self.benchmark = benchmark
        self.profiling_mode = profiling_mode
        self.reader = reader
        self.session = session
        self.method = method
        self.parameters = parameters
        self.source_sha256 = source_sha256
        self.output_format = output_format
        self.measurements = measurement_store
        self.stats = ResumeStats()
        self._input_signatures = {}
        self._prepared = set()
        self.phase_callback = None

    def _phase(self, name):
        if self.phase_callback is not None:
            self.phase_callback(name)

    def prepare(self, configurations):
        for run_id, config in configurations.items():
            if run_id in self._prepared:
                continue
            folder = self.predictions_dir / run_id
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / 'configuration.yaml'
            expected = {'layout': LAYOUT if self.output_format == 'mask' else 'vector-v1',
                        'storage_version': 2, 'run_id': run_id, 'configuration': config,
                        'prediction_format': self.output_format, 'reader': self.reader,
                        'method': self.method or run_id.split('__')[0],
                        'parameters': self.parameters if self.parameters is not None else config.get('params', {}),
                        'package_source_sha256': self.source_sha256}
            expected = json.loads(_json(expected))
            if path.exists():
                if yaml.safe_load(path.read_text(encoding='utf-8')) != expected:
                    raise IncompatibleCheckpoint(f'Incompatible configuration: {path}; use a new experiment directory.')
            else:
                if any(folder.glob('*.npz')) or any(folder.glob('*.geojson')) or any(folder.glob('*.xml')):
                    raise IncompatibleCheckpoint(f'Missing configuration for existing predictions: {folder}')
                write_text_atomic(path, yaml.safe_dump(expected, sort_keys=False))
            for pattern in ('.pending-*.tmp', '.configuration.yaml.*'):
                for temporary in folder.glob(pattern):
                    temporary.unlink(missing_ok=True)
            self._prepared.add(run_id)

    def path(self, run_id, image):
        suffix = 'npz' if self.output_format == 'mask' else self.output_format
        return self.predictions_dir / run_id / (Path(image).stem + '.' + suffix)

    def _measurement(self, result, signature, prediction_id=None):
        if self.measurements is None:
            return
        record = timing_payload(result, image_signature=signature)
        record.pop('hardware', None)  # Hardware is recorded once in the session.
        record.update(atomic_attempt_version=1, prediction_id=prediction_id)
        self.measurements.append(record)

    def __call__(self, result):
        self._phase('checkpoint provenance and input validation')
        image = Path(result.image_path)
        signature = self._input_signatures.pop((result.run_id, image.stem), None)
        if signature is None:
            signature = image_fingerprint(image)
        if self.session is not None:
            self.session.observe(result)
        if result.failed:
            self._measurement(result, signature)
            return
        if image_fingerprint(image) != signature:
            raise IncompatibleCheckpoint(f'Input changed during inference: {image}')
        measured = result.benchmark_enabled
        started = time.perf_counter() if measured else None
        self._phase('checkpoint encoding and archive write')
        try:
            if self.output_format == 'mask':
                prediction_id = self._save_mask(result, image, signature, started)
            else:
                prediction_id = self._save_vector(result, image, signature, started)
        except Exception as exc:
            # Persist a full traceback if output conversion or publication fails.
            if self.measurements is not None:
                import traceback
                result.error = f'{type(exc).__name__}: {exc}\n\n{traceback.format_exc()}'
                result.failed_phase = 'prediction export or publication'
                result.failed_attempt_time_s = (result.segmentation_call_time_s or 0) + (time.perf_counter() - started)
                self._measurement(result, signature)
            raise
        if measured:
            result.total_processing_time_s = result.segmentation_call_time_s + result.serialization_time_s
            result.total_with_commit_time_s = result.total_processing_time_s + (result.commit_time_s or 0.0)
        self._measurement(result, signature, prediction_id)

    def _save_mask(self, result, image, signature, started):
        if not isinstance(result.geojson, MaskPrediction):
            raise ValueError('Native mask output requires a binary mask')
        prediction = result.geojson
        packed = np.packbits(prediction.mask, axis=None, bitorder='little')
        meta = {'shape': list(prediction.mask.shape), 'native_width': prediction.native_width,
                'native_height': prediction.native_height, 'native_mpp': prediction.native_mpp,
                'origin_level0': prediction.origin_level0, 'extent_level0': prediction.extent,
                'bitorder': 'little'}
        resolution = getattr(result, 'resolution', None) or {}
        if resolution.get('mask_grid_policy'):
            meta['grid_policy'] = resolution['mask_grid_policy']
            meta['input_grid_shape'] = resolution['input_grid_shape']
        checksum = hashlib.sha256(packed).hexdigest()
        result.compressed_size_bytes = packed.nbytes
        if started is not None:
            result.encoding_time_s = time.perf_counter() - started
        # No measurement fields, timestamps or duplicated execution provenance.
        record = {'schema_version': 4, 'storage_version': 2, 'layout': LAYOUT,
                  'atomic_attempt_version': 1, 'status': 'success', 'run_id': result.run_id,
                  'filename': image.name, 'image_path': str(image.resolve()),
                  'image_fingerprint': signature, 'config_fingerprint': fingerprint(result.segmenter_config),
                  'prediction_protocol': result.prediction_protocol, 'mask': meta,
                  'packed_mask_bytes': packed.nbytes, 'mask_sha256': checksum}
        record_bytes = _json(record).encode()
        path = self.path(result.run_id, image)
        fd, name = tempfile.mkstemp(prefix='.pending-', suffix='.tmp', dir=path.parent)
        temporary = Path(name)
        published = False
        try:
            with os.fdopen(fd, 'wb') as stream:
                with zipfile.ZipFile(stream, 'w', compression=zipfile.ZIP_STORED) as archive:
                    _write_array(archive, 'mask.npy', packed)
                    self._phase('checkpoint metadata and ZIP finalization')
                    _write_array(archive, 'record.npy', np.frombuffer(record_bytes, dtype=np.uint8))
                if started is not None:
                    result.prediction_file_size_bytes = stream.tell()
                    result.serialization_time_s = time.perf_counter() - started
                    commit_started = time.perf_counter()
                self._phase('checkpoint flush')
                stream.flush()
                self._phase('checkpoint fsync')
                os.fsync(stream.fileno())
                self._phase('checkpoint file close')
            self._phase('checkpoint final input validation')
            if image_fingerprint(image) != signature:
                raise IncompatibleCheckpoint(f'Input changed during persistence: {image}')
            self._phase('checkpoint atomic rename')
            temporary.replace(path)
            published = True
            if started is not None:
                result.commit_time_s = time.perf_counter() - commit_started
        finally:
            if not published:
                self._phase('checkpoint temporary cleanup')
                temporary.unlink(missing_ok=True)
        return hashlib.sha256(record_bytes).hexdigest()

    def _save_vector(self, result, image, signature, started):
        from segmenteer.io.predictions import save_prediction
        path = self.path(result.run_id, image)
        prediction = result.geojson
        if isinstance(prediction, MaskPrediction):
            # Native inference remains unchanged; only the export is polygonized.
            begin = time.perf_counter() if started is not None else None
            prediction = prediction.to_geojson()
            if begin is not None:
                result.polygon_conversion_time_s = time.perf_counter() - begin
        if image_fingerprint(image) != signature:
            raise IncompatibleCheckpoint(f'Input changed during inference: {image}')
        save_prediction(prediction, path)
        stat = path.stat()
        result.compressed_size_bytes = stat.st_size
        if started is not None:
            result.prediction_file_size_bytes = stat.st_size
        if started is not None:
            result.serialization_time_s = time.perf_counter() - started
            result.commit_time_s = None  # Atomic vector writer includes flush in serialization.
        # Avoid rereading large exports; benchmark reuse is linked to file stat.
        return fingerprint({'size_bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns})

    def load_completed(self, *, run_id, image_path, expected_config, expected_method_name,
                       retain_geometry=True, expected_prediction_protocol=None,
                       expected_benchmark=None, expected_profiling_mode=None):
        image_path = Path(image_path)
        signature = image_fingerprint(image_path)
        self._input_signatures[(run_id, image_path.stem)] = signature
        path = self.path(run_id, image_path)
        if not path.is_file():
            return None, 'not yet written'
        try:
            if self.output_format != 'mask':
                # Vector files have no mandatory sidecars. Only a matching measured
                # attempt can certify their source identity for resume.
                if self.measurements is None:
                    return None, 'unverified vector export'
                stat = path.stat()
                prediction_id = fingerprint({'size_bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns})
                record = self.measurements.matching(image_path.stem, prediction_id, expected_profiling_mode, signature)
                if record is None:
                    return None, 'measurements missing'
                from segmenteer.io.predictions import read_prediction
                geometry = read_prediction(path) if retain_geometry else {'type': 'FeatureCollection', 'features': []}
            else:
                record = read_checkpoint_record(path)
                if record.get('filename') != image_path.name or record.get('image_path') != str(image_path.resolve()) or record.get('image_fingerprint') != signature:
                    raise IncompatibleCheckpoint(f'Input identity changed: {image_path}; use a new experiment directory.')
                if record.get('run_id') != run_id or record.get('config_fingerprint') != fingerprint(expected_config) or record.get('status') != 'success':
                    raise IncompatibleCheckpoint(f'Configuration changed: {path}')
                if expected_prediction_protocol is not None and record.get('prediction_protocol') != expected_prediction_protocol:
                    raise IncompatibleCheckpoint(f'Prediction protocol changed: {path}')
                if self.measurements is not None:
                    prediction_id = hashlib.sha256(_json(record).encode()).hexdigest()
                    measurement = self.measurements.matching(image_path.stem, prediction_id, expected_profiling_mode, signature)
                    if measurement is None:
                        return None, 'measurements missing'
                    record = measurement
                else:
                    # No benchmark archive is required for standard inference.
                    record = {**record, 'benchmark_enabled': False}
                geometry = read_checkpoint_prediction(path) if retain_geometry else {'type': 'FeatureCollection', 'features': []}
        except IncompatibleCheckpoint:
            raise
        except (ValueError, KeyError, TypeError, AttributeError, EOFError, zipfile.BadZipFile):
            self.stats.invalid_artifacts += 1
            return None, 'invalid stored prediction'
        self._input_signatures.pop((run_id, image_path.stem), None)
        self.stats.reused += 1
        return ResumeArtifact(geometry, record), 'completed'

    def discard_partial(self, run_id, image_stem):
        """Retain the existing file until its replacement has been published."""
