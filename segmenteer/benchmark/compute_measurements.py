"""Raw compute measurements: one atomic, uncompressed NPZ per configuration.

Numeric values are column-oriented; sparse/string/structured values and session
provenance are UTF-8 JSON. No pickle, per-slide sidecars or prediction pixels.
"""
from __future__ import annotations

import json
import math
import os
import tempfile
import time
from pathlib import Path

import numpy as np

from segmenteer.benchmark.provenance import utc_now

DIRECTORY = 'compute_measurements'
CHECKPOINT_ATTEMPTS = 25
CHECKPOINT_SECONDS = 60
SCHEMA = 'compute-measurements-v1'


def _json_array(value):
    return np.frombuffer(json.dumps(value, ensure_ascii=False, separators=(',', ':'),
                                    allow_nan=False).encode('utf-8'), dtype=np.uint8)


def _json_read(value):
    if value.dtype != np.uint8 or value.ndim != 1:
        raise ValueError('Invalid measurement JSON encoding')
    return json.loads(value.tobytes())


def read_measurements(path):
    """Return shared session metadata and all actual attempts, in write order."""
    with np.load(path, allow_pickle=False) as z:
        header = _json_read(z['metadata'])
        rows = _json_read(z['records'])
        names = z['numeric_names'].tolist()
        types = header['numeric_types']
        values = z['values']
        slides, sessions, statuses = (z[k].tolist() for k in ('slide_ids', 'session_ids', 'status'))
        if (header.get('schema') != SCHEMA or header['run_id'] != Path(path).stem or
                values.shape != (len(rows), len(names)) or len(set(names)) != len(names) or
                len(types) != len(names) or not all(len(x) == len(rows) for x in (slides, sessions, statuses))):
            raise ValueError(f'Invalid measurement archive: {path}')
        for i, row in enumerate(rows):
            row.update(slide_id=slides[i], session_id=sessions[i] or None, status=statuses[i])
            for j, name in enumerate(names):
                value = values[i, j]
                row[name] = None if np.isnan(value) else int(value) if types[j] == 'int' else float(value)
            if row.get('run_id') != header['run_id'] or row['session_id'] not in header['sessions']:
                raise ValueError(f'Invalid measurement row identity: {path}')
    return header, rows


def write_measurements(path, run_id, sessions, rows):
    """Replace the archive atomically, retaining full traceback text and precision."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Only scalars exactly representable in float64 are made numeric columns.
    # Large integers (e.g. nanosecond timestamps) remain exact JSON integers.
    reserved = {'slide_id', 'session_id', 'status'}
    candidates = sorted(set().union(*(row.keys() for row in rows)) - reserved) if rows else []
    names, types = [], []
    for key in candidates:
        present = [r[key] for r in rows if r.get(key) is not None]
        if present and all(type(v) in (int, float) and math.isfinite(v) and
                           (type(v) is not int or abs(v) <= 2**53) for v in present):
            names.append(key)
            types.append('int' if all(type(v) is int for v in present) else 'float')
    numbers = np.full((len(rows), len(names)), np.nan, dtype=np.float64)
    skip = reserved | set(names)
    for i, row in enumerate(rows):
        for j, key in enumerate(names):
            if row.get(key) is not None:
                numbers[i, j] = row[key]
    text = [{k: v for k, v in row.items() if k not in skip} for row in rows]
    fd, temp = tempfile.mkstemp(prefix='.pending-', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            np.savez(stream, metadata=_json_array({'schema': SCHEMA, 'run_id': run_id,
                     'sessions': sessions, 'numeric_types': types}), records=_json_array(text),
                     numeric_names=np.asarray(names, dtype=str), values=numbers,
                     slide_ids=np.asarray([r['slide_id'] for r in rows], dtype=str),
                     session_ids=np.asarray([r['session_id'] or '' for r in rows], dtype=str),
                     status=np.asarray([r['status'] for r in rows], dtype=str))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


class MeasurementStore:
    def __init__(self, path, session):
        self.path = Path(path)
        self.run_id = self.path.stem
        self.session = session
        self.sessions, self.rows = {}, []
        if self.path.is_file():
            header, self.rows = read_measurements(self.path)
            self.sessions = header['sessions']
        self.by_slide = {}
        for row in self.rows:
            self.by_slide.setdefault(row['slide_id'], []).append(row)
        self.pending = 0
        self.last_flush = time.monotonic()
        self.flush_wall_time_s = 0.0

    def matching(self, stem, prediction_id, profiling_mode, input_signature):
        for row in reversed(self.by_slide.get(stem, ())):
            if (row['status'] == 'success' and row.get('prediction_id') == prediction_id and
                    row.get('profiling_mode') == profiling_mode and row.get('image_fingerprint') == input_signature):
                previous = self.sessions[row['session_id']]
                if previous.get('computation_fingerprint') != self.session.payload.get('computation_fingerprint'):
                    continue
                if self.session.options.get('require_loaded_model_identity'):
                    prior = previous.get('loaded_model_identity')
                    if not prior or previous.get('model_identity_status') != 'loaded_torch_state_verified':
                        continue
                    self.session.prior_model_digests.add(prior['sha256'])
                    if len(self.session.prior_model_digests) != 1 or (self.session.observed and self.session.payload['loaded_model_identity']['sha256'] not in self.session.prior_model_digests):
                        raise ValueError('Loaded model identity differs between predictions')
                # Explicit full-input hashing remains opt-in and is checked on reuse.
                if self.session.options.get('hash_inputs'):
                    expected = self.session.inputs_by_name[row['filename']]
                    prior_input = next((v for v in previous.get('cohort', ()) if v['filename'] == row['filename']), None)
                    if prior_input != expected:
                        continue
                return row
        return None

    def append(self, row):
        row = dict(row)
        row['slide_id'] = Path(row['filename']).stem
        sid = self.session.payload['session_id']
        row['session_id'] = sid
        self.rows.append(row)
        self.by_slide.setdefault(row['slide_id'], []).append(row)
        self.sessions[sid] = self.session.payload
        self.pending += 1
        if self.pending >= CHECKPOINT_ATTEMPTS or time.monotonic() - self.last_flush >= CHECKPOINT_SECONDS:
            self.flush()

    def flush(self, *, status='running'):
        if not self.pending and self.session.payload['session_id'] not in self.sessions:
            return  # A fully reused run must not rewrite measurements.
        if not self.pending and status == 'running':
            return
        self.session.payload.update(status=status, updated_at_utc=utc_now(),
                                    session_wall_time_s=time.perf_counter()-self.session.started,
                                    measurement_archive_write_wall_time_before_snapshot_s=self.flush_wall_time_s,
                                    model_identity_wall_time_s=self.session.model_identity_wall_time_s)
        started = time.perf_counter()
        write_measurements(self.path, self.run_id, self.sessions, self.rows)
        self.flush_wall_time_s += time.perf_counter() - started
        self.last_flush = time.monotonic()
        self.pending = 0


def archives(root):
    """Accept either an experiment root or its compute_measurements directory."""
    root = Path(root)
    if (root / DIRECTORY).is_dir():
        root = root / DIRECTORY
    if root.name != DIRECTORY or not root.is_dir():
        return []
    return sorted(root.glob('*.npz'))


def latest_records(root):
    """Latest actual attempt per slide, including failures; no prediction reads."""
    result = []
    for path in archives(root):
        _, rows = read_measurements(path)
        latest = {r['slide_id']: r for r in rows}
        result.extend(latest.values())
    return result
