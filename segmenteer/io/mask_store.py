"""Lossless native mask storage and transactional per-configuration records.

SQLite rollback journal, FULL synchronization; one writer recommended. Use only
on filesystems that implement SQLite locking correctly. No external codec needed.
"""
from __future__ import annotations
from segmenteer.io.hpc_store import db_path, persistent_db_path, mark_database_dirty
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import math
import sqlite3
import zlib
import numpy as np

DB_NAME = 'benchmark.sqlite'
DURATION_FIELDS = ('initialization_time_s', 'algorithm_time_s', 'total_processing_time_s',
                   'segmentation_call_time_s', 'image_loading_time_s', 'preprocessing_time_s',
                   'polygon_conversion_time_s', 'serialization_time_s', 'postprocessing_time_s',
                   'encoding_time_s', 'commit_time_s', 'failed_attempt_time_s')
NUMERIC_FIELDS = (*DURATION_FIELDS, 'native_pixels', 'processed_pixels', 'peak_gpu_memory_bytes',
                  'peak_gpu_reserved_bytes', 'peak_host_memory_bytes', 'compressed_size_bytes')

@dataclass
class MaskPrediction:
    """Binary mask on a level-0 rectangle; default extent is the full slide."""
    mask: np.ndarray
    native_width: int
    native_height: int
    native_mpp: tuple[float, float]
    origin_level0: tuple[int, int] = (0, 0)
    extent_level0: tuple[int, int] | None = None

    def __post_init__(self):
        if self.mask.dtype != np.bool_ or self.mask.ndim != 2 or not self.mask.size:
            raise ValueError('Expected nonempty 2D boolean mask')
        if len(self.native_mpp) != 2 or any(not math.isfinite(v) or v <= 0 for v in (self.native_width, self.native_height, *self.native_mpp)):
            raise ValueError('Invalid spatial calibration')
        _validate_extent(self.origin_level0, self.extent_level0, self.native_width, self.native_height)

    @property
    def extent(self):
        return self.extent_level0 or (self.native_width, self.native_height)

    @property
    def full_slide(self):
        return tuple(self.origin_level0) == (0, 0) and tuple(self.extent) == (self.native_width, self.native_height)

    def to_geojson(self):
        """Polygonize mask pixels in level-0 coordinates."""
        from segmenteer.core.utils import mask_to_geojson
        h, w = self.mask.shape
        ew, eh = self.extent
        result = mask_to_geojson(self.mask, scaling_factor=(w/ew, h/eh))
        if tuple(self.origin_level0) != (0, 0):
            from shapely.affinity import translate
            from shapely.geometry import shape, mapping
            for feature in result['features']:
                feature['geometry'] = mapping(translate(shape(feature['geometry']), *self.origin_level0))
        return result


def _validate_extent(origin, extent, width, height):
    if not isinstance(origin, (tuple, list)) or len(origin) != 2 or any(type(v) is not int or v < 0 for v in origin):
        raise ValueError('Invalid mask origin')
    if extent is None:
        if tuple(origin) != (0, 0):
            raise ValueError('A nonzero mask origin requires an explicit extent')
        return
    if not isinstance(extent, (tuple, list)) or len(extent) != 2 or any(type(v) is not int or v <= 0 for v in extent):
        raise ValueError('Invalid mask extent')
    if origin[0] + extent[0] > width or origin[1] + extent[1] > height:
        raise ValueError('Mask extent lies outside the slide')


def encode_prediction(prediction):
    """Encode a row-major, little-endian bit-packed mask or native vector with zlib."""
    if isinstance(prediction, MaskPrediction):
        h, w = prediction.mask.shape
        meta = {'kind': 'mask', 'codec': 'packbits-zlib3-v1', 'height': h, 'width': w,
                'native_width': prediction.native_width, 'native_height': prediction.native_height,
                'native_mpp': prediction.native_mpp, 'origin_level0': list(prediction.origin_level0)}
        if not prediction.full_slide:
            meta['extent_level0'] = list(prediction.extent)
        blob = zlib.compress(np.packbits(prediction.mask, axis=None, bitorder='little'), 3)
    else:
        # Preserve native vectors without rasterization.
        if not isinstance(prediction, dict) or prediction.get('type') != 'FeatureCollection' or not isinstance(prediction.get('features'), list):
            raise ValueError('Expected native vector FeatureCollection')
        meta = {'kind': 'vector', 'codec': 'json-zlib3-v1'}
        blob = zlib.compress(json.dumps(prediction, separators=(',', ':'), allow_nan=False).encode(), 3)
    return blob, meta


def decode_prediction(blob, meta):
    """Restore the native prediction using its stored codec and shape."""
    data = zlib.decompress(blob)
    if meta['codec'] == 'json-zlib3-v1':
        prediction = json.loads(data)
        if not isinstance(prediction, dict) or prediction.get('type') != 'FeatureCollection' or not isinstance(prediction.get('features'), list):
            raise ValueError('Invalid native vector prediction')
        return prediction
    if meta['codec'] != 'packbits-zlib3-v1':
        raise ValueError('Unknown mask codec')
    h, w = meta['height'], meta['width']
    if h <= 0 or w <= 0 or len(data) != (h*w+7)//8:
        raise ValueError('Invalid packed mask size')
    mask = np.unpackbits(np.frombuffer(data, dtype=np.uint8), count=h*w, bitorder='little').reshape(h,w).view(np.bool_)
    return MaskPrediction(mask, meta['native_width'], meta['native_height'], tuple(meta['native_mpp']),
                          tuple(meta.get('origin_level0', (0, 0))),
                          tuple(meta['extent_level0']) if 'extent_level0' in meta else None)


def _digest(blob, meta_json):
    digest = hashlib.sha256(meta_json.encode() + b'\0')
    digest.update(blob)
    return digest.hexdigest()


def is_finalized(record):
    """Check whether an attempt was committed successfully."""
    return record.get('atomic_attempt_version') == 1 or record.get('commit_time_s') is not None


# SQLite JSON is built in on supported Python/SQLite versions. CASE prevents
# malformed metadata from raising an SQL exception during listing.
FINALIZED_SQL = "(a.commit_time_s IS NOT NULL OR CASE WHEN json_valid(a.metadata) THEN json_extract(a.metadata, '$.atomic_attempt_version') = 1 ELSE 0 END)"


def validate_encoded(blob, metadata, checksum):
    """Check encoded bytes and spatial metadata without allocating a raster."""
    if not isinstance(blob, bytes) or not blob or not isinstance(metadata, str):
        raise ValueError('Missing prediction data')
    if _digest(blob, metadata) != checksum:
        raise ValueError('Corrupt stored prediction checksum')
    meta = json.loads(metadata)
    if not isinstance(meta, dict):
        raise ValueError('Invalid prediction metadata')
    if meta.get('kind') == 'vector' and meta.get('codec') == 'json-zlib3-v1':
        return meta
    if meta.get('kind') != 'mask' or meta.get('codec') != 'packbits-zlib3-v1':
        raise ValueError('Unknown prediction codec')
    if any(type(meta.get(k)) is not int or meta[k] <= 0 for k in ('height','width','native_height','native_width')):
        raise ValueError('Invalid mask dimensions')
    mpp = meta.get('native_mpp')
    if not isinstance(mpp, (list, tuple)) or len(mpp) != 2 or any(type(v) not in (int,float) or not math.isfinite(v) or v <= 0 for v in mpp):
        raise ValueError('Invalid native MPP')
    _validate_extent(meta.get('origin_level0'), meta.get('extent_level0'), meta['native_width'], meta['native_height'])
    return meta


def completed_row(method_dir, stem):
    """Fetch latest measured attempt and its exact prediction in one query."""
    if not db_path(method_dir).is_file():
        return None
    with database(method_dir) as con:
        return con.execute("""SELECT a.*, p.blob AS prediction_blob,
            p.metadata AS prediction_metadata, p.checksum AS prediction_checksum
            FROM attempts a LEFT JOIN predictions p ON p.attempt_id=a.id AND p.stem=a.stem
            WHERE a.stem=? AND a.status NOT LIKE 'warmup%'
            ORDER BY a.id DESC LIMIT 1""", (stem,)).fetchone()



@contextmanager
def database(method_dir, *, write=False, flat=False):
    """Open a database connection; callers commit writes explicitly. Closing rolls back pending writes."""
    path = db_path(method_dir, flat=flat)
    if write:
        path.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(path, timeout=60)
    else:
        con = sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True, timeout=60)
    con.row_factory = sqlite3.Row
    try:
        if write:
            con.execute('PRAGMA journal_mode=DELETE')
            con.execute('PRAGMA synchronous=FULL')
            con.execute('PRAGMA foreign_keys=ON')
            version = con.execute('PRAGMA user_version').fetchone()[0]
            if version not in (0, 1):
                raise ValueError(f'Unsupported database schema version {version}: {path}')
            if version == 0:
                numeric = ', '.join(f'{name} '+('INTEGER' if name.endswith(('_bytes','_pixels')) else 'REAL') for name in NUMERIC_FIELDS)
                con.execute(f'''CREATE TABLE IF NOT EXISTS attempts (
                    id INTEGER PRIMARY KEY, stem TEXT NOT NULL COLLATE NOCASE, filename TEXT NOT NULL,
                    status TEXT NOT NULL, metadata TEXT NOT NULL, {numeric})''')
                con.execute("""CREATE TABLE IF NOT EXISTS execution_sessions (
                    id TEXT PRIMARY KEY, started_at_utc TEXT NOT NULL, ended_at_utc TEXT,
                    status TEXT NOT NULL, computation_fingerprint TEXT NOT NULL,
                    timing_group TEXT NOT NULL, payload TEXT NOT NULL)""")
                if 'session_id' not in {row['name'] for row in con.execute('PRAGMA table_info(attempts)')}:
                    con.execute('ALTER TABLE attempts ADD COLUMN session_id TEXT REFERENCES execution_sessions(id)')
                con.execute('CREATE INDEX IF NOT EXISTS attempts_session ON attempts(session_id)')
                con.execute('CREATE INDEX IF NOT EXISTS attempts_stem ON attempts(stem,id)')
                con.execute('''CREATE TABLE IF NOT EXISTS predictions (
                    stem TEXT PRIMARY KEY COLLATE NOCASE, attempt_id INTEGER NOT NULL REFERENCES attempts(id),
                    blob BLOB NOT NULL, metadata TEXT NOT NULL, checksum TEXT NOT NULL)''')
                con.execute("PRAGMA user_version=1")
                con.commit()
            mark_database_dirty(method_dir, flat=flat)
        yield con
    finally:
        con.close()


def read_configuration(method_dir):
    """Read embedded configuration metadata, with a legacy YAML fallback."""
    method = Path(method_dir)
    if db_path(method).is_file():
        with database(method) as con:
            if con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='configuration'").fetchone():
                row = con.execute('SELECT run_id, payload FROM configuration WHERE id=1').fetchone()
                if row is not None:
                    if row['run_id'] != method.name:
                        raise ValueError(f'Configuration identity mismatch: {method}')
                    return json.loads(row['payload'])
    import yaml
    try:
        payload = yaml.safe_load((method / 'config.yaml').read_text(encoding='utf-8'))
    except (OSError, UnicodeDecodeError, yaml.YAMLError):
        return None
    return payload if isinstance(payload, dict) else None


def ensure_configuration(method_dir, config):
    """Initialize a flat mask database or validate its existing configuration."""
    method = Path(method_dir)
    payload = json.dumps(config, sort_keys=True, separators=(',', ':'), allow_nan=False)
    saved = read_configuration(method)
    if saved is not None and json.dumps(saved, sort_keys=True, separators=(',', ':'), allow_nan=False) != payload:
        raise ValueError(f'Configuration mismatch for {method.name}; use a new experiment directory.')
    if saved is not None and db_path(method).is_file():
        with database(method) as con:
            if con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='configuration'").fetchone() and con.execute('SELECT 1 FROM configuration WHERE id=1').fetchone():
                return
    if saved is None and db_path(method).exists():
        with database(method) as con:
            if con.execute('SELECT 1 FROM attempts LIMIT 1').fetchone():
                raise ValueError(f'Missing configuration metadata: {method}')
    with database(method, write=True, flat=True) as con:
        con.execute("""CREATE TABLE IF NOT EXISTS configuration (
            id INTEGER PRIMARY KEY CHECK (id=1), run_id TEXT NOT NULL,
            payload TEXT NOT NULL, storage_version INTEGER NOT NULL)""")
        con.execute('INSERT OR IGNORE INTO configuration VALUES (1, ?, ?, 1)', (method.name, payload))
        row = con.execute('SELECT run_id, payload FROM configuration WHERE id=1').fetchone()
        if (row['run_id'], row['payload']) != (method.name, payload):
            raise ValueError(f'Configuration mismatch for {method.name}')
        con.commit()


def method_directories(root):
    """Discover logical configuration paths for flat databases and legacy outputs."""
    root = Path(root)
    methods = set()
    for path in root.iterdir():
        if path.is_dir() and ((path / DB_NAME).is_file() or (path / 'predictions').is_dir()):
            methods.add(path)
        elif path.is_file() and path.suffix == '.sqlite' and not path.name.startswith('.'):
            with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)) as con:
                tables = {row[0] for row in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                if {'configuration', 'attempts', 'predictions'} <= tables:
                    methods.add(path.with_suffix(''))
    for method in sorted(methods, key=lambda p: p.name.casefold()):
        persistent_db_path(method)
        yield method


def stored_path(method_dir, stem):
    """Return a virtual path only for a finalized stored prediction."""
    if not db_path(method_dir).is_file():
        return None
    with database(method_dir) as con:
        row = con.execute(f"SELECT p.stem FROM predictions p JOIN attempts a ON a.id=p.attempt_id WHERE p.stem=? AND a.status='success' AND {FINALIZED_SQL} AND a.id=(SELECT max(id) FROM attempts WHERE stem=p.stem AND status NOT LIKE 'warmup%')", (stem,)).fetchone()
    return Path(method_dir) / 'predictions' / f'{row[0]}.mask' if row else None


def insert_attempt(con, stem, payload, encoded=None):
    """Insert an attempt and optional prediction in the caller's transaction."""
    old = con.execute('SELECT filename FROM attempts WHERE stem=? LIMIT 1', (stem,)).fetchone()
    if old and old['filename'] != payload['filename']:
        raise ValueError(f'Ambiguous slide stem: {stem}')
    meta = {k:v for k,v in payload.items() if k not in NUMERIC_FIELDS and k != 'session_id'}
    cols = ','.join(NUMERIC_FIELDS)
    marks = ','.join('?' for _ in NUMERIC_FIELDS)
    cursor = con.execute(f'INSERT INTO attempts(stem,filename,status,metadata,session_id,{cols}) VALUES(?,?,?,?,?,{marks})',
                         (stem,payload['filename'],payload.get('status','success'),json.dumps(meta,allow_nan=False), payload.get('session_id'),
                          *(payload.get(k) for k in NUMERIC_FIELDS)))
    if encoded is not None:
        blob, metadata = encoded
        meta_json = json.dumps(metadata, sort_keys=True, separators=(',', ':'))
        con.execute('INSERT OR REPLACE INTO predictions VALUES(?,?,?,?,?)',
                    (stem,cursor.lastrowid,blob,meta_json,_digest(blob,meta_json)))
    return cursor.lastrowid


def record_from_row(row, sessions=None):
    if row is None:
        return None
    record = {**json.loads(row['metadata']), **{k:row[k] for k in NUMERIC_FIELDS}, 'status':row['status']}
    session_id = row['session_id'] if 'session_id' in row.keys() else None
    record['session_id'] = session_id
    if sessions and session_id in sessions:
        session = sessions[session_id]
        record['hardware'] = session['hardware']
        record['timing_group'] = session['timing_group']
        record['session_status'] = session['status']
        record['model_identity_status'] = session['model_identity_status']
        commit = session.get('attempt_commit_times', {}).get(str(row['id']))
        if commit is not None and record.get('commit_time_s') is None:
            record['commit_time_s'] = commit
            if record.get('total_processing_time_s') is not None:
                record['total_with_commit_time_s'] = record['total_processing_time_s'] + commit
    return record


def latest_record(method_dir, stem):
    """Return the latest non-warm-up attempt for a slide."""
    if not (db_path(method_dir)).is_file():
        return None
    with database(method_dir) as con:
        return record_from_row(con.execute("SELECT * FROM attempts WHERE stem=? AND status NOT LIKE 'warmup%' ORDER BY id DESC LIMIT 1",(stem,)).fetchone())


def records(method_dir, *, all_attempts=False):
    """Return the latest measured attempts, or the complete attempt history."""
    with database(method_dir) as con:
        sql = 'SELECT * FROM attempts' if all_attempts else "SELECT a.* FROM attempts a JOIN (SELECT max(id) id FROM attempts WHERE status NOT LIKE 'warmup%' GROUP BY stem) b ON a.id=b.id"
        from segmenteer.benchmark.provenance import read_sessions
        sessions = {s['session_id']: s for s in read_sessions(con)}
        result = []
        for row in con.execute(sql):
            try:
                result.append(record_from_row(row, sessions))
            except (ValueError, TypeError, KeyError):
                result.append({'filename': row['filename'], 'run_id': Path(method_dir).name,
                               'status': 'invalid_metadata', 'method_name': Path(method_dir).name,
                               'session_id': row['session_id'], 'error': 'Unreadable attempt metadata'})
        return result


def stored_paths(method_dir):
    """Return virtual paths for finalized predictions, not filesystem entries."""
    with database(method_dir) as con:
        return [Path(method_dir)/'predictions'/f'{row[0]}.mask' for row in con.execute(
            f"SELECT p.stem FROM predictions p JOIN attempts a ON a.id=p.attempt_id WHERE a.status='success' AND {FINALIZED_SQL} AND a.id=(SELECT max(id) FROM attempts WHERE stem=p.stem AND status NOT LIKE 'warmup%')")]


def read_stored(path, *, geometry=True):
    """Verify the prediction checksum and decode; optionally polygonize a mask."""
    path = Path(path)
    with database(path.parent.parent) as con:
        row = con.execute(f"SELECT p.* FROM predictions p JOIN attempts a ON a.id=p.attempt_id WHERE p.stem=? AND a.status='success' AND {FINALIZED_SQL} AND a.id=(SELECT max(id) FROM attempts WHERE stem=p.stem AND status NOT LIKE 'warmup%')",(path.stem,)).fetchone()
    if row is None:
        raise FileNotFoundError(path)
    prediction = decode_prediction(row['blob'], validate_encoded(row['blob'], row['metadata'], row['checksum']))
    return prediction.to_geojson() if geometry and isinstance(prediction, MaskPrediction) else prediction


def stored_signature(path):
    """Return compressed size and checksum for evaluation cache validation."""
    path = Path(path)
    with database(path.parent.parent) as con:
        row = con.execute('SELECT length(blob),checksum FROM predictions WHERE stem=?',(path.stem,)).fetchone()
    return tuple(row) if row else (-1,'')
