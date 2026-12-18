"""Single-writer local SQLite staging with atomic, persistent snapshots.

No live SQLite writer opens the shared snapshot. Caller holds method locks.
"""
from contextlib import closing, contextmanager
from pathlib import Path
import os
import shutil
import tempfile
import time

_STAGED = {}
CHECKPOINT_ATTEMPTS = 100
CHECKPOINT_SECONDS = 300


def persistent_db_path(method_dir, *, flat=False):
    """Resolve the configuration database, retaining existing nested layouts."""
    method = Path(method_dir).resolve()
    nested = method / 'benchmark.sqlite'
    direct = method.with_name(method.name + '.sqlite')
    has_nested = nested.exists() or nested in _STAGED
    has_direct = direct.exists() or direct in _STAGED
    if has_nested and has_direct:
        raise ValueError(f'Duplicate configuration databases: {nested} and {direct}')
    if has_direct or (flat and not has_nested):
        return direct
    return nested


def db_path(method_dir, *, flat=False):
    """Resolve the active local database or its persistent path."""
    path = persistent_db_path(method_dir, flat=flat)
    return _STAGED[path]['local'] if path in _STAGED else path


def mark_database_dirty(method_dir, *, flat=False):
    """Mark the staged database for publication after a write connection opens."""
    state = _STAGED.get(persistent_db_path(method_dir, flat=flat))
    if state is not None:
        state['dirty'] = True


def _atomic_snapshot(source, destination, *, prefix):
    """Publish a complete closed database using the OS fast-copy path.

    shutil.copyfile uses platform fast-copy syscalls when available and falls
    back to a normal copy. Cross-filesystem incremental publication would
    weaken crash consistency; keep the atomic full-snapshot contract.
    """
    source, destination = Path(source), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=prefix, dir=destination.parent)
    os.close(fd)
    stage = Path(name)
    try:
        shutil.copyfile(source, stage)
        if source.stat().st_size != stage.stat().st_size:
            raise IOError(f'Incomplete SQLite snapshot: {source}')
        with stage.open('r+b') as copied:
            os.fsync(copied.fileno())
        os.replace(stage, destination)
        dirfd = os.open(destination.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(dirfd)
        finally:
            os.close(dirfd)
    finally:
        stage.unlink(missing_ok=True)


def checkpoint(method_dir, *, force=False):
    """Publish a closed database by atomic rename.

    Checkpoint thresholds are checked between attempts. Durability depends on
    the destination filesystem; work since the last snapshot may be lost.
    """
    path = persistent_db_path(method_dir)
    state = _STAGED.get(path)
    if state is None or not state['local'].exists() or not state['dirty']:
        return
    if not force:
        state['count'] += 1
        if state['count'] < CHECKPOINT_ATTEMPTS and time.monotonic() - state['last'] < CHECKPOINT_SECONDS:
            return
    # Copy only after all database connections and journals are closed.
    local = state['local']
    if any(Path(str(local)+suffix).exists() for suffix in ('-journal','-wal','-shm')):
        raise RuntimeError(f'Cannot checkpoint active SQLite database: {local}')
    _atomic_snapshot(local, path, prefix='.benchmark-snapshot-')
    state['count'] = 0
    state['last'] = time.monotonic()
    state['dirty'] = False


@contextmanager
def stage_databases(output_dir, run_ids, *, shared_workers=False, flat=False):
    """Stage databases on node-local scratch and publish snapshots on exit.

    Requires exclusive configuration ownership and a persistent filesystem
    supporting atomic rename and fsync.
    """
    scratch = os.environ.get('SEGMENTEER_SQLITE_SCRATCH')
    if not scratch:
        yield
        return
    if shared_workers:
        raise ValueError('Node-local SQLite staging requires one writer per configuration (--workers 1).')
    root = Path(scratch).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f'SQLite scratch directory does not exist: {root}')
    with tempfile.TemporaryDirectory(prefix='segmenteer-db-', dir=root) as tmp:
        paths = []
        try:
            for i, run_id in enumerate(run_ids):
                method = Path(output_dir).resolve() / run_id
                persistent = persistent_db_path(method, flat=flat)
                local = Path(tmp)/f'{i}.sqlite'
                if persistent.exists():
                    if any(Path(str(persistent)+suffix).exists() for suffix in ('-journal', '-wal', '-shm')):
                        raise RuntimeError(f'Recover the existing database before staging: {persistent}')
                    shutil.copyfile(persistent, local)
                _STAGED[persistent] = {'local': local, 'count':0, 'last':time.monotonic(), 'dirty':False}
                paths.append((method, persistent))
            yield
        finally:
            try:
                for method, _ in paths:
                    checkpoint(method, force=True)
            finally:
                for _, persistent in paths:
                    _STAGED.pop(persistent, None)


@contextmanager
def stage_sqlite_file(destination):
    """Stage a single SQLite file and publish committed snapshots on local scratch."""
    import sqlite3
    from segmenteer.benchmark.locking import _exclusive_lock

    if destination == ':memory:':
        yield destination, lambda connection: None
        return
    destination = Path(destination).resolve()
    scratch = os.environ.get('SEGMENTEER_SQLITE_SCRATCH')
    lock = destination.parent / f'.{destination.name}.lock'
    with _exclusive_lock(lock, blocking=False, description=f'evaluation {destination.name}'):
        if not scratch:
            yield destination, lambda connection: None
            return
        root = Path(scratch).expanduser().resolve()
        if not root.is_dir():
            raise ValueError(f'SQLite scratch directory does not exist: {root}')
        with tempfile.TemporaryDirectory(prefix='segmenteer-eval-', dir=root) as tmp:
            local = Path(tmp) / 'metrics.sqlite3'
            snapshot = Path(tmp) / 'snapshot.sqlite3'
            if destination.exists():
                if any(Path(str(destination)+suffix).exists() for suffix in ('-wal', '-journal')):
                    raise RuntimeError('Recover the existing evaluation database before staging')
                shutil.copyfile(destination, local)
            last = time.monotonic()
            count = 0

            def publish_file(source):
                _atomic_snapshot(source, destination, prefix='.evaluation-snapshot-')

            def publish(connection):
                nonlocal last, count
                count += 1
                if count < CHECKPOINT_ATTEMPTS and time.monotonic() - last < CHECKPOINT_SECONDS:
                    return
                if connection.in_transaction:
                    raise RuntimeError('Cannot publish uncommitted evaluation records')
                with closing(sqlite3.connect(snapshot)) as backup:
                    connection.backup(backup)
                publish_file(snapshot)
                count = 0
                last = time.monotonic()

            try:
                yield local, publish
            finally:
                if local.exists() and not any(Path(str(local)+suffix).exists() for suffix in ('-journal', '-wal', '-shm')):
                    publish_file(local)
