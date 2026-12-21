"""Inspect a stored inference configuration and its execution sessions."""
from __future__ import annotations

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from segmenteer.benchmark.provenance import read_sessions


def inspect_run(path, *, full=False):
    path = Path(path).expanduser().resolve()
    with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)) as con:
        con.row_factory = sqlite3.Row
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if 'attempts' not in tables:
            raise ValueError('Not a Segmenteer inference database')
        config = None
        if 'configuration' in tables:
            row = con.execute('SELECT payload FROM configuration WHERE id=1').fetchone()
            config = json.loads(row['payload']) if row else None
        elif (path.parent / 'config.yaml').is_file():
            import yaml
            config = yaml.safe_load((path.parent / 'config.yaml').read_text())
        sessions = read_sessions(con)
        if not full:
            for session in sessions:
                session.pop('dependencies', None)
                cohort = session.pop('cohort', [])
                session['cohort_size'] = len(cohort)
        counts = dict(con.execute('SELECT status,count(*) FROM attempts GROUP BY status').fetchall())
        predictions = con.execute('SELECT count(*) FROM predictions').fetchone()[0] if 'predictions' in tables else None
        return {'database': str(path), 'configuration': config, 'sessions': sessions,
                'attempt_counts': counts, 'stored_prediction_rows': predictions}


def main(argv=None):
    parser = argparse.ArgumentParser(prog='segmenteer inspect', description='Read inference provenance as JSON.')
    parser.add_argument('database', type=Path)
    parser.add_argument('--full', action='store_true', help='Include installed dependencies and ordered slide manifests')
    args = parser.parse_args(argv)
    try:
        print(json.dumps(inspect_run(args.database, full=args.full), indent=2, allow_nan=False))
    except (OSError, sqlite3.Error, ValueError) as exc:
        parser.error(str(exc))
