from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator
from segmenteer.io.hpc_store import db_path
from segmenteer.io.mask_store import method_directories, read_configuration, stored_paths
from segmenteer.io.predictions import read_prediction

PREDICTIONS_DIR = "predictions"


@dataclass(frozen=True)
class CompletedArtifact:
    run_id: str
    image_stem: str
    method_dir: Path
    prediction_path: Path
    config: dict
    geojson: dict


def iter_completed_artifacts(output_dir: Path | str) -> Iterator[CompletedArtifact]:
    root = Path(output_dir)
    if not root.is_dir():
        return
    for method_dir in method_directories(root):
        config = read_configuration(method_dir) or {}
        paths = stored_paths(method_dir) if db_path(method_dir).is_file() else []
        paths.extend((method_dir / PREDICTIONS_DIR).glob("*.geojson"))
        for path in sorted(paths, key=lambda item: item.name.casefold()):
            try:
                geojson = read_prediction(path)
            except (OSError, UnicodeDecodeError, ValueError, TypeError):
                continue
            yield CompletedArtifact(method_dir.name, path.stem, method_dir, path, config, geojson)
