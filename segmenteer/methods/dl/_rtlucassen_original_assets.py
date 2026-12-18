"""Pinned, offline-ready assets for the direct SlideSegmenter integration."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile

from segmenteer.external_assets import _file_lock, require_network, sha256
from segmenteer.model_cache import get_method_model_dir

REPO_ID = "RTLucassen/slidesegmenter"
MODEL_FOLDER = "2025-10-18"
REVISION = "b61bb68555fcf2f8ad9e5f7dc11e4d1aa427878a"
WEIGHTS_SHA256 = "0486b444a7563eb2d52b1120e13d1666fa301705a65ef352cd41c0cb4cfae081"
WEIGHTS = "model_state_dict.pth"
SETTINGS = "settings.json"
MANIFEST = "segmenteer-asset-manifest.json"


def cache_root() -> Path:
    return get_method_model_dir("rtlucassen-original")


def verify_assets(root: Path) -> dict:
    """Reject absent, incomplete or changed assets before upstream loading."""
    folder = root / MODEL_FOLDER
    for name in (WEIGHTS, SETTINGS, MANIFEST):
        if not (folder / name).is_file():
            raise FileNotFoundError(
                f"Missing {folder / name}. Prepare assets with: "
                "python -m segmenteer.methods.dl._rtlucassen_original_assets"
            )
    manifest = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))
    if (manifest.get("repo_id"), manifest.get("revision"), manifest.get("model_folder")) != (
        REPO_ID, REVISION, MODEL_FOLDER
    ):
        raise ValueError("SlideSegmenter asset manifest does not match the pinned release")
    files = manifest.get("sha256", {})
    if files.get(WEIGHTS) != WEIGHTS_SHA256 or sha256(folder / WEIGHTS) != WEIGHTS_SHA256:
        raise ValueError("SlideSegmenter checkpoint SHA-256 mismatch")
    if files.get(SETTINGS) != sha256(folder / SETTINGS):
        raise ValueError("SlideSegmenter settings SHA-256 mismatch")
    return manifest


def prepare_assets() -> Path:
    """Explicit online provisioning; inference never calls this function."""
    root = cache_root()
    folder = root / MODEL_FOLDER
    with _file_lock(root / ".prepare.lock"):
        if folder.exists():
            # Never silently replace an existing release or repair it in place.
            verify_assets(root)
            return folder
        require_network("Pinned SlideSegmenter model assets", pinned=True)
        from huggingface_hub import hf_hub_download

        with tempfile.TemporaryDirectory(prefix=".slidesegmenter-", dir=root) as tmp:
            stage = Path(tmp) / MODEL_FOLDER
            stage.mkdir()
            for name in (WEIGHTS, SETTINGS):
                downloaded = hf_hub_download(
                    repo_id=REPO_ID,
                    revision=REVISION,
                    subfolder=MODEL_FOLDER,
                    filename=name,
                )
                shutil.copyfile(downloaded, stage / name)
            if sha256(stage / WEIGHTS) != WEIGHTS_SHA256:
                raise ValueError("Downloaded SlideSegmenter checkpoint SHA-256 mismatch")
            manifest = {
                "repo_id": REPO_ID,
                "revision": REVISION,
                "model_folder": MODEL_FOLDER,
                "sha256": {name: sha256(stage / name) for name in (WEIGHTS, SETTINGS)},
            }
            (stage / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            verify_assets(Path(tmp))
            stage.rename(folder)
        return folder


if __name__ == "__main__":
    print(f"Verified SlideSegmenter assets: {prepare_assets()}")
