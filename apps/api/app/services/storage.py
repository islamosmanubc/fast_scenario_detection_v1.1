from __future__ import annotations

import shutil
from pathlib import Path

from fastapi import UploadFile

from app.config import get_settings


def _repo_root() -> Path:
    # apps/api/app/services/storage.py -> repo root
    return Path(__file__).resolve().parents[4]


class LocalObjectStorage:
    def __init__(self, root_dir: str):
        configured_root = Path(root_dir)
        self.root = configured_root if configured_root.is_absolute() else (_repo_root() / configured_root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def video_path_for(self, video_id: str, source_filename: str) -> Path:
        suffix = Path(source_filename).suffix or ".mp4"
        return self.root / "videos" / f"{video_id}{suffix}"

    def json_path_for(self, video_id: str) -> Path:
        return self.root / "review_imports" / f"{video_id}.json"

    def save_bytes(self, content: bytes, target: Path) -> Path:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        return target

    def save_upload(self, upload: UploadFile, video_id: str) -> Path:
        target = self.video_path_for(video_id=video_id, source_filename=upload.filename or "upload.mp4")
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as out:
            shutil.copyfileobj(upload.file, out)
        return target

    def save_review_json_upload(self, upload: UploadFile, video_id: str) -> Path:
        target = self.json_path_for(video_id=video_id)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as out:
            shutil.copyfileobj(upload.file, out)
        return target

    def resolve(self, storage_path: str) -> Path:
        path = Path(storage_path)
        if path.is_absolute():
            return path
        candidates = [
            (_repo_root() / path).resolve(),
            (_repo_root() / "apps" / "api" / path).resolve(),
        ]
        for candidate in candidates:
            if candidate.exists():
                return candidate
        return candidates[0]


def get_object_storage() -> LocalObjectStorage:
    settings = get_settings()
    return LocalObjectStorage(root_dir=settings.OBJECT_STORAGE_ROOT_DIR)
