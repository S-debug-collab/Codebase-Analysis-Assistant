"""Content-hash manifest used to detect when the repo has actually changed,
so reindexing (locally, in CI, or via the watcher) can skip no-op runs and
CI only commits when the index really moved."""

import hashlib
import json
import os


def hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()


def manifest_path(index_dir: str) -> str:
    return os.path.join(index_dir, "manifest.json")


def load_manifest(index_dir: str) -> dict:
    path = manifest_path(index_dir)
    if os.path.exists(path):
        try:
            with open(path) as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def save_manifest(index_dir: str, manifest: dict) -> None:
    os.makedirs(index_dir, exist_ok=True)
    with open(manifest_path(index_dir), "w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)


def diff_documents(old_manifest: dict, documents) -> dict:
    """Compare current documents against the last persisted manifest.

    Returns a dict with added/modified/removed/unchanged file paths and the
    new manifest to persist after a successful (re)build.
    """
    new_manifest = {}
    added, modified, unchanged = [], [], []
    seen = set()

    for doc in documents:
        fp = doc.metadata["file_path"]
        h = hash_text(doc.text)
        new_manifest[fp] = h
        seen.add(fp)
        if fp not in old_manifest:
            added.append(fp)
        elif old_manifest[fp] != h:
            modified.append(fp)
        else:
            unchanged.append(fp)

    removed = [fp for fp in old_manifest if fp not in seen]

    return {
        "added": added,
        "modified": modified,
        "removed": removed,
        "unchanged": unchanged,
        "new_manifest": new_manifest,
        "has_changes": bool(added or modified or removed),
    }
