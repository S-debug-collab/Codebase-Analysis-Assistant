#!/usr/bin/env python
"""Local dev helper: watches REPO_PATH on disk and automatically triggers a
reindex whenever files change, so the index stays in sync without manually
re-running `python reindex.py`. This is the "automatic update whenever
repository changes are detected" behavior for local development; the
equivalent for a deployed/CI setting is .github/workflows/reindex.yml
(triggered on push, schedule, and manual dispatch).

Requires the `watchdog` package (listed in requirements.txt).

Usage:
    python watch_reindex.py
"""

import time

from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer

from src.config import REPO_PATH, INDEX_DIR

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from src.ingest import build_index

DEBOUNCE_SECONDS = 2.0  # wait for a burst of saves (e.g. a git checkout) to settle


class ReindexHandler(FileSystemEventHandler):
    def __init__(self):
        self.pending = False
        self.last_event_at = 0.0

    def on_any_event(self, event):
        if event.is_directory:
            return
        self.pending = True
        self.last_event_at = time.time()

    def due(self) -> bool:
        return self.pending and (time.time() - self.last_event_at) > DEBOUNCE_SECONDS

    def clear(self):
        self.pending = False


def main():
    handler = ReindexHandler()
    observer = Observer()
    observer.schedule(handler, REPO_PATH, recursive=True)
    observer.start()
    print(f"Watching '{REPO_PATH}' for changes -- Ctrl+C to stop.")

    try:
        while True:
            time.sleep(0.5)
            if handler.due():
                print("Change detected -> reindexing...")
                try:
                    build_index(repo_path=REPO_PATH, index_dir=INDEX_DIR)
                except SystemExit as e:
                    print(e)
                handler.clear()
    except KeyboardInterrupt:
        pass
    finally:
        observer.stop()
        observer.join()


if __name__ == "__main__":
    main()
