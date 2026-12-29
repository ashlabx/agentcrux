"""Looking through the folders of this computer for projects to add."""

import os
import sqlite3
import sys
from contextlib import closing
from itertools import islice
from pathlib import Path
from typing import Any

from agentcrux import ConfigError
from agentcrux.dbos import OFFER

_ENDINGS = (".db", ".sqlite", ".sqlite3")
_MOST = 2000
"""Files looked at in one folder, so that a huge one doesn't hold up the page."""
_PRIVATE = {"Desktop", "Documents", "Downloads", "Library", "Movies", "Music", "Pictures"}
"""macOS asks the user before a program may look into these. So only do it if they open one."""


def runs_in(file: Path) -> int | None:
    """How many workflows are in this file, or None if DBOS doesn't use it.

    It only counts, and doesn't read what the workflows saved, as that could run code.
    """
    try:
        with file.open("rb") as start:
            if start.read(15) != b"SQLite format 3":
                return None
        with closing(sqlite3.connect(f"{file.as_uri()}?mode=ro", uri=True, timeout=1)) as db:
            row = db.execute(
                "SELECT count(*) FROM workflow_status WHERE name <> ?", (OFFER,)
            ).fetchone()
    except (OSError, sqlite3.Error):
        return None
    return int(row[0])


def look(place: str) -> dict[str, Any]:
    """The folders in a folder, and the files with workflows in it and one level below."""
    folder = Path(place).expanduser()
    if not folder.is_absolute():
        raise ConfigError(f"give the whole path of the folder, not {place}")
    folder = Path(os.path.abspath(folder))
    try:
        if folder.is_file():
            folder = folder.parent
        entries = sorted(_entries(folder), key=lambda entry: entry.name.lower())
    except OSError as exc:
        raise ConfigError(f"can't open {folder}: {exc.strerror}") from exc
    folders = []
    for entry in entries:
        if entry.name.startswith(".") or not _is_folder(entry):
            continue
        found = [] if _is_private(folder, entry.name) else _found(Path(entry.path))
        folders.append({"name": entry.name, "path": entry.path, "found": found})
    return {
        "path": str(folder),
        "up": str(folder.parent) if folder.parent != folder else "",
        "found": _found(folder),
        "folders": folders,
    }


def _entries(folder: Path) -> list[os.DirEntry[str]]:
    with os.scandir(folder) as entries:
        return list(islice(entries, _MOST))


def _found(folder: Path) -> list[dict[str, Any]]:
    try:
        names = sorted(e.name for e in _entries(folder) if e.name.lower().endswith(_ENDINGS))
    except OSError:  # it says why when it is opened
        return []
    files = [(folder / name, runs_in(folder / name)) for name in names]
    return [{"file": str(file), "runs": runs} for file, runs in files if runs is not None]


def _is_folder(entry: os.DirEntry[str]) -> bool:
    try:
        return entry.is_dir()
    except OSError:
        return False


def _is_private(folder: Path, name: str) -> bool:
    return sys.platform == "darwin" and folder == Path.home() and name in _PRIVATE
