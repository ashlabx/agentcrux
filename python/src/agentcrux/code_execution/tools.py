"""Lets a model run code."""

import threading
from collections.abc import Iterable
from pathlib import Path

from ..errors import ConfigError
from ..tools import FunctionTool
from .base import CodeExecutionProvider, CodeResult


def code_tools(
    code: CodeExecutionProvider,
    *,
    files: Iterable[str | Path] = (),
    save_to: str | Path | None = None,
    needs_approval: bool | None = None,
) -> list[FunctionTool]:
    """A tool to run Python, for run_tools().

    files           files the code can read. It gets copies, so it can't change
                    yours. What it prints is sent to the model
    save_to         a folder for files the code makes, such as charts. Without
                    it, they are thrown away. It never replaces files that were
                    there before
    needs_approval  whether a person must agree to each run. By default, only if
                    the code can use the internet
    """
    if isinstance(files, str):
        raise ConfigError("`files` must be a list of paths")
    given: dict[str, Path] = {}
    for path in map(Path, files):
        path = path.expanduser()
        if not path.is_file():
            raise ConfigError(f"{path} isn't a file")
        if path.name in given:
            raise ConfigError(f"two files are named {path.name!r}")
        given[path.name] = path
    folder = None if save_to is None else Path(save_to).expanduser()
    saved: dict[str, Path] = {}
    lock = threading.Lock()  # so that two runs don't choose the same name

    async def run_python(code_to_run: str) -> str:
        contents = {name: path.read_bytes() for name, path in given.items()}
        result = await code.arun(code_to_run, files=contents)
        names = {}
        if folder is not None:
            with lock:
                names = {
                    name: _save(folder, name, data, saved) for name, data in result.files.items()
                }
        return _describe(result, names)

    description = [
        "Run a Python program and get what it prints. Use it to calculate, and to read or "
        "transform data. Print everything you want to see. Every run starts afresh: variables "
        "and files from earlier runs are gone.",
        "It can use the internet." if code.network else "It can't use the internet.",
    ]
    if given:
        description.append(f"These files are in the current folder: {', '.join(sorted(given))}.")
    if folder is not None:
        description.append("Files written to the current folder are saved for the user.")
    tool = FunctionTool(
        run_python,
        description=" ".join(description),
        needs_approval=code.network if needs_approval is None else needs_approval,
    )
    tool.has_time_limit = False  # the provider has one, and stops the code
    return [tool]


def _save(folder: Path, name: str, data: bytes, saved: dict[str, Path]) -> str:
    """Save a file, and say what it is called now."""
    wanted = folder / name
    path, number = saved.get(name, wanted), 1
    while name not in saved and path.exists():
        number += 1
        path = wanted.with_name(f"{wanted.stem} ({number}){wanted.suffix}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    saved[name] = path
    return path.relative_to(folder).as_posix()


def _describe(result: CodeResult, names: dict[str, str]) -> str:
    notes = []
    if result.stopped:
        what = {"time": "it took too long", "memory": "it used too much memory"}[result.stopped]
        notes.append(f"[Stopped: {what}.]")
    elif not result.ok:
        notes.append(f"[Failed with exit code {result.exit_code}.]")
    if names:
        notes.append(f"[Saved for the user: {', '.join(names.values())}.]")
    if names and result.skipped_files:
        notes.append(f"[Not saved: {', '.join(result.skipped_files)}.]")
    if not result.output.strip() and not notes:
        notes.append("[It printed nothing.]")
    return "\n".join(filter(None, [result.output.rstrip("\n"), *notes]))
