"""The code execution interface: run Python that a model wrote, away from this computer's files."""

import asyncio
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal


@dataclass(frozen=True)
class CodeResult:
    """What happened when some code was run."""

    output: str = ""
    """What it printed, errors included. The middle of a long output is left out."""
    exit_code: int | None = 0
    """0 if it ended well. None if it was stopped."""
    stopped: Literal["time", "memory"] | None = None
    """Which limit it went over, if any."""
    files: dict[str, bytes] = field(default_factory=dict)
    """The files it made or changed in its folder, by name."""
    skipped_files: list[str] = field(default_factory=list)
    """Files that were too large or too many to return, or have unusual names."""

    @property
    def ok(self) -> bool:
        return self.exit_code == 0


class CodeExecutionProvider(ABC):
    """Runs code. Every run starts afresh, and nothing is kept from earlier ones."""

    network: bool = False
    """Whether the code can use the internet."""

    @abstractmethod
    def run(self, code: str, *, files: Mapping[str, bytes] | None = None) -> CodeResult:
        """Run some Python. `files` are put in its current folder, by name.

        Code that fails isn't an error here: see the result. Raises SandboxError
        if it couldn't be run at all.
        """

    async def arun(self, code: str, *, files: Mapping[str, bytes] | None = None) -> CodeResult:
        return await asyncio.to_thread(self.run, code, files=files)
