"""Runs inside the container, as its first process. Never imported.

Reads a job as JSON from stdin, runs its code, and writes the outcome as JSON to
stdout. The code can't stop this process, as the first process of a container
ignores signals from the others. It could still forge the outcome, so the other
side trusts nothing in it.
"""

import base64
import json
import os
import signal
import subprocess
import sys
import threading
import time

FOLDER = "/tmp/work"
MAIN = "code_to_run.py"


class Output:
    """Keeps the start and the end of what is printed."""

    def __init__(self, limit):
        self.half = limit // 2
        self.start = bytearray()
        self.end = bytearray()
        self.left_out = 0

    def read(self, pipe):
        while True:
            data = pipe.read1(65536)
            if not data:
                return
            room = self.half - len(self.start)
            self.start += data[:room]
            self.end += data[room:]
            extra = len(self.end) - self.half
            if extra > 0:
                del self.end[:extra]
                self.left_out += extra

    def text(self):
        middle = f"\n[{self.left_out} bytes left out]\n".encode() if self.left_out else b""
        return (bytes(self.start) + middle + bytes(self.end)).decode(errors="replace")


def stop_everything_else():
    for _ in range(20):  # more than once, as processes may be starting others
        try:
            os.kill(-1, signal.SIGKILL)
        except ProcessLookupError:
            return
        try:
            while os.waitpid(-1, os.WNOHANG)[0]:
                pass
        except ChildProcessError:
            return
        time.sleep(0.01)


def ran_out_of_memory():
    for path in ("/sys/fs/cgroup/memory.events", "/sys/fs/cgroup/memory/memory.oom_control"):
        try:
            with open(path) as file:
                for line in file:
                    name, _, count = line.partition(" ")
                    if name == "oom_kill" and int(count):
                        return True
        except (OSError, ValueError):
            pass
    return False


def collect(given, max_bytes, max_files):
    """The files that are new or have changed."""
    files, skipped, total = {}, [], 0
    for parent, folders, names in os.walk(FOLDER):
        folders.sort()
        for name in sorted(names):
            path = os.path.join(parent, name)
            shown = os.path.relpath(path, FOLDER)
            if shown == MAIN or os.path.islink(path) or not os.path.isfile(path):
                continue
            size = os.path.getsize(path)
            data = None
            if size <= max_bytes:
                with open(path, "rb") as file:
                    data = base64.b64encode(file.read(max_bytes)).decode()
                if given.get(shown) == data:
                    continue
            if data is None or total + size > max_bytes or len(files) == max_files:
                if len(skipped) < max_files:
                    skipped.append(shown)
                continue
            total += size
            files[shown] = data
    return files, skipped


def main():
    job = json.load(sys.stdin)
    os.mkdir(FOLDER)
    for name, data in job["files"].items():
        path = os.path.join(FOLDER, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as file:
            file.write(base64.b64decode(data))
    with open(os.path.join(FOLDER, MAIN), "w", encoding="utf-8") as file:
        file.write(job["code"])

    print(flush=True)  # says that the time starts now
    child = subprocess.Popen(
        [sys.executable, MAIN],
        cwd=FOLDER,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    output = Output(job["max_output"])
    reader = threading.Thread(target=output.read, args=(child.stdout,), daemon=True)
    reader.start()
    stopped = None
    try:
        exit_code = child.wait(job["timeout"])
    except subprocess.TimeoutExpired:
        exit_code, stopped = None, "time"
    stop_everything_else()  # also what the code left running
    reader.join(5)
    if exit_code and ran_out_of_memory():
        exit_code, stopped = None, "memory"
    files, skipped = collect(job["files"], job["max_bytes"], job["max_files"])
    json.dump(
        {
            "output": output.text(),
            "exit_code": exit_code,
            "stopped": stopped,
            "files": files,
            "skipped": skipped,
        },
        sys.stdout,
    )


# Anywhere else, stop_everything_else() would do real damage.
if __name__ == "__main__" and os.getpid() == 1 and os.path.exists("/.dockerenv"):
    main()
else:
    sys.exit("this only runs inside a container")
