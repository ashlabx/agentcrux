"""The agentcrux-console command."""

import argparse
import sys
import webbrowser

from agentcrux import AgentCruxError

from .console import Console
from .server import PORT, ConsoleServer
from .store import Store
from .telemetry import Telemetry


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="agentcrux-console",
        description="See what your agents do, and answer their questions. "
        "Without a command, it starts the console.",
    )
    parser.add_argument("--home", default="~/.agentcrux", help="where the console keeps its file")
    parser.add_argument("--port", type=int, default=PORT, help=f"default {PORT}")
    parser.add_argument("--currency", default="$", help="of the prices in your configs")
    parser.add_argument("--keep-days", type=int, default=30, help="for traces; default 30")
    parser.add_argument("--no-browser", action="store_true", help="only print the address")
    commands = parser.add_subparsers(dest="command", title="commands")
    add = commands.add_parser("add", help="show a project in the console")
    add.add_argument("place", help="its folder, or the file or URL that DBOS uses")
    add.add_argument("--name", help="by default, the name of the folder")
    add.add_argument("--chats", help="the file with agents' messages, if not conversations.db")
    remove = commands.add_parser("remove", help="stop showing a project; its files stay")
    remove.add_argument("name")
    commands.add_parser("list", help="the projects that are shown")

    options = parser.parse_args(arguments)
    try:
        store = Store(options.home)
        if options.command == "add":
            project = store.add(options.place, options.name, options.chats)
            print(f"Added {project.name}")
        elif options.command == "remove":
            store.remove(options.name)
            print(f"Removed {options.name}")
        elif options.command == "list":
            for project in store.projects():
                print(f"{project.name}\t{project.place}")
        else:
            telemetry = Telemetry(options.home, keep_days=options.keep_days)
            _serve(
                store,
                telemetry,
                options.port,
                currency=options.currency,
                browser=not options.no_browser,
            )
    except AgentCruxError as exc:
        print(f"agentcrux-console: {exc}", file=sys.stderr)
        return 2
    return 0


def _serve(store: Store, telemetry: Telemetry, port: int, *, currency: str, browser: bool) -> None:
    console = Console(store, telemetry, currency=currency)
    try:
        server = ConsoleServer(console, port)
    except OSError as exc:
        raise AgentCruxError(
            f"can't use port {port}: {exc}. Is the console running already? "
            "If something else is, choose another with --port"
        ) from exc
    try:
        with server:
            print(f"Open {server.url}")
            print("Keep this address to yourself, as it lets you answer questions.")
            print("Press Ctrl-C to stop.", flush=True)
            if browser:
                webbrowser.open(server.url)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        console.close()
