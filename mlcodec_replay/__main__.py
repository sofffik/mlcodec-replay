"""Command-line access to Replay histories. Only the demo requires PyTorch.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0 (LICENSE.md).
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import sqlite3
import sys
from tempfile import TemporaryDirectory

from . import Replay, save_base


def _port(value):
    port = int(value)
    if not 0 <= port <= 65535:
        raise argparse.ArgumentTypeError("expected a port from 0 through 65535")
    return port


def _parser():
    parser = argparse.ArgumentParser(prog="mlcodec-replay", description="Inspect and recover training histories.")
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="train a small PyTorch model and export its dashboard")
    demo.set_defaults(verify=True)
    demo.add_argument("--advanced", action="store_true", help="inject a gradient failure and prune Bayesian trials")
    demo.add_argument("--level", choices=("balanced", "adaptive"), default="balanced",
                      help="adaptive creates a history requiring Replay 1.3 or newer")
    demo.add_argument("path", type=Path, help="new or empty history directory")
    dashboard = commands.add_parser("dashboard", help="export a standalone HTML dashboard")
    dashboard.add_argument("--verify", action="store_true", help="verify the recorded states before rendering")
    ui = commands.add_parser("ui", help="serve the interactive dashboard on localhost")
    ui.add_argument("--port", type=_port, default=0, help="local port (default: automatically assigned)")
    ui.add_argument("--open", action="store_true", help="open the private URL in a browser")
    verify = commands.add_parser("verify", help="report invalid steps as JSON and exit 1 if any fail")
    recover = commands.add_parser("recover", help="fork at the latest usable step if the tip is damaged")
    restore = commands.add_parser("restore", help="export weights and optimizer arrays as a NumPy archive")
    restore.add_argument("--step", type=int, required=True, help="recorded step number")
    commands.add_parser("storage", help="show disk usage and shared objects as JSON").add_argument("path", type=Path)
    commands.add_parser("events", help="show recorded guard events as JSON").add_argument("path", type=Path)
    compact = commands.add_parser("compact", help="copy a branch suffix into a separate history")
    compact.add_argument("--keep-last", type=int, help="number of states to keep, including the tip")
    compact.add_argument("--max-bytes", type=int, help="maximum bytes of index and model objects")
    for command in (dashboard, ui, verify, recover, restore, compact):
        command.add_argument("path", type=Path, help="existing history directory")
        command.add_argument("--branch", default="main", help="branch name (default: main)")
    for command in (demo, dashboard, restore, compact):
        command.add_argument("-o", "--output", type=Path, required=True,
                             help="new destination to create (existing files are never replaced)")
    return parser


def _export(output, state):
    # save_base replaces existing paths. Write in a private directory,
    # then publish exclusively even if another process created the target.
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".replay-") as directory:
        staged = Path(directory) / output.name
        save_base(staged, state)
        try:
            os.link(staged, output)
        except FileExistsError:
            raise
        except OSError:
            # Some cloud-mounted filesystems do not support hard links.
            with staged.open("rb") as src, output.open("xb") as dst:
                shutil.copyfileobj(src, dst)
    print(output)


def _execute(args):
    if hasattr(args, "output") and os.path.lexists(args.output):
        raise FileExistsError("output already exists: %s" % args.output)
    if args.command in ("demo", "dashboard"):
        if args.command == "demo":
            from . import studio_demo
            run = studio_demo.run(args.path, advanced=args.advanced, level=args.level)
        else:
            run = Replay.open(args.path, branch=args.branch)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        print(run.dashboard(args.output, verify=args.verify))
        return 0
    if args.command == "recover":
        run = Replay.resume(args.path, optimizer=None, branch=args.branch)
        print(json.dumps(run.recovery._asdict()))
        return 0

    run = Replay.open(args.path, branch=getattr(args, "branch", "main"))
    if args.command == "storage":
        print(json.dumps(run.storage()))
    elif args.command == "events":
        print(json.dumps(run.events()))
    elif args.command == "compact":
        copied = run.compact(args.output, keep_last=args.keep_last, max_bytes=args.max_bytes)
        print(json.dumps(dict(start=copied._start, step=copied.step, storage=copied.storage())))
    elif args.command == "ui":
        from ._server import serve
        serve(run, port=args.port, open_browser=args.open)
    elif args.command == "restore":
        _export(args.output, run.restore(args.step))
    elif args.command == "verify":
        report = run.verify()
        invalid = [entry for entry in report if not entry["valid"]]
        print(json.dumps(dict(branch=run.name, checked=len(report), valid=not invalid, invalid=invalid)))
        return int(bool(invalid))
    return 0


def main(argv=None):
    args = _parser().parse_args(argv)
    try:
        return _execute(args)
    except (OSError, ValueError, RuntimeError, ImportError, sqlite3.Error) as exc:
        if args.command == "verify":
            print(json.dumps(dict(branch=args.branch, checked=0, valid=False, invalid=[], error=str(exc))))
        else:
            print("mlcodec-replay: %s" % exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
