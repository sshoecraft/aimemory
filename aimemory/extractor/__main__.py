"""aimemory-extractor: run, fetch for, or inspect the extractor daemon.

    aimemory-extractor serve            start the daemon (refuses if one is running)
    aimemory-extractor fetch            download what [fetch] names, sha256-checked
    aimemory-extractor status           ask a running daemon what it is doing
    aimemory-extractor config           show the effective configuration
    aimemory-extractor try "text"       send one message and print the kept spans
    aimemory-extractor label ...        teacher labelling for training (see `train`)
"""

import argparse
import json
import os
import sys

from .. import __version__
from . import config as configuration


def cmd_serve(args):
    from .daemon import run

    config = configuration.load()
    return run(config)


def cmd_config(args):
    config = configuration.load()
    shown = json.loads(json.dumps(config))
    if shown.get("openai", {}).get("api_key"):
        shown["openai"]["api_key"] = "***"
    shown["socket_path"] = configuration.socket_path(config)
    print(json.dumps(shown, indent=2))
    return 0


def cmd_fetch(args):
    from .fetch import FetchError, fetch

    config = configuration.load()
    section = config["fetch"]
    repo = args.repo or section.get("repo")
    revision = args.revision or section.get("revision") or "main"
    files = dict(section.get("files") or {})
    for item in args.file or []:
        name, _, digest = item.partition("=")
        files[name] = digest
    try:
        directory = fetch(repo, revision, files)
    except FetchError as error:
        print(f"[aimemory-extractor] fetch failed: {error}", file=sys.stderr)
        return 1
    gguf = [name for name in files if name.endswith(".gguf")]
    print(f"[aimemory-extractor] files are in {directory}")
    if gguf:
        print(f"[aimemory-extractor] set [gguf] model = \"{os.path.join(directory, gguf[0])}\"")
    return 0


def client_for(args):
    from ..config import Config
    from .client import ExtractorClient

    config = Config()
    if args.socket:
        config.extractor_socket = args.socket
    config.allow_remote_extractor = True
    client = ExtractorClient.discover(config)
    if client is None:
        print("[aimemory-extractor] no daemon socket found", file=sys.stderr)
    return client


def cmd_status(args):
    client = client_for(args)
    if client is None:
        return 1
    try:
        print(json.dumps(client.status(), indent=2))
    except Exception as error:
        print(f"[aimemory-extractor] {client.path}: {error}", file=sys.stderr)
        return 1
    return 0


def cmd_try(args):
    client = client_for(args)
    if client is None:
        return 1
    spans = client.extract(args.text)
    if spans is None:
        print(f"[aimemory-extractor] no answer: {client.refused}", file=sys.stderr)
        return 1
    for start, end, label in spans:
        print(f"{label:<11} {args.text[start:end]}")
    if not spans:
        print("(nothing kept)")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="aimemory-extractor",
                                     description="aimemory's optional extractor daemon")
    parser.add_argument("--version", action="version", version=f"aimemory {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("serve", help="run the daemon").set_defaults(func=cmd_serve)
    sub.add_parser("config", help="show the effective configuration").set_defaults(
        func=cmd_config)

    fetch = sub.add_parser("fetch", help="download the configured model")
    fetch.add_argument("--repo", default="")
    fetch.add_argument("--revision", default="")
    fetch.add_argument("--file", action="append",
                       help="NAME=SHA256, adds to [fetch] files")
    fetch.set_defaults(func=cmd_fetch)

    for name, func, helptext in (("status", cmd_status, "query a running daemon"),
                                 ("try", cmd_try, "extract one message")):
        p = sub.add_parser(name, help=helptext)
        p.add_argument("--socket", default="")
        if name == "try":
            p.add_argument("text")
        p.set_defaults(func=func)

    from .train import register as register_training
    register_training(sub)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except configuration.ConfigError as error:
        print(f"[aimemory-extractor] configuration: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
