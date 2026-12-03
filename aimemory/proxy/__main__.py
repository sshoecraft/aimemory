"""CLI for the memory proxy and service.

    aimemory-proxy --upstream http://localhost:8000
    # then point a client at http://<this-host>:8080/i/<identity>/v1
"""

import argparse
import ipaddress
import os
import sys

from .. import __version__
from ..config import Config
from ..producers import OutcomeRules
from ..rankers import PROFILES
from .identity import Identities, normalize
from .server import PACKAGE, UPSTREAM_TIMEOUT, Proxy, load_identity_keys, serve

DEFAULT_DIR = os.path.expanduser("~/.aimemory")


def loopback(host):
    """True when listening on `host` keeps the port to this machine."""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def refuse_open(args):
    """Why the proxy must not start as asked, or "". Listening beyond this
    machine with no key lets anyone who reaches the port read every
    identity's memories, plant memories in any identity, and spend the
    upstream credential."""
    if loopback(args.host) or args.api_key or args.identity_keys or args.open:
        return ""
    return (f"refusing to listen on {args.host} without a key: anyone who can reach "
            "the port could read and write every identity's memory. Pass --api-key or "
            "--identity-keys, --host 127.0.0.1 to keep it on this machine, or --open "
            "on a network you trust.")


def build_extractor(config, upstream):
    """The extractor client, unless it would send requests to the upstream.

    An extractor on the same server as the app's model competes for its cache
    -- on vLLM with prefix caching, any extra request evicts KV blocks the
    app's conversations were using. That is the one thing aimemory must never
    do to the model it fronts, so the proxy refuses such an extractor outright:
    at startup, and on every later connection (a daemon down at startup is
    checked when it is first reached). A refusal at startup also turns
    `use_extractor` off, so no handle discovers the daemon again unchecked.
    """
    if not config.use_extractor:
        return None
    from ..extractor.client import ExtractorClient, SameServer

    client = ExtractorClient.discover(config)
    if client is None:
        return None
    client.avoid = upstream
    try:
        client.connection()
    except SameServer as error:
        print(f"[aimemory] REFUSING the extractor: {error}", flush=True)
        config.use_extractor = False
        return None
    except Exception as error:
        print(f"[aimemory] extractor at {client.path} not used yet: {error}", flush=True)
    return client


def build(args):
    config = Config()
    if args.relevance_floor is not None:
        config.relevance_floor = args.relevance_floor
    if args.pinned_budget is not None:
        config.pinned_budget = args.pinned_budget
    if args.no_extractor:
        config.use_extractor = False

    rules = OutcomeRules.load(args.outcome_rules) if args.outcome_rules else None
    extractor = build_extractor(config, args.upstream)
    identities = Identities(args.memory_dir, config, profile=args.profile,
                            with_embedder=not args.no_embedder, outcome_rules=rules,
                            extractor=extractor)
    if args.wipe:
        name = normalize(args.identity)
        store = identities.store(name)
        before = len(store.all_live(name))
        store.wipe(name, events=True)
        print(f"[aimemory] wiped {name}: {before} live memories", flush=True)

    keys = load_identity_keys(args.identity_keys) if args.identity_keys else None
    return Proxy(identities, config, upstream=args.upstream, identity=args.identity,
                 api_key=args.api_key, upstream_key=args.upstream_key,
                 token_budget=args.token_budget, per_read_max=args.max_memories,
                 pinned_budget=config.pinned_budget, inject=not args.no_inject,
                 capture=not args.no_capture, verbose=args.verbose, dump=args.dump,
                 trace=args.trace, identity_keys=keys, upstream_timeout=args.upstream_timeout)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="aimemory-proxy",
        description="Memory-injecting proxy and memory service for OpenAI/Anthropic "
                    "endpoints. Identity per request: /i/<identity>/... in the URL, "
                    "the X-AIMemory-Identity header, or --identity.")
    parser.add_argument("--version", action="version",
                        version=f"aimemory {__version__} from {PACKAGE}")
    parser.add_argument("--identity", default="default",
                        help="identity for requests that name none (default: default)")
    parser.add_argument("--memory-dir", default=DEFAULT_DIR,
                        help=f"where identity databases live (default: {DEFAULT_DIR})")
    parser.add_argument("--upstream", required=True,
                        help="base URL of the real endpoint, e.g. http://localhost:8000")
    parser.add_argument("--host", default="0.0.0.0",
                        help="address to listen on (default: every interface, which "
                             "needs --api-key or --identity-keys; 127.0.0.1 keeps it to "
                             "this machine)")
    parser.add_argument("--open", action="store_true",
                        help="listen beyond this machine with no key (a trusted network "
                             "only: anyone who reaches the port can use every identity)")
    parser.add_argument("--upstream-timeout", type=float, default=UPSTREAM_TIMEOUT,
                        help="seconds without a byte from the upstream before a request "
                             f"fails (default {UPSTREAM_TIMEOUT:.0f})")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--api-key", default=os.environ.get("AIMEM_PROXY_KEY", ""),
                        help="require this key on inbound requests (default: none)")
    parser.add_argument("--identity-keys", default="",
                        help="JSON file {api_key: [identities] | \"*\"}; every request "
                             "must present a key allowed for its identity")
    parser.add_argument("--upstream-key", default=os.environ.get("AIMEM_UPSTREAM_KEY", ""),
                        help="credential for the upstream; default is to relay the client's")
    parser.add_argument("--profile", default="hybrid", choices=sorted(PROFILES))
    parser.add_argument("--token-budget", type=int, default=1200)
    parser.add_argument("--max-memories", type=int, default=8)
    parser.add_argument("--pinned-budget", type=int, default=None)
    parser.add_argument("--relevance-floor", type=float, default=None)
    parser.add_argument("--outcome-rules", default="",
                        help="module:NAME of an OutcomeRules (or dict) classifying tool "
                             "results into success/failure")
    parser.add_argument("--max-connections", type=int, default=64)
    parser.add_argument("--no-inject", action="store_true")
    parser.add_argument("--no-capture", action="store_true",
                        help="do not capture user turns or tool results")
    parser.add_argument("--no-embedder", action="store_true")
    parser.add_argument("--no-extractor", action="store_true",
                        help="ignore any extractor daemon; store plain chunks")
    parser.add_argument("--verbose", "-v", action="store_true")
    parser.add_argument("--dump", action="store_true")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--wipe", action="store_true",
                        help="delete --identity's memories, events and learning record "
                             "before serving")
    args = parser.parse_args(argv)

    why = refuse_open(args)
    if why:
        print(f"[aimemory] {why}", file=sys.stderr)
        return 2
    proxy = build(args)
    try:
        serve(proxy, host=args.host, port=args.port, max_connections=args.max_connections)
    except OSError as error:
        print(f"[aimemory] cannot bind {args.host}:{args.port}: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
