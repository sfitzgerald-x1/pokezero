"""Command line: ``init`` creates the state folders; ``run`` starts the reconcile loop."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import posixpath
import re
import secrets
import time
from pathlib import Path

from .kube import KubeClient
from .manager import PASS_SECONDS, Manager
from .spec import CEILING, DNS_LABEL, DNS_SUBDOMAIN, Caps, Policy, byte_count, fold, milli_cpu
from .state import read_limited


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog='job_manager', description='Keep declared runs alive until they finish.')
    commands = parser.add_subparsers(dest='command', required=True)
    init = commands.add_parser('init', help='create the state folders (idempotent)')
    init.add_argument('--state', required=True)
    run = commands.add_parser('run', help='run the reconcile loop')
    run.add_argument('--name', required=True, help='instance name: Lease name and Job pool prefix')
    run.add_argument('--state', required=True, help='writable state directory')
    run.add_argument('--data', required=True, help='read-only mount of the shared volume root')
    run.add_argument('--data-claim', help='the shared volume claim managed pods may mount')
    run.add_argument('--data-hostpath', help='the shared volume host path managed pods may mount')
    run.add_argument('--state-subpath', required=True,
                     help='the state directory as a path relative to the shared-volume root (spec paths may not use it)')
    run.add_argument('--deny-list-sha256', required=True, help='sha256 of the deny-list file; refuse to start otherwise')
    run.add_argument('--max-pods', type=int, required=True)
    run.add_argument('--max-cpu', required=True)
    run.add_argument('--max-memory', required=True)
    run.add_argument('--max-gpus', type=int, default=0)
    run.add_argument('--namespace')
    run.add_argument('--interval', type=float, default=PASS_SECONDS)
    run.add_argument('--once', action='store_true', help='run a single pass and exit')
    return parser


def build_policy(args) -> Policy:
    if not isinstance(args.name, str) or not DNS_LABEL.fullmatch(args.name) or len(args.name) > 40:
        raise SystemExit('--name must be a short DNS label')
    try:
        caps = Caps(args.max_pods, milli_cpu(args.max_cpu), byte_count(args.max_memory), args.max_gpus)
    except ValueError as error:
        raise SystemExit(f'invalid cap: {error}') from None
    over = caps.exceeds(CEILING)
    if over:
        raise SystemExit(f'caps exceed the compiled-in ceiling in {over}; refusing to start')
    if caps.pods < 1 or caps.mcpu <= 0 or caps.memory <= 0 or caps.gpus < 0:
        raise SystemExit('caps must be positive')
    if (args.data_claim is None) == (args.data_hostpath is None):
        raise SystemExit('give exactly one of --data-claim or --data-hostpath')
    if args.data_claim is not None and not DNS_SUBDOMAIN.fullmatch(args.data_claim):
        raise SystemExit('--data-claim must be a claim name')
    if args.data_hostpath is not None:
        root = args.data_hostpath
        if not root.startswith('/') or root.startswith('//') or posixpath.normpath(root) != root or root == '/':
            raise SystemExit('--data-hostpath must be an absolute, normalised path other than /')
    sub = args.state_subpath
    if not sub or sub.startswith('/') or posixpath.normpath(sub) != sub or sub.split('/')[0] == '..' or sub == '.':
        raise SystemExit('--state-subpath must be a normalised relative path')
    try:
        data = read_limited(Path(args.state) / 'deny-words.txt', 64 * 1024)
    except (OSError, ValueError):
        raise SystemExit('the deny-list file is missing or unreadable; refusing to start') from None
    if not re.fullmatch(r'[0-9a-f]{64}', args.deny_list_sha256 or '') or hashlib.sha256(data).hexdigest() != args.deny_list_sha256:
        raise SystemExit('the deny-list file does not match --deny-list-sha256; refusing to start')
    try:
        words = tuple(sorted({fold(w.strip()) for w in data.decode('utf-8').splitlines() if w.strip()}))
    except UnicodeDecodeError:
        raise SystemExit('the deny-list file is not UTF-8; refusing to start') from None
    if not words:
        raise SystemExit('the deny-list file is empty; refusing to start')
    return Policy(name=args.name, caps=caps, deny_words=words, data_claim=args.data_claim,
                  data_hostpath=args.data_hostpath, state_subpath=sub)


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == 'init':
        for sub in ('inbox', 'control', 'specs', 'refused'):
            (Path(args.state) / sub).mkdir(parents=True, exist_ok=True)
        print(json.dumps({'event': 'INITIALIZED'}))
        return 0
    policy = build_policy(args)
    client = KubeClient.in_cluster(args.namespace)
    holder = f'{os.environ.get("HOSTNAME", "manager")[:40]}-{secrets.token_hex(4)}'
    manager = Manager(client, policy, Path(args.state), Path(args.data), holder=holder)
    while True:
        try:
            manager.run_once()
        except Exception as error:   # the next pass starts again from the Lease and the API
            manager.echo(json.dumps({'event': 'PASS_ERROR', 'error': type(error).__name__}))
        if args.once:
            return 0
        time.sleep(args.interval)
