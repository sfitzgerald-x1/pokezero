"""Run a Node script that prints one JSON document, with long timeouts and bounded retries, and never fall back.

Showdown's built ``dist/`` is read from a shared filesystem; a cold read on a fresh node can take far longer than a
warm one. Anything derived from the output (resolved Dex metadata, the randbat source hash every artifact binds) must be
the real output or an error, never a substitute, so a timeout or a crash raises after the last attempt.
"""
from __future__ import annotations

import json
import subprocess
from typing import Any, Sequence

# The first attempt is the cold warm-up (it pays the shared-filesystem reads); the later ones are bounded retries.
NODE_TIMEOUTS_SECONDS = (180.0, 600.0, 900.0)


class NodeScriptError(RuntimeError):
    """A Node script failed on every attempt; no fallback output exists."""


def run_node_json(script: str, *args: str, what: str, timeouts: Sequence[float] = NODE_TIMEOUTS_SECONDS,
                  node: str = 'node') -> Any:
    """``json.loads`` of the script's stdout (``node -e script *args``). Each attempt has its own timeout; a timeout,
    a non-zero exit, a missing ``node`` or unparsable output is retried, and after the last attempt raises
    :class:`NodeScriptError` naming every failure.

    ``node`` is the executable to run: by default ``node`` from PATH; a declared route passes the absolute path of the
    Node executable it has verified, so that one executable is the one that runs."""
    if not timeouts:
        raise ValueError('at least one attempt required')
    if type(node) is not str or not node:
        raise ValueError(f'{what}: the Node executable is a non-empty str, not {type(node).__name__}')
    failures = []
    for attempt, timeout in enumerate(timeouts, 1):
        try:
            result = subprocess.run([node, "-e", script, *args], check=True, capture_output=True, text=True,
                                    timeout=timeout)
            return json.loads(result.stdout)
        except subprocess.TimeoutExpired:
            failures.append(f'attempt {attempt}: timed out after {timeout:g} s')
        except subprocess.CalledProcessError as error:
            failures.append(f'attempt {attempt}: exit {error.returncode}: {(error.stderr or "").strip()[-300:]}')
        except (OSError, ValueError) as error:
            failures.append(f'attempt {attempt}: {type(error).__name__}: {error}')
    raise NodeScriptError(f'{what}: Node failed on all {len(timeouts)} attempts; refusing to fall back '
                          f'(a substitute would change the outputs): ' + '; '.join(failures))
