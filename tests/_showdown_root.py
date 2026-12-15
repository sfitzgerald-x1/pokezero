"""One place tests resolve the pokemon-showdown checkout.

Before this existed, ~23 tracked test files each wrote

    os.environ.get("POKEZERO_SHOWDOWN_ROOT", "/Users/<maintainer>/...")

which put a username and a local filesystem layout into a PUBLIC repo, and gave every other
contributor a default that cannot exist — so the tests silently skipped, or failed with a
confusing missing-file error, depending on how each file happened to guard.

Resolution order lives in :func:`pokezero.local_showdown.default_showdown_root` so the library
and the tests cannot drift: ``POKEZERO_SHOWDOWN_ROOT`` first, then conventional locations
expressed via ``Path.home()`` and the repo root, none of which name a user.

Use :func:`showdown_root` for the path and :func:`requires_showdown` to skip a test that needs a
real checkout. Prefer the skip decorator over an ad-hoc ``os.path.exists`` check: it reports WHY
the test did not run, which the silent-skip behaviour this module replaces did not.
"""

from __future__ import annotations

import contextlib
import os
from pathlib import Path
import tempfile
from typing import Iterator
import unittest

from pokezero.local_showdown import default_showdown_root

ENGINE_SHOWDOWN_ROOT_ENV = "POKEZERO_ENGINE_SHOWDOWN_ROOT"
APRIL_SHOWDOWN_REVISION = "f76228a1354b5d0f307ca2d16101294ad3a2308b"
DECEMBER_SHOWDOWN_REVISION = "24c80eefdadc02bbcac1d3a3e69c9f89dad244f7"

__all__ = [
    "APRIL_SHOWDOWN_REVISION",
    "DECEMBER_SHOWDOWN_REVISION",
    "ENGINE_SHOWDOWN_ROOT_ENV",
    "engine_showdown_root",
    "engine_showdown_root_str",
    "revision_showdown_root",
    "showdown_root",
    "showdown_root_str",
    "has_showdown",
    "requires_showdown",
]


@contextlib.contextmanager
def revision_showdown_root(revision: str = APRIL_SHOWDOWN_REVISION) -> Iterator[Path]:
    """A runtime temporary Showdown root whose ``.git/HEAD`` names ``revision``.

    For tests that construct ``LocalShowdownEnv`` or run a controlled Foul Play game
    without a real Showdown checkout. Never writes into any committed fixture tree.
    """
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        git_dir = root / ".git"
        git_dir.mkdir()
        (git_dir / "HEAD").write_text(f"{revision}\n", encoding="utf-8")
        yield root


def engine_showdown_root() -> Path:
    """Built December (24c80eef) Showdown checkout for engine-mechanics-vs-target tests.

    Fails closed (never skips) when ``POKEZERO_ENGINE_SHOWDOWN_ROOT`` is unset or does not
    point to a built Showdown checkout.
    """
    raw = os.environ.get(ENGINE_SHOWDOWN_ROOT_ENV, "").strip()
    if not raw:
        raise RuntimeError(
            f"{ENGINE_SHOWDOWN_ROOT_ENV} must be set to a built December (24c80eef) Showdown checkout"
        )
    root = Path(raw).expanduser().resolve()
    if not (root / "data").is_dir() or not (root / "dist" / "sim" / "dex.js").is_file():
        raise RuntimeError(
            f"{ENGINE_SHOWDOWN_ROOT_ENV}={root} is not a built Showdown checkout "
            "(missing data/ or dist/sim/dex.js)"
        )
    return root


def engine_showdown_root_str() -> str:
    """:func:`engine_showdown_root` as ``str``."""
    return str(engine_showdown_root())


def showdown_root() -> Path:
    """The checkout to test against. Never a user-specific literal."""
    return default_showdown_root()


def showdown_root_str() -> str:
    """:func:`showdown_root` as ``str``, for the many APIs that take a string path."""
    return str(showdown_root())


def has_showdown() -> bool:
    """Whether the resolved root actually looks like a Showdown checkout.

    Checks ``data/`` rather than the directory itself, because an empty or partial directory at
    a conventional location is the case that produces a confusing failure deep inside a loader
    rather than an honest skip.
    """
    return (showdown_root() / "data").is_dir()


def requires_showdown(reason: str = "needs a pokemon-showdown checkout"):
    """Skip decorator that names the resolved path, so a skip is diagnosable.

    A bare ``skipUnless(...)`` tells you a test did not run; it does not tell you WHERE it
    looked, which is the only thing you need to know to fix it.
    """
    return unittest.skipUnless(
        has_showdown(),
        f"{reason} (looked in {showdown_root()}; set POKEZERO_SHOWDOWN_ROOT to override)",
    )
