"""Cluster coordinates for operational tooling, read only from the environment.

The public tree names no cluster, namespace, pod or shared-filesystem layout.
Deployment tooling exports these variables before running any command that
reaches a cluster; a missing variable fails before anything is submitted.

  POKEZERO_KUBE_CONTEXT    kubectl context (also passed to the job launcher)
  POKEZERO_KUBE_NAMESPACE  kubectl namespace
  POKEZERO_JOB_PREFIX      prefix the job launcher adds to Job names
  POKEZERO_STAGE_POD       pod that mounts the shared filesystem
  POKEZERO_STAGE_CONTAINER container in that pod
  POKEZERO_SHARED_OUT      campaign output root on the shared filesystem
  POKEZERO_EXPERIMENT_OUT  experiment evidence root on the shared filesystem
  POKEZERO_KUEUE_QUEUE     queue name for queued campaign Jobs

Device checks read one more, optional, variable:

  POKEZERO_EXPECTED_DEVICE_KIND  text the single visible GPU's device kind
                                 (JAX device_kind, Torch device name) must
                                 contain; unset accepts any single GPU
"""
from __future__ import annotations

import os
from pathlib import Path


def optional(name: str) -> str | None:
    """The variable's value, or None when it is unset or blank."""
    value = os.environ.get(name, '').strip()
    return value or None


def require(name: str) -> str:
    value = optional(name)
    if value is None:
        raise RuntimeError(f'{name} must be set by the deployment environment')
    return value


def root(name: str, *, required: bool = True) -> Path | None:
    """An absolute directory below '/' from the environment, or None when optional and unset."""
    value = require(name) if required else optional(name)
    if value is None:
        return None
    path = Path(value)
    if not path.is_absolute() or path == Path(path.anchor):
        raise RuntimeError(f'{name} must be an absolute path below the filesystem root')
    return path


def expected_device_kind() -> str | None:
    """POKEZERO_EXPECTED_DEVICE_KIND, or None when any single GPU is acceptable."""
    return optional('POKEZERO_EXPECTED_DEVICE_KIND')


def device_kind_matches(kind: str) -> bool:
    """True when no device kind is configured or `kind` contains the configured text."""
    expected = expected_device_kind()
    return expected is None or expected in kind


def kubectl(*, request_timeout: str | None = '25s') -> tuple[str, ...]:
    """kubectl bound to the configured context and namespace."""
    argv = ('kubectl', '--context', require('POKEZERO_KUBE_CONTEXT'),
            '-n', require('POKEZERO_KUBE_NAMESPACE'))
    return argv if request_timeout is None else (*argv, f'--request-timeout={request_timeout}')


def stage_exec(*, stdin: bool = False) -> tuple[str, ...]:
    """kubectl exec into the shared-filesystem pod, up to and including '--'."""
    return ('exec', *(('-i',) if stdin else ()), require('POKEZERO_STAGE_POD'),
            '-c', require('POKEZERO_STAGE_CONTAINER'), '--')


def job_name(name: str) -> str:
    return require('POKEZERO_JOB_PREFIX') + name


def shared_out() -> str:
    return require('POKEZERO_SHARED_OUT').rstrip('/')
