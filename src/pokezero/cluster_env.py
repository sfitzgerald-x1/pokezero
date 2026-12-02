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
  POKEZERO_KUEUE_QUEUE     queue name for queued campaign Jobs
"""
from __future__ import annotations

import os


def require(name: str) -> str:
    value = os.environ.get(name, '').strip()
    if not value:
        raise RuntimeError(f'{name} must be set by the deployment environment')
    return value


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
