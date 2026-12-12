"""The worker context a reply fit executes under: its source archive and effective numerics.

A fit names the complete source archive the launcher verified and extracted,
together with that archive's digest. Every regular file the archive declares
must equal the extracted tree byte for byte, and every imported module of the
project packages must be an archive member, so the Torch network, the
calculator layer and all their in-tree dependencies that actually execute are
exactly the archive's. There is no hand-maintained module allowlist.

The effective precision and deterministic backend settings are configured,
read back from the running process and asserted, rather than declared. An
accelerator fit must enter before CUDA initializes. The effective cuBLAS and
cuBLASLt workspace sizes, the preferred BLAS library and the attention
fast-path switch are read through the runtime's public APIs (refusing when a
read-back is unavailable), asserted and recorded. An inherited autocast
context is refused. The resulting context is recorded in the fit signature,
so a resume under a different worker context refuses.
"""
from __future__ import annotations

import hashlib
import io
import os
from pathlib import Path, PurePosixPath
import platform
import sys
import tarfile

from . import v5_reply_contract as c
from . import v5_reply_model as model_io

require = model_io.require
PACKAGES = ('gpu_engine', 'pokezero')
# Imported before the tree check so the executing network and calculator layer
# are covered even before the first forward pass imports them lazily.
NUMERICAL_MODULES = ('pokezero.v5_contract', 'pokezero.v5_model', 'pokezero.v5_calc_model',
                     'pokezero.checkpoint_self_moves', 'pokezero.posterior_law_flag', 'gpu_engine.v5_model',
                     'gpu_engine.v5_reply_model', 'gpu_engine.v5_reply_augmentation', 'gpu_engine.v5_reply_metrics',
                     'gpu_engine.v5_reply_contract', 'gpu_engine.v5_reply_data', 'gpu_engine.v5_reply_store',
                     'gpu_engine.v5_reply_calculator', 'gpu_engine.v5_reply_train', 'gpu_engine.v5_reply_worker')
CUBLAS_DETERMINISTIC = {':4096:8': 4096 * 1024 * 8, ':16:8': 16 * 1024 * 8}     # setting -> workspace bytes
CUBLAS_DEFAULT = ':4096:8'
# Environment overrides of the BLAS library or cuBLASLt workspace are not part of the registered context.
BLAS_ENVIRONMENT = ('TORCH_BLAS_PREFER_CUBLASLT', 'CUBLASLT_WORKSPACE_SIZE')
MAX_SOURCE_ARCHIVE = 512 * 1024 * 1024
MAX_SOURCE_MEMBERS = 100000


def tree_root():
    """The directory the running trainer package was imported from."""
    return Path(__file__).resolve().parents[1]


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def archive_members(raw):
    """{posix member path: sha256} for every regular file of a gzipped tar archive."""
    members = {}
    try:
        with tarfile.open(fileobj=io.BytesIO(raw), mode='r:gz') as archive:
            for info in archive:
                require(len(members) < MAX_SOURCE_MEMBERS, 'source archive member limit')
                path = PurePosixPath(info.name)
                require(info.name and not path.is_absolute() and '..' not in path.parts,
                        'source archive member path escapes its root')
                if info.isdir():
                    continue
                require(info.isreg(), 'source archive members must be regular files')
                name = path.as_posix()
                require(name not in members, 'duplicate source archive member')
                members[name] = _sha(archive.extractfile(info).read())
    except (tarfile.TarError, OSError, EOFError) as error:
        raise model_io.ReplyError('unreadable source archive') from error
    require(members, 'empty source archive')
    return members


class SourceArchive:
    """The verified source archive and the extracted tree the process imports from.

    Construction checks the archive digest, every member against the tree, and
    every already imported project module; ``verify_modules`` repeats the
    module check (hashing modules imported since) at each publication.
    """
    def __init__(self, archive, sha256):
        raw = c.pinned_bytes(archive, limit=MAX_SOURCE_ARCHIVE, expected=sha256)
        self.sha256 = sha256
        self.root = tree_root()
        self.members = archive_members(raw)
        for name, digest in sorted(self.members.items()):
            path = self.root/name
            require(path.is_file() and not path.is_symlink(), 'source archive member is absent from the tree: ' + name)
            require(_sha(path.read_bytes()) == digest, 'extracted tree differs from the source archive: ' + name)
        self._checked = {}
        import importlib
        for name in NUMERICAL_MODULES:
            importlib.import_module(name)
        self.verify_modules()

    def _relative(self, path):
        if type(path) is not str or not os.path.isabs(path):
            return None         # frozen or synthetic module locations are not tree files
        try:
            return Path(path).resolve().relative_to(self.root).as_posix()
        except ValueError:
            return None

    def verify_modules(self):
        """Every loaded project module lies in the tree and is an unchanged archive member."""
        for name, module in list(sys.modules.items()):
            if module is None:
                continue
            top = name.split('.')[0]
            path = getattr(module, '__file__', None)
            if path is None:
                for entry in list(getattr(module, '__path__', None) or ()):
                    require(top not in PACKAGES or self._relative(entry) is not None,
                            'project package is imported from outside the verified source tree: ' + name)
                continue
            relative = self._relative(path)
            if top in PACKAGES:
                require(relative is not None, 'project module is imported from outside the verified source tree: ' + name)
            if relative is None:
                continue
            require(relative in self.members, 'imported module is not a member of the source archive: ' + name)
            if self._checked.get(relative) != self.members[relative]:
                require(_sha(Path(path).read_bytes()) == self.members[relative],
                        'imported module differs from the source archive: ' + name)
                self._checked[relative] = self.members[relative]
        return self.sha256

    def modules(self):
        """Digests of the numerical modules, recorded beside the archive digest."""
        result = {}
        for name in NUMERICAL_MODULES:
            relative = self._relative(sys.modules[name].__file__)
            result[relative] = self.members[relative]
        return result


# ---------------------------------------------------------------- numerics

def autocast_state():
    """Whether autocast is enabled for each device type in the calling context."""
    import torch
    state = {}
    for device in ('cpu', 'cuda'):
        try:
            state[device] = bool(torch.is_autocast_enabled(device))
        except TypeError:       # older signature without a device type
            state[device] = bool(torch.is_autocast_cpu_enabled() if device == 'cpu' else torch.is_autocast_enabled())
    return state


def require_no_autocast():
    require(not any(autocast_state().values()), 'an inherited autocast context is refused; reply fits are float32')


def _readback(owner, name):
    """A required public read-back; an unsupported runtime refuses rather than guessing."""
    probe = getattr(owner, name, None)
    require(callable(probe), 'unsupported runtime: required read-back ' + name + ' is unavailable')
    try:
        return probe()
    except (RuntimeError, TypeError, AttributeError) as error:
        raise model_io.ReplyError('unsupported runtime: required read-back ' + name + ' failed') from error


def blas_state(cuda, *, mha_fastpath=True):
    """Preferred BLAS library, attention fast path and (accelerator) workspace sizes, read back and asserted.

    ``mha_fastpath`` is the expected attention fast path: on (the default) for the v5 trainer; the matched
    control passes False because it mirrors the incumbent's exact-attention setting.
    """
    import torch
    preferred = _readback(torch.backends.cuda, 'preferred_blas_library')
    fastpath = _readback(torch.backends.mha, 'get_fastpath_enabled')
    state = dict(preferred_blas=str(preferred), mha_fastpath=fastpath,
                 blas_environment={name: os.environ.get(name) for name in BLAS_ENVIRONMENT},
                 cublas_workspace_bytes=None, cublaslt_workspace_bytes=None)
    backends = getattr(torch._C, '_BlasBackend', None)
    require(backends is not None and hasattr(backends, 'Cublas'), 'unsupported runtime: BLAS library enumeration unavailable')
    # The runtime's initial selection (read back as cuBLAS) is the registered one; any override refuses.
    require(preferred == backends.Cublas, 'the default BLAS library selection (cuBLAS) is required')
    require(type(mha_fastpath) is bool and fastpath is mha_fastpath,
            'the default attention fast path is required' if mha_fastpath else 'the attention fast path must be off')
    require(all(value is None for value in state['blas_environment'].values()),
            'BLAS library or cuBLASLt workspace environment overrides are refused')
    if cuda:
        state['cublas_workspace_bytes'] = _readback(torch.backends.cuda, 'cublas_workspace_size')
        state['cublaslt_workspace_bytes'] = _readback(torch.backends.cuda, 'cublaslt_workspace_size')
        setting = os.environ.get('CUBLAS_WORKSPACE_CONFIG')
        require(setting in CUBLAS_DETERMINISTIC and state['cublas_workspace_bytes'] == CUBLAS_DETERMINISTIC[setting],
                'the effective cuBLAS workspace differs from the deterministic setting')
        require(type(state['cublaslt_workspace_bytes']) is int and state['cublaslt_workspace_bytes'] > 0,
                'the effective cuBLASLt workspace is unreadable')
    return state


def configure(device, threads, seed):
    """Set fp32 deterministic numerics, then read them back and assert them."""
    import torch
    require_no_autocast()
    if device.startswith('cuda'):
        # A clean entrance: every cuBLAS handle and workspace is created under this configuration.
        require(not torch.cuda.is_initialized(), 'an accelerator fit must enter before CUDA initializes')
        if 'CUBLAS_WORKSPACE_CONFIG' not in os.environ:
            os.environ['CUBLAS_WORKSPACE_CONFIG'] = CUBLAS_DEFAULT
        require(os.environ['CUBLAS_WORKSPACE_CONFIG'] in CUBLAS_DETERMINISTIC,
                'deterministic CUBLAS_WORKSPACE_CONFIG required')
    torch.set_num_threads(threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_float32_matmul_precision('highest')
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.manual_seed(seed)
    return effective_numerics(device, threads)


def effective_numerics(device, threads, *, mha_fastpath=True):
    """The settings actually in force, asserted; recorded in the fit signature (``mha_fastpath``: see ``blas_state``)."""
    import numpy as np
    import torch
    cuda = device.startswith('cuda')
    sdpa = {}
    for name in ('flash', 'mem_efficient', 'math', 'cudnn'):
        probe = getattr(torch.backends.cuda, name + '_sdp_enabled', None)
        sdpa[name] = None if probe is None else bool(probe())
    precision = {}
    for scope, owner in (('matmul', torch.backends.cuda.matmul), ('cudnn', torch.backends.cudnn)):
        try:
            value = getattr(owner, 'fp32_precision', None)
        except RuntimeError:    # a runtime that refuses mixed precision APIs
            value = 'unreadable'
        precision[scope] = None if value is None else str(value)
    result = dict(
        python=platform.python_version(), machine=platform.machine(), torch=torch.__version__, numpy=np.__version__,
        cuda_runtime=torch.version.cuda if cuda else None,
        cudnn=torch.backends.cudnn.version() if cuda else None,
        device=device, device_name=torch.cuda.get_device_name(torch.device(device)) if cuda else 'cpu',
        capability=list(torch.cuda.get_device_capability(torch.device(device))) if cuda else None,
        threads=torch.get_num_threads(), default_dtype=str(torch.get_default_dtype()),
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        deterministic_warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
        float32_matmul_precision=torch.get_float32_matmul_precision(),
        matmul_tf32=bool(torch.backends.cuda.matmul.allow_tf32), cudnn_tf32=bool(torch.backends.cudnn.allow_tf32),
        fp32_precision=precision,
        reduced_precision_reduction=dict(
            fp16=bool(torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction),
            bf16=bool(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)),
        cudnn_enabled=bool(torch.backends.cudnn.enabled), cudnn_benchmark=bool(torch.backends.cudnn.benchmark),
        cudnn_deterministic=bool(torch.backends.cudnn.deterministic),
        sdpa=sdpa, autocast=autocast_state(),
        cublas_workspace_config=os.environ.get('CUBLAS_WORKSPACE_CONFIG') if cuda else None,
        blas=blas_state(cuda, mha_fastpath=mha_fastpath))
    require(result['threads'] == threads, 'effective thread count differs from the request')
    require(result['default_dtype'] == 'torch.float32', 'float32 default dtype required')
    require(result['deterministic_algorithms'] is True and result['deterministic_warn_only'] is False,
            'fatal deterministic algorithms required')
    require(result['float32_matmul_precision'] == 'highest', 'highest float32 matmul precision required')
    require(result['matmul_tf32'] is False and result['cudnn_tf32'] is False, 'TF32 must be off')
    require(all(v is None or 'tf32' not in v.lower() for v in precision.values()), 'TF32 must be off')
    require(result['cudnn_benchmark'] is False and result['cudnn_deterministic'] is True,
            'deterministic cuDNN without benchmarking required')
    require(not any(result['autocast'].values()), 'an inherited autocast context is refused; reply fits are float32')
    if cuda:
        require(result['cublas_workspace_config'] in CUBLAS_DETERMINISTIC, 'deterministic CUBLAS_WORKSPACE_CONFIG required')
    return result


def context_differences(recorded, current):
    """Names of worker-context fields that differ between a checkpoint and this worker."""
    if type(recorded) is not dict or type(current) is not dict:
        return ['worker']
    names = []
    for key in sorted(set(recorded) | set(current)):
        left, right = recorded.get(key), current.get(key)
        if type(left) is dict and type(right) is dict:
            names += [key + '.' + name for name in context_differences(left, right)]
        elif left != right:
            names.append(key)
    return names
