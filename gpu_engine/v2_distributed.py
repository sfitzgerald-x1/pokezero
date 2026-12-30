"""Same-node V2 fused ranks, one visible CUDA device per child process.

Example: python -m gpu_engine.v2_distributed --ranks 4 --timeout-seconds 3600
followed by the original v2_fused declaration/runtime/reference/out arguments.
The parent has a finite deadline and terminates its remaining children if any
rank fails outside a coordinated checkpoint write failure. A completed round
commits one shared checkpoint/state manifest.
"""
from __future__ import annotations

import argparse
import datetime
import errno
import fcntl
import json
import os
from pathlib import Path
import queue
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
from uuid import UUID, uuid4

from gpu_engine.v2_collector_options import collector_lane_overrides


CHECKPOINT_WRITE_EXIT = 75
CHECKPOINT_WRITE_EXIT_GRACE = 10
# Only for a run with --rank-state-digests: a rank whose rank-state gate refused (pokezero.v2_gate_refusal) exits with
# this code after trying to write its receipt, and the coordinator gives it precedence over every other outcome. After
# an ordinary nonzero rank exit it keeps collecting the other ranks for up to GATE_REFUSAL_GRACE seconds, so a refusing
# peer's reserved exit and receipt are seen even when a secondary failure exits first. Every other run keeps the
# immediate stop after an ordinary nonzero exit, and its exit record and code are unchanged.
GATE_REFUSAL_EXIT = 79
GATE_REFUSAL_GRACE = 30
# One coordinator writes an output at a time. It holds an exclusive flock on <out>/.resume.lock, the file the launcher's
# resume pod script already locks on descriptor 9, and passes the same locked open file description to every rank, so
# the lock is held until the last writer exits. A coordinator that cannot take it within OUTPUT_LOCK_WAIT seconds, or
# cannot use flock at all, writes nothing and exits OUTPUT_LOCK_EXIT. A fresh launch with rank-state digests that finds
# committed state once it holds the lock also exits OUTPUT_LOCK_EXIT.
OUTPUT_LOCK = '.resume.lock'
OUTPUT_LOCK_EXIT = 73
OUTPUT_LOCK_WAIT = 90
LAUNCHER_LOCK_FD = 9
IDLE_WINDOW_SECONDS = 900
GPU_SAMPLE_SECONDS = 15
GPU_PROBE_TIMEOUT = 8
PROGRESS_SAMPLE_SECONDS = 300
NEAR_ZERO_CPU = 1.0


class Distribution:
    def __init__(self, rank, world_size, process_group):
        self.rank = rank; self.world_size = world_size; self.process_group = process_group
        self.contract = None

    def gather(self, value):
        from pokezero.v2_distributed import gather
        return gather(value, self)

    def broadcast(self, value):
        if self.world_size == 1:
            return value
        import torch.distributed as dist
        values = [value]; dist.broadcast_object_list(values, src=0, group=self.process_group)
        return values[0]

    def barrier(self):
        if self.world_size > 1:
            import torch.distributed as dist
            dist.barrier(group=self.process_group)

    def bind(self, context, args):
        from gpu_engine.mechanics_guard import (refuse_regression_fixture_world, require_admitted_prepared,
            require_engine_mechanics_revision)
        refuse_regression_fixture_world(context, args,
            context.get('plan') if isinstance(context, dict) else None,
            context.get('prepared') if isinstance(context, dict) else None,
            context='v2_distributed.Distribution.bind')
        from pokezero.v2_distributed import shard_bounds
        plan = context['plan']
        require_engine_mechanics_revision(getattr(plan, 'mechanics_revision', None),
            context='v2_distributed.Distribution.bind')
        if isinstance(context, dict) and 'prepared' in context and context['prepared'] is not None:
            require_admitted_prepared(context['prepared'], context='v2_distributed.Distribution.bind')
        if isinstance(context, dict) and context.get('formats') is not None:   # a mixture: one Prepared per format
            _, router = context['formats']
            for item in router.mixture.formats:
                require_admitted_prepared(router.for_format(item.format_id).prepared,
                    context=f'v2_distributed.Distribution.bind format {item.format_id!r}')
        if args.row_order not in (None, 'file') or args.order != 'ordered' or args.mode == 'reference':
            raise ValueError('distributed V2 requires file row order and static ordered learner')
        if plan.train.batch_size % self.world_size:
            raise ValueError('global batch must divide into equal per-rank batches')
        for batches in plan.iterations:
            shard_bounds(sum(len(b.games) for b in batches), self.rank, self.world_size)
        self.contract = dict(schema='v2-fused-distributed.v1', world_size=self.world_size,
            global_batch_size=plan.train.batch_size, local_batch_size=plan.train.batch_size // self.world_size,
            lanes_per_rank=args.lanes, declared=context['declared'],
            sharding='contiguous_game_indices_original_block_constructor',
            rows='canonical_block_frame_row_owner', loss='global_weighted_terms_v1',
            rng='independent_rank_dropout_streams_checkpointed', checkpoint='shared_round_boundary')
        if getattr(plan, 'mixture_calc', None) is not None:
            if not args.rank_state_digests:
                raise ValueError('fixed mixture calculator requires --rank-state-digests')
            self.contract['mode'] = args.mode
        if getattr(args, 'row_permutation_seed', None) is not None:
            by_rank = getattr(getattr(plan, 'set_source_mixture', None), 'block_games', None) is not None
            self.contract['rows'] = ('segmented' if by_rank else 'block') + '_frame_hashed_stream_stream_owner'
        self.contract.update(collector_lane_overrides(args))
        self.games_by_round = [sum(len(b.games) for b in batches) for batches in plan.iterations]
        if any(c != self.contract for c in self.gather(self.contract)):
            raise ValueError('ranks disagree about the declared training contract')

    def check_resume(self, saved):
        if saved.get('distribution') != self.contract:
            raise ValueError('resume requires identical source/runtime/rank/game/batch contract')

    def shard(self, plan, iteration):
        from pokezero.v2_distributed import shard_bounds
        return shard_bounds(sum(len(b.games) for b in plan.iterations[iteration]), self.rank, self.world_size)

    def reduce_report(self, report):
        reports = self.gather(report)
        token_backward = (self.contract or {}).get('declared', {}).get('learner_token_backward')
        if any(r['snapshot'] != report['snapshot'] or r['training']['steps'] != report['training']['steps']
                or r['training']['rows'] != report['training']['rows']
                or r['training'].get('lr_start') != report['training'].get('lr_start')
                or r['training'].get('mode', {}).get('learner_token_backward') != token_backward
                or r['training'].get('campaign_schedule') != report['training'].get('campaign_schedule') for r in reports):
            raise ValueError('rank snapshot/update accounting diverged')
        combined = dict(reports[0], ranks=reports, world_size=self.world_size)
        if 'collector_levels' in report:
            combined['collector_levels'] = dict(ranks=[r['collector_levels'] for r in reports])
        for key in ('games', 'rows'):
            combined[key] = sum(r[key] for r in reports)
        if combined['games'] != self.games_by_round[report['iteration']]:
            raise ValueError('rank game totals differ from the declared global round')
        for key in ('dispositions', 'opponents'):
            combined[key] = {name: sum(r[key].get(name, 0) for r in reports)
                for name in set().union(*(r[key] for r in reports))}
        if 'behavior' in report:
            # Per-rank counts of sampled-action probability bands; a sum over ranks.
            combined['behavior'] = {name: sum(r['behavior'][name] for r in reports) for name in report['behavior']}
        if 'layout' in report and any(r.get('layout') != report['layout'] for r in reports):
            raise ValueError('ranks disagree about the global batch layout')
        if 'loops' in report:
            # Next-run loop telemetry (2026-12-02): per-rank class counts, maxima and longest-game tails.
            from gpu_engine.v2_collector import combine_loops
            combined['loops'] = combine_loops([r['loops'] for r in reports])
        if 'formats' in report:   # a set-source mixture: per-format counts
            combined['formats'] = {name: {key: sum(r['formats'][name][key] for r in reports) for key in row}
                                   for name, row in report['formats'].items()}
        if 'capped_eligible_rows' in report:
            combined['capped_eligible_rows'] = sum(r['capped_eligible_rows'] for r in reports)
        for key in ('iteration_seconds', 'steady_seconds'):
            combined[key] = max(r[key] for r in reports)
        combined['phase_seconds'] = {name: max(r['phase_seconds'][name] for r in reports)
            for name in report['phase_seconds']}
        combined['games_per_second'] = combined['games'] / combined['iteration_seconds']
        combined['games_per_second_steady'] = combined['games'] / combined['steady_seconds']
        if 'both_seat_collection' in report:
            collections = [r['both_seat_collection'] for r in reports]
            exchange = {(c['exchange_rows'], c['exchange_digest']) for c in collections}
            if exchange != {(combined['rows'], report['both_seat_collection']['exchange_digest'])}:
                raise ValueError('row exchange differs from collected rows')
            combined['both_seat_collection'] = dict(report['both_seat_collection'],
                peak_rank_rss_bytes=max(c['peak_rank_rss_bytes'] for c in collections))
        combined['audit'] = [a for r in reports for a in r['audit']]
        if report['games_matching_reference'] is not None:
            combined['games_matching_reference'] = {k: sum(r['games_matching_reference'][k] for r in reports)
                for k in report['games_matching_reference']}
        return combined


def _worker(args, fused_args):
    import torch
    import torch.distributed as dist
    if torch.cuda.device_count() != 1:
        raise ValueError('each rank must see exactly its one assigned CUDA device')
    torch.cuda.set_device(0)
    group = None
    if args.ranks > 1:
        dist.init_process_group('nccl', init_method='file://' + str(Path(args.rendezvous).resolve()),
            rank=args.rank, world_size=args.ranks, timeout=datetime.timedelta(seconds=args.collective_timeout))
        group = dist.group.WORLD
    try:
        return _run_rank(fused_args, Distribution(args.rank, args.ranks, group))
    finally:
        if group is not None:
            dist.destroy_process_group()


def _run_rank(fused_args, distribution):
    """One rank's fused run; a checkpoint write failure and a gate refusal each map to their reserved exit code."""
    import traceback
    from gpu_engine import v2_fused
    from pokezero.v2_gate_refusal import GateRefusal
    from pokezero.v2_trainer import CheckpointWriteError
    try:
        return v2_fused.main(fused_args, distribution=distribution)
    except CheckpointWriteError as error:
        print(str(error), file=sys.stderr, flush=True)
        return CHECKPOINT_WRITE_EXIT
    except GateRefusal:
        traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
        return GATE_REFUSAL_EXIT


def gate_outcome(out, attempt, codes):
    """The gate refusal evidence for this attempt, derived from the published receipts and the rank exit codes.

    Receipts bound to another attempt are ignored here (they are stale for this attempt). A reserved exit without a
    valid receipt for this attempt is reported as incomplete evidence, never as an ordinary failure.
    """
    from pokezero.v2_gate_refusal import read_receipts
    valid, invalid, partial = read_receipts(out) if attempt is not None else ([], [], [])
    ours = sorted(name for name, receipt in valid if receipt['attempt'] == attempt)
    unreadable = sorted(name for name, _ in invalid if attempt is not None and name.startswith(attempt + '-'))
    exit_seen = any(code == GATE_REFUSAL_EXIT for code in codes.values())
    refused = bool(ours or unreadable or exit_seen)
    return dict(refused=refused, receipts=ours, unreadable=unreadable, partial=sorted(partial), exit_seen=exit_seen,
                complete=bool(ours) and not unreadable)


class OutputLockRefused(Exception):
    """The output lock could not be taken: another holder within the wait, or flock failed outright."""


def _borrowed_lock(path):
    """The launcher's descriptor 9 when it is open on this very lock file (same device and inode, a regular file);
    otherwise None, and any unrelated descriptor 9 is left alone."""
    try:
        held = os.fstat(LAUNCHER_LOCK_FD)
        named = os.stat(path, follow_symlinks=False)
    except OSError:
        return None
    if stat.S_ISREG(held.st_mode) and stat.S_ISREG(named.st_mode) and (held.st_dev, held.st_ino) == (
            named.st_dev, named.st_ino):
        return LAUNCHER_LOCK_FD
    return None


def acquire_output_lock(out, wait_seconds):
    """Hold the output lock: ``(descriptor, owned)``. A borrowed descriptor is never unlocked or closed; an owned one
    is released only by closing it (after every rank holding it has exited). Raises OutputLockRefused."""
    path = Path(out) / OUTPUT_LOCK
    fd = _borrowed_lock(path)
    owned = fd is None
    if owned:
        try:
            fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o644)
        except OSError as error:
            raise OutputLockRefused(f'cannot open the output lock {path}: {error}') from error
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            os.close(fd)
            raise OutputLockRefused(f'the output lock {path} is not a regular file')
    end = time.monotonic() + wait_seconds
    waiting = False
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fd, owned
        except OSError as error:
            busy = error.errno in (errno.EWOULDBLOCK, errno.EAGAIN)
            if busy and time.monotonic() < end:
                if not waiting:
                    print(f'waiting up to {wait_seconds:.0f} s for the output lock {path}', file=sys.stderr, flush=True)
                    waiting = True
                time.sleep(min(1.0, max(0.0, end - time.monotonic())))
                continue
            if owned:
                os.close(fd)
            if busy:
                raise OutputLockRefused(f'output {Path(out)} is held by another coordinator or its ranks '
                                        f'(waited {wait_seconds:.0f} s)') from error
            raise OutputLockRefused(f'flock failed on the output lock {path}: {error}') from error


def _stop(processes):
    """Terminate only these owned worker process groups, with a finite grace."""
    for process in processes:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
    deadline = time.monotonic() + 10
    for process in processes:
        if process.poll() is None:
            try:
                process.wait(timeout=max(.01, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=10)


class _IdleEvidence:
    """Track overlapping idle intervals using complete, consecutive samples."""
    def __init__(self, ticks_per_second):
        self.ticks_per_second = ticks_per_second
        self.gpu_time = self.gpu_since = None
        self.progress = self.quiet_since = None

    def observe_gpu(self, now, idle):
        consecutive = self.gpu_time is not None and 0 < now - self.gpu_time <= GPU_SAMPLE_SECONDS + GPU_PROBE_TIMEOUT
        if not idle or not consecutive or self.gpu_since is None:
            self.gpu_since = now if idle else None
        self.gpu_time = now

    def observe_progress(self, now, cache, ranks):
        previous = self.progress
        self.progress = None if cache is None else (now, cache, ranks)
        if previous is not None and self.progress is not None:
            last_time, last_cache, last_ranks = previous
            elapsed = now - last_time
            if (0 < elapsed <= PROGRESS_SAMPLE_SECONDS + GPU_SAMPLE_SECONDS + GPU_PROBE_TIMEOUT
                    and cache == last_cache and len(last_ranks) == len(ranks)
                    and all(
                        start == old_start and log == old_log
                        and 0 <= 100 * (ticks - old_ticks) < NEAR_ZERO_CPU * elapsed * self.ticks_per_second
                        for (start, ticks, log), (old_start, old_ticks, old_log) in zip(ranks, last_ranks)
                    )):
                if self.quiet_since is None:
                    self.quiet_since = last_time
                return
        self.quiet_since = None

    def stalled(self, now, started, startup_seconds=IDLE_WINDOW_SECONDS):
        # ``startup_seconds`` (2026-12-02): a bounded cold-compile allowance; the guard never fires earlier.
        return (self.gpu_since is not None and self.quiet_since is not None
                and 0 <= now - self.gpu_time <= GPU_SAMPLE_SECONDS + GPU_PROBE_TIMEOUT
                and now - started >= max(IDLE_WINDOW_SECONDS, startup_seconds)
                and now - max(self.gpu_since, self.quiet_since) > IDLE_WINDOW_SECONDS)


def _gpu_idle(identifiers):
    output = subprocess.check_output([
        'nvidia-smi', '--query-gpu=uuid,utilization.gpu', '--format=csv,noheader,nounits',
    ], timeout=GPU_PROBE_TIMEOUT, text=True)
    expected = {identifier.lower() for identifier in identifiers}
    observed = {}
    for line in output.splitlines():
        uuid, utilization = (field.strip() for field in line.split(','))
        uuid = uuid.lower()
        if uuid not in expected:
            continue
        value = int(utilization)
        if uuid in observed or not 0 <= value <= 100:
            raise ValueError('invalid utilization for an allocated GPU')
        observed[uuid] = value
    if observed.keys() != expected:
        raise ValueError('incomplete allocated GPU utilization sample')
    return not any(observed.values())


def _rank_progress(process, log):
    fields = Path(f'/proc/{process.pid}/stat').read_text().rsplit(')', 1)[1].split()
    if fields[0] == 'Z':
        raise ProcessLookupError(process.pid)
    stat = os.fstat(log.fileno())
    return int(fields[19]), int(fields[11]) + int(fields[12]), (stat.st_size, stat.st_mtime_ns)


def _cache_progress(cache):
    root = Path(cache).resolve(strict=True)
    pending = [root]
    inventory = {}

    def signature(info):
        return info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns

    while pending:
        directory = pending.pop()
        before = directory.stat(follow_symlinks=False)
        if not stat.S_ISDIR(before.st_mode):
            raise OSError('cache directory changed during observation')
        directory_key = str(directory.relative_to(root))
        before_key = signature(before)
        if directory_key in inventory and inventory[directory_key] != before_key:
            raise OSError('cache directory changed during observation')
        inventory[directory_key] = before_key
        with os.scandir(directory) as entries:
            for entry in entries:
                path = Path(entry.path)
                info = entry.stat(follow_symlinks=False)
                if stat.S_ISLNK(info.st_mode):
                    raise OSError('cache sample contains a symbolic link')
                inventory[str(path.relative_to(root))] = signature(info)
                # JAX stores its kernel cache file at the root and autotune entries here.
                if stat.S_ISDIR(info.st_mode) and (
                    directory != root or entry.name == 'xla_gpu_per_fusion_autotune_cache_dir'
                ):
                    pending.append(path)
        if signature(directory.stat(follow_symlinks=False)) != before_key:
            raise OSError('cache directory changed during observation')
    return inventory


def _observe_idle(completed, processes, logs, identifiers, cache, started, retire, startup_seconds=IDLE_WINDOW_SECONDS):
    if not cache:
        print('S0 idle guard needs JAX_COMPILATION_CACHE_DIR', file=sys.stderr, flush=True)
        return
    evidence = _IdleEvidence(os.sysconf('SC_CLK_TCK'))
    next_progress = started
    while not retire.is_set() and all(process.poll() is None for process in processes):
        try:
            gpu_idle = _gpu_idle(identifiers)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            print(f'S0 idle guard GPU sample unavailable: {error}', file=sys.stderr, flush=True)
            gpu_idle = False
        now = time.monotonic()
        evidence.observe_gpu(now, gpu_idle)
        if now >= next_progress:
            try:
                cache_progress = _cache_progress(cache)
                ranks = [_rank_progress(process, log) for process, log in zip(processes, logs)]
            except (OSError, ValueError, IndexError) as error:
                print(f'S0 idle guard progress sample unavailable: {error}', file=sys.stderr, flush=True)
                cache_progress, ranks = None, ()
            now = time.monotonic()
            evidence.observe_progress(now, cache_progress, ranks)
            next_progress = now + PROGRESS_SAMPLE_SECONDS
            if evidence.stalled(now, started, startup_seconds) and not retire.is_set():
                completed.put(('idle', now))
        retire.wait(GPU_SAMPLE_SECONDS)


def _wait_workers(completed, ranks, deadline, *, processes=(), retire=None, refusal_grace=None):
    """Collect rank exits. ``refusal_grace`` (seconds; only for a run with rank-state digests) keeps collecting peers
    after an ordinary nonzero exit; None stops at once, as every other run always has.

    Within that grace the end of collection, whether the grace, a checkpoint drain or the parent deadline, never adds
    a deadline outcome: the ordinary failure already recorded stands as the outcome. A code 75 exit keeps its own
    10-second drain, which ends any grace with it.
    """
    codes = {}
    checkpoint_deadline = None
    grace_end = None    # after an ordinary nonzero exit: the end of the window in which peers may still report
    while len(codes) < ranks:
        end = min(value for value in (deadline, checkpoint_deadline, grace_end) if value is not None)
        try:
            rank, code = completed.get(timeout=max(.001, end - time.monotonic()))
        except queue.Empty:
            if grace_end is None:
                codes['deadline'] = 124
            break
        if rank == 'idle':
            now = time.monotonic()
            if now >= end:
                if grace_end is None:
                    codes['deadline'] = 124
                break
            if codes or not processes or not 0 <= now - code <= GPU_SAMPLE_SECONDS:
                continue
            try:
                active = all(process.poll() is None for process in processes)
            except OSError as error:
                print(f'S0 idle guard could not confirm worker liveness: {error}', file=sys.stderr, flush=True)
                continue
            if active:
                codes['idle'] = 124
                break
            continue
        if retire is not None:
            retire.set()
        codes[rank] = code
        if code == CHECKPOINT_WRITE_EXIT:
            if checkpoint_deadline is None:
                checkpoint_deadline = min(deadline, time.monotonic() + CHECKPOINT_WRITE_EXIT_GRACE)
        elif code:
            if refusal_grace is None:
                break
            # A run with rank-state digests: keep collecting peers briefly, so a refusing rank's reserved exit and
            # receipt are seen even when a secondary failure (a broken collective, say) exits first.
            if grace_end is None:
                grace_end = min(deadline, time.monotonic() + refusal_grace)
    return codes


GPU_PREFLIGHT_EXIT = 75


def gpu_preflight(identifiers, max_foreign_gib):
    """Memory already used on our allocated GPUs before any rank allocates (no CUDA context is created first)."""
    def smi(*query):
        try:
            return subprocess.check_output(['nvidia-smi', *query, '--format=csv,noheader,nounits'], text=True,
                                           timeout=30).strip().splitlines()
        except (OSError, subprocess.SubprocessError) as error:
            return [f'unavailable: {error}']
    gpus = [line.split(', ') for line in smi('--query-gpu=uuid,pci.bus_id,index,memory.total,memory.used,memory.free')]
    ours = {row[0]: row for row in gpus if len(row) == 6 and row[0] in identifiers}
    used = {uuid: float(row[4]) / 1024 for uuid, row in ours.items()}
    import torch
    mem = {}
    for index, uuid in enumerate(identifiers):
        free, total = torch.cuda.mem_get_info(index)
        mem[uuid] = dict(free_gib=free / 2**30, total_gib=total / 2**30)
    foreign = max(used.values()) if len(used) == len(identifiers) else float('inf')
    return dict(ok=foreign <= max_foreign_gib, foreign_gib=foreign, max_foreign_gib=max_foreign_gib,
                used_gib_before_ranks=used, mem_get_info_after_context=mem, gpus=ours, all_gpus=gpus,
                compute_apps=smi('--query-compute-apps=gpu_uuid,pid,process_name,used_memory'),
                own_pids=dict(launcher=os.getpid(), parent=os.getppid()),
                node=os.environ.get('NODE_NAME') or os.environ.get('HOSTNAME'), identifiers=list(identifiers))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ranks', required=True, type=int, choices=(1, 2, 4))
    parser.add_argument('--timeout-seconds', required=True, type=int)
    parser.add_argument('--collective-timeout', type=int, default=1800)
    parser.add_argument('--s0-idle-guard', action='store_true',
                        help='add a timeout for verified GPU, rank, cache and log inactivity')
    parser.add_argument('--rank', type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument('--rendezvous', default=None, help=argparse.SUPPRESS)
    parser.add_argument('--s0-idle-guard-startup-seconds', type=int, default=None,
                        help='with --s0-idle-guard: the guard cannot fire before this many seconds (a bounded cold-compile '
                             'window before the first round; default: the 900 s idle window, as before)')
    parser.add_argument('--gpu-preflight-max-foreign-gib', type=float, default=None,
                        help='before any rank starts: log each allocated GPU (nvidia-smi, compute apps, UUID, bus id, '
                             'mem_get_info) and refuse to start (exit 75, no outcome) if another process already '
                             'holds more than this many GiB on an assigned GPU')
    args, fused_args = parser.parse_known_args(argv)
    if args.timeout_seconds <= 0 or args.collective_timeout <= 0:
        raise ValueError('positive finite worker/collective deadlines required')
    if args.s0_idle_guard_startup_seconds is not None and (
            not args.s0_idle_guard or not 0 < args.s0_idle_guard_startup_seconds < args.timeout_seconds):
        raise ValueError('--s0-idle-guard-startup-seconds needs --s0-idle-guard and a window inside the worker timeout')
    if args.rank is not None:
        if not 0 <= args.rank < args.ranks or args.ranks > 1 and not args.rendezvous:
            raise ValueError('valid rank and rendezvous required')
        return _worker(args, fused_args)
    from gpu_engine.v2_fused import parse_args as parse_fused_args
    from pokezero.v2_fused_state import validate_output

    fused = parse_fused_args(fused_args)
    digests = bool(fused.rank_state_digests)    # only such a run has refusal receipts, a reserved exit and a grace
    out = Path(fused.out)
    validate_output(out, Path(fused.cooldown_child) if fused.cooldown_child else None)
    if digests:
        # Admission before any child exists and before this attempt's exit record can replace the last one: recorded
        # refusal evidence stops the attempt here and is left exactly as it is (pokezero.v2_gate_refusal). It runs
        # before the output lock too, so a refusal (79) takes precedence over a busy lock (73).
        from pokezero.v2_gate_refusal import admission_findings, clearing_instruction

        def refused():
            findings = admission_findings(out)
            if findings:
                print(f'uncleared gate refusals: {"; ".join(findings)}. {clearing_instruction(out)}', file=sys.stderr,
                      flush=True)
            return bool(findings)
        if refused():
            return GATE_REFUSAL_EXIT
    if fused.require_resume and not (out / 'state.json').is_file():
        raise ValueError('--require-resume needs a committed state.json in --out')
    out.mkdir(parents=True, exist_ok=True)
    budget_start = time.monotonic()      # the lock wait is charged against the worker execution budget
    try:
        lock_fd, lock_owned = acquire_output_lock(out, min(OUTPUT_LOCK_WAIT, args.timeout_seconds))
    except OutputLockRefused as error:
        print(f'output lock refused: {error}', file=sys.stderr, flush=True)
        return OUTPUT_LOCK_EXIT
    try:
        if digests:
            if refused():                # rechecked under the lock: evidence another holder published meanwhile
                return GATE_REFUSAL_EXIT
            if not fused.require_resume and (out / 'state.json').exists():
                print('output lock refused: a fresh launch with rank-state digests found committed state under the '
                      'output lock; resubmit as a resume', file=sys.stderr, flush=True)
                return OUTPUT_LOCK_EXIT
        if getattr(fused, 'restart_cache', None):
            # Before any rank or GPU context exists: a restart that would compile cold is refused here, not an hour later.
            from gpu_engine.restart_compilation_cache import RestartCache
            admitted = RestartCache(fused, world_size=args.ranks).admit(verify_entries=True)
            print('RESTART_CACHE', json.dumps(admitted, sort_keys=True), flush=True)
        return _coordinate(args, fused_args, out, digests, lock_fd, budget_start)
    finally:
        if lock_owned:
            os.close(lock_fd)            # released by closing, never by unlocking; ranks still holding it keep it


def _coordinate(args, fused_args, out, digests, lock_fd, budget_start):
    """Start the ranks, each holding the output lock's open file description, and collect them."""
    # Respect the container's allocated GPU visibility. A parent allocation
    # larger than the declared rank count must not silently leave GPUs idle.
    import torch
    count = torch.cuda.device_count()
    if count != args.ranks:
        raise ValueError(f'exactly {args.ranks} allocated CUDA devices required; visible={count}')
    # Torch can return a bare UUID. CUDA_VISIBLE_DEVICES expects the GPU- form.
    identifiers = [f"GPU-{UUID(str(torch.cuda.get_device_properties(i).uuid).removeprefix('GPU-'))}"
                   for i in range(count)]
    if len(set(identifiers)) != count:
        raise ValueError('distinct allocated GPU UUIDs required')
    if args.gpu_preflight_max_foreign_gib is not None:
        report = gpu_preflight(identifiers, args.gpu_preflight_max_foreign_gib)
        (out / 'gpu-preflight.json').write_text(json.dumps(report, indent=1) + '\n')
        print('GPU_PREFLIGHT', json.dumps(dict(ok=report['ok'], foreign_gib=report['foreign_gib'],
                                               node=report['node'])), flush=True)
        if not report['ok']:
            return GPU_PREFLIGHT_EXIT
    with tempfile.TemporaryDirectory(prefix='v2-rendezvous-') as temporary:
        rendezvous = str(Path(temporary) / 'store')
        processes = []; logs = []; completed = queue.Queue(); codes = {}; gate = None
        started = time.monotonic(); deadline = budget_start + args.timeout_seconds
        launch_token = uuid4().hex    # shared by this attempt's ranks only (the compile stagger's marker directory)
        retire = threading.Event() if args.s0_idle_guard else None
        try:
            for rank, identifier in enumerate(identifiers):
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=identifier, JAX_PLATFORMS='cuda',
                    OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                    POKEZERO_LAUNCH_TOKEN=launch_token)
                command = [sys.executable, '-m', __name__ if __name__ != '__main__' else 'gpu_engine.v2_distributed',
                    '--ranks', str(args.ranks), '--rank', str(rank), '--rendezvous', rendezvous,
                    '--timeout-seconds', str(args.timeout_seconds), '--collective-timeout', str(args.collective_timeout), *fused_args]
                log = (out / f'rank-{rank}.log').open('ab'); logs.append(log)
                process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                           pass_fds=(lock_fd,))
                processes.append(process)
                threading.Thread(target=lambda r=rank, p=process: completed.put((r, p.wait())), daemon=True).start()
            if retire is not None:
                try:
                    threading.Thread(target=_observe_idle, args=(
                        completed, processes, logs, identifiers,
                        os.environ.get('JAX_COMPILATION_CACHE_DIR'), started, retire,
                        args.s0_idle_guard_startup_seconds or IDLE_WINDOW_SECONDS,
                    ), daemon=True).start()
                except RuntimeError as error:
                    print(f'S0 idle guard observer unavailable: {error}', file=sys.stderr, flush=True)
            codes = _wait_workers(completed, args.ranks, deadline, processes=processes, retire=retire,
                                  refusal_grace=GATE_REFUSAL_GRACE if digests else None)
        finally:
            if retire is not None:
                retire.set()
            _stop(processes)
            for log in logs:
                log.close()
            for rank, process in enumerate(processes):
                codes.setdefault(rank, process.returncode)
            record = dict(codes=codes, wall_seconds=time.monotonic() - started, world_size=args.ranks)
            outcome = 0 if len(codes) == args.ranks and all(code == 0 for code in codes.values()) else 1
            if digests:
                try:
                    gate = gate_outcome(out, os.environ.get('V2_RUN_NAME'), codes)
                except Exception as error:   # noqa: BLE001 - unreadable refusal evidence is a hard stop, not a pass
                    gate = dict(refused=True, receipts=[], unreadable=[f'{type(error).__name__}: {error}'], partial=[],
                                exit_seen=any(code == GATE_REFUSAL_EXIT for code in codes.values()), complete=False)
                    # The raw codes may be ordinary, and no reader trusts this summary: leave a marker in the refusals
                    # folder, whose presence alone stops admission and resubmission until a person clears it.
                    from pokezero.v2_gate_refusal import mark_incomplete_inspection
                    if mark_incomplete_inspection(out, os.environ.get('V2_RUN_NAME'),
                                                  f'{type(error).__name__}: {error}') is None:
                        print('the incomplete-inspection marker could not be written; the exit record carries the '
                              'refusal as the coordinator exit', file=sys.stderr, flush=True)
                if gate['refused']:
                    outcome = GATE_REFUSAL_EXIT
                # The coordinator's own return, raw: a reserved value here stops the next admission by itself.
                record.update(attempt=os.environ.get('V2_RUN_NAME'), gate_refusal=gate, coordinator_exit=outcome)
            try:
                (out / 'rank-exit.json').write_text(json.dumps(record, indent=2) + '\n')
            except Exception as error:   # noqa: BLE001 - a decided refusal is returned even when it cannot be recorded
                if outcome != GATE_REFUSAL_EXIT:
                    raise
                print(f'the exit record could not be written ({type(error).__name__}: {error}); returning the reserved '
                      'exit', file=sys.stderr, flush=True)
    return outcome


if __name__ == '__main__':
    raise SystemExit(main())
