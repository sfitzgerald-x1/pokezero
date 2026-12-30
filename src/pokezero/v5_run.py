"""Explicit finite v5 iterations and immutable historical snapshots.

The caller supplies a predeclared game/seed bank and an engine backend. This
module never draws teams, allocates a job, loads a legacy warm start, evaluates
a holdout, or promotes an arm. Real execution needs Torch and the separately
prepared original engine/JAX backend. Source readiness is not qualification.
"""
from collections.abc import Sequence
from bisect import bisect_left
from dataclasses import asdict, dataclass, is_dataclass, replace
from functools import cached_property
from itertools import accumulate
import hashlib
import json
import math
from numbers import Real
from operator import attrgetter
import os
import signal
from pathlib import Path
import subprocess
import tempfile
import threading
import time
import uuid

from . import v5_contract as c, v5_training as training
from .v5_model import V5ModelConfig
from . import multimeta_trunk
from .v5_loss import V5LossConfig
from .opponent_pool import OpponentPool


SCHEMA = 'pokezero.finite_run.v5'
LEGACY_EVALUATION_INTERVAL_GAMES = 500_000
# The trunk shapes a run may declare, as (width, layers, attention heads, role-expert width). The first is the
# original Phase C shape and the only one a literal bank may use; range-declared (compact) banks may also declare the
# deeper shape with wider role experts. The value head (512, 512) with 101 bins is common to both. Every site that
# checks a run's trunk shape reads this tuple; widening it is a reviewed change.
RUN_SHAPES = ((512, 3, 8, 512), (512, 6, 8, 2048))
ORIGINAL_RUN_SHAPE = RUN_SHAPES[0]
RUN_SHAPE_FIELDS = ('width', 'layers', 'attention_heads', 'expert_width')
# SHA-256 of RUN_SHAPES as compact JSON ([[512,3,8,512],[512,6,8,2048]]). The reader recomputes it, so an edit that adds,
# drops, duplicates or changes an entry is refused until this pin is changed with it in a reviewed change.
RUN_SHAPES_SHA256 = '28253e03fd48ddec68182fc74c04d7995b783a2c4ab11fb3e8dfa5769e195196'


def _check_shapes(shapes):
    """Structure of a run-shape registry: an exact nonempty tuple of distinct exact 4-tuples of exact positive ints,
    whose compact-JSON SHA-256 is RUN_SHAPES_SHA256."""
    if type(shapes) is not tuple or not shapes:
        raise ValueError('RUN_SHAPES must be a nonempty tuple')
    for entry in shapes:
        if type(entry) is not tuple or len(entry) != len(RUN_SHAPE_FIELDS):
            raise ValueError('each RUN_SHAPES entry must be a tuple of four dimensions')
        if any(type(value) is not int or value <= 0 for value in entry):
            raise ValueError('each RUN_SHAPES dimension must be a positive int')
    if len(set(shapes)) != len(shapes):
        raise ValueError('RUN_SHAPES repeats an entry')
    digest = hashlib.sha256(json.dumps([list(entry) for entry in shapes], separators=(',', ':')).encode()).hexdigest()
    if digest != RUN_SHAPES_SHA256:
        raise ValueError('RUN_SHAPES differs from its reviewed pin RUN_SHAPES_SHA256')
    return shapes


def checked_run_shapes():
    """The registered RUN_SHAPES, re-validated (structure and reviewed pin) before it is used."""
    return _check_shapes(RUN_SHAPES)


def run_shape(model):
    """The (width, layers, attention heads, role-expert width) of a model configuration, validated: every dimension
    present and an exact positive int (bool, float and int subclasses refused)."""
    shape = []
    for name in RUN_SHAPE_FIELDS:
        if not hasattr(model, name):
            raise ValueError(f'model shape omits {name}')
        value = getattr(model, name)
        if type(value) is not int or value <= 0:
            raise ValueError(f'model shape {name} must be a positive int')
        shape.append(value)
    return tuple(shape)


def declared_run_shape(model):
    """run_shape(model), refused unless it is one of the declared RUN_SHAPES."""
    shape = run_shape(model)
    if shape not in checked_run_shapes():
        raise ValueError('declared trunk shape outside RUN_SHAPES')
    return shape


class MissingDependency(RuntimeError):pass


def _json_default(value):
    if is_dataclass(value):return asdict(value)
    raise TypeError('typed run JSON required')


def _json(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False,default=_json_default)
def _sha(value):return hashlib.sha256(_json(value).encode()).hexdigest()
def _file_sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _seed(value):
    if type(value) is not int or not 0<=value<2**32:raise ValueError('explicit uint32 seed required')


@dataclass(frozen=True)
class Game:
    """Cell/trajectory identity seed; Batch owns actual constructor/action RNG."""
    stream_id:int
    battle_id:str
    seed:int
    team_indices:tuple[int,int]

    def __post_init__(self):
        object.__setattr__(self,'team_indices',tuple(self.team_indices));_seed(self.seed)
        if (type(self.stream_id) is not int or not 0<self.stream_id<2**31 or type(self.battle_id) is not str
                or not self.battle_id or len(self.team_indices)!=2 or len(set(self.team_indices))!=2
                or any(type(x) is not int or x<0 for x in self.team_indices)):
            raise ValueError('fixed original game identity/team rows required')


@dataclass(frozen=True)
class Batch:
    games:tuple[Game,...]
    constructor_seed:int
    sampling_seed:int
    gender_seed:int|None=None
    gender_domain:int|None=None
    gender_root_ids:tuple[int,...]=()

    def __post_init__(self):
        object.__setattr__(self,'games',tuple(self.games));object.__setattr__(self,'gender_root_ids',tuple(self.gender_root_ids))
        _seed(self.constructor_seed);_seed(self.sampling_seed)
        if not self.games or any(type(g) is not Game for g in self.games):raise ValueError('finite nonempty declared batch required')
        if self.gender_seed is not None:
            _seed(self.gender_seed);_seed(self.gender_domain)
            if len(self.gender_root_ids)!=len(self.games):raise ValueError('literal per-game gender root IDs required')
            for value in self.gender_root_ids:_seed(value)
        elif self.gender_domain is not None or self.gender_root_ids:raise ValueError('complete explicit gender recipe required')


@dataclass(frozen=True)
class GameRange(Sequence):
    """An ordered bank slice with the same identities as the literal smoke bank."""

    run_id: str
    first_ordinal: int
    game_count: int
    stream_start: int
    identity_seed_start: int
    team_start: int

    def __post_init__(self):
        if type(self.run_id) is not str or not self.run_id:
            raise ValueError('game range needs the declared run ID')
        for value in (self.first_ordinal, self.game_count, self.stream_start, self.identity_seed_start, self.team_start):
            _seed(value)
        if (self.game_count == 0 or not 0 < self.stream_start <= self.stream_start + self.game_count - 1 < 2**31
                or self.team_start + 2 * self.game_count > 2**31
                or self.identity_seed_start + self.game_count > 2**32):
            raise ValueError('game range exceeds the constructor or identity integer bounds')

    def __len__(self):
        return self.game_count

    def __getitem__(self, index):
        if isinstance(index, slice):
            return tuple(self[i] for i in range(*index.indices(self.game_count)))
        if index < 0:
            index += self.game_count
        if not 0 <= index < self.game_count:
            raise IndexError(index)
        team = self.team_start + 2 * index
        return Game(self.stream_start + index, f'{self.run_id}-{self.first_ordinal + index:05d}',
                    self.identity_seed_start + index, (team, team + 1))


@dataclass(frozen=True)
class CampaignBatch:
    games: GameRange
    constructor_seed: int
    sampling_seed: int
    gender_seed: int
    gender_domain: int
    gender_root_start: int

    def __post_init__(self):
        if type(self.games) is not GameRange:
            raise ValueError('campaign batch must use a game range')
        for seed in (self.constructor_seed, self.sampling_seed, self.gender_seed, self.gender_domain, self.gender_root_start):
            _seed(seed)
        if self.gender_root_start + len(self.games) > 2**32:
            raise ValueError('gender root range exceeds uint32')

    @property
    def gender_root_ids(self):
        return range(self.gender_root_start, self.gender_root_start + len(self.games))


@dataclass(frozen=True)
class Snapshot:
    iteration:int
    checkpoint:str
    checkpoint_sha256:str
    archive:str
    archive_sha256:str
    model_sha256:str

    def __post_init__(self):
        if (type(self.iteration) is not int or self.iteration < -1 or type(self.checkpoint) is not str
                or not self.checkpoint or type(self.archive) is not str or not self.archive):
            raise ValueError('immutable historical snapshot identity required')
        for value in (self.checkpoint_sha256,self.archive_sha256,self.model_sha256):c._binding(value)

    def __getitem__(self,key):return getattr(self,key)


@dataclass(frozen=True)
class EvaluationProtocol:
    """Frozen cadence and execution mode for a declared evaluation protocol."""

    protocol_sha256: str
    interval_games: int = LEGACY_EVALUATION_INTERVAL_GAMES
    execution: str = 'legacy'
    route_declaration_sha256: str | None = None

    def __post_init__(self):
        c._binding(self.protocol_sha256)
        if type(self.interval_games) is not int or self.interval_games <= 0:
            raise ValueError('positive declared evaluation interval required')
        if self.execution not in ('legacy', 'deferred'):
            raise ValueError('unknown evaluation execution mode')
        if self.route_declaration_sha256 is not None:
            c._binding(self.route_declaration_sha256)
            if not self.deferred:
                raise ValueError('S0 route stop requires deferred evaluation')

    @property
    def deferred(self):
        return self.execution == 'deferred'

    def metadata(self):
        value = dict(protocol_sha256=self.protocol_sha256, interval_games=self.interval_games,
                     progress='DECLARED_GAME_ORDINAL', attempts='RESUME_NOT_ATTEMPTED_NO_CELL_REPLAY')
        if self.deferred:
            value.update(execution='deferred', route_declaration_sha256=self.route_declaration_sha256)
        return value


@dataclass(frozen=True)
class EvaluationRequest:
    declared_games:int
    declaration_sha256:str
    protocol_sha256:str
    snapshot:Snapshot
    run_directory:Path
    checkpoint_path:Path
    archive_path:Path
    progress_callback:object=None  # Host-only, excluded from immutable binding.
    prior_completions:tuple=()  # Original journal facts, not new game dispatches.


@dataclass(frozen=True)
class EvaluationCompletion:
    cell_ordinal:int
    offset:int
    seed:int
    seat:str
    duration_seconds:float
    source_game_json:str
    source_result_sha256:str
    learner_username:str
    opponent_username:str
    protocol_path:str|None=None
    foulplay_seed:int|None=None


def _checked_evaluation_completion(receipt):
    from types import SimpleNamespace
    from .v5_foulplay import _score
    if (type(receipt) is not EvaluationCompletion or type(receipt.offset) is not int or not 0<=receipt.offset<500
            or type(receipt.cell_ordinal) is not int or receipt.seat not in ('p1','p2')
            or receipt.cell_ordinal!=2*receipt.offset+(receipt.seat=='p2')
            or type(receipt.seed) is not int or not 0<=receipt.seed<2**32
            or isinstance(receipt.duration_seconds,bool) or not isinstance(receipt.duration_seconds,Real)
            or not math.isfinite(receipt.duration_seconds) or receipt.duration_seconds<0
            or any(type(x) is not str or not x for x in (receipt.learner_username,receipt.opponent_username))):
        raise ValueError('literal completed original paired FP cell receipt required')
    game=json.loads(receipt.source_game_json)
    if _sha(game)!=receipt.source_result_sha256 or game.get('seed')!=receipt.seed:
        raise ValueError('actual completed FP source game differs')
    config=SimpleNamespace(pokezero_player=receipt.seat,pokezero_username=receipt.learner_username,
        foulplay_username=receipt.opponent_username)
    if _score(config,game) is None:raise ValueError('unknown/capped FP game cannot advance completion watchdog')
    return receipt


def _checked_completion_protocol(receipt,binding):
    """Join the literal terminal to its actual declared paired cell, not a tag."""
    if type(receipt.protocol_path) is not str or not Path(receipt.protocol_path).is_absolute():
        raise ValueError('original evaluation protocol artifact required for completion')
    blob=Path(receipt.protocol_path).read_bytes()
    if hashlib.sha256(blob).hexdigest()!=binding['protocol_sha256']:
        raise ValueError('completed cell protocol digest differs')
    protocol=json.loads(blob)
    if (type(protocol) is not dict or protocol.get('schema')!='pokezero.v5.milestone_evaluation.v1'
            or protocol.get('model_sha256')!=binding['snapshot']['model_sha256']):
        raise ValueError('completed cell snapshot model differs')
    matches=[p for p in protocol['panels'] if p['declared_games']==binding['declared_games']]
    if len(matches)!=1:raise ValueError('original exact milestone cell declaration required')
    panel=matches[0]
    if len(panel['seeds'])!=500 or len(panel['configs'])!=2:raise ValueError('complete original paired cell roster required')
    config=panel['configs'][receipt.seat=='p2']
    from .foulplay_bridge import _per_seed_foulplay_random_seed_schedule_for_offsets
    from types import SimpleNamespace
    fp_seed=_per_seed_foulplay_random_seed_schedule_for_offsets(SimpleNamespace(
        foulplay_random_seed=config['foulplay_random_seed'],seed_start=config['seed_start']),offsets=(receipt.offset,))[0]
    if (panel['seeds'][receipt.offset]!=receipt.seed
            or type(receipt.foulplay_seed) is not int or receipt.foulplay_seed!=fp_seed
            or config['pokezero_player']!=receipt.seat or config['seed_start']+receipt.offset!=receipt.seed
            or config['pokezero_username']!=receipt.learner_username or config['foulplay_username']!=receipt.opponent_username):
        raise ValueError('completed source seed/seat/cell differs from declared protocol')


def _checked_evaluation_progress(payload,expected,seen):
    if (set(payload)!=set(expected)|{'completion','status','duration_seconds'}
            or any(payload[k]!=v for k,v in expected.items())):
        raise ValueError('original open evaluation progress binding required')
    receipt=_checked_evaluation_completion(EvaluationCompletion(**payload['completion']))
    _checked_completion_protocol(receipt,expected)
    if receipt.cell_ordinal in seen or payload['status']!='COMPLETE' or payload['duration_seconds']!=receipt.duration_seconds:
        raise ValueError('replayed/mismatched evaluation completion')
    seen.add(receipt.cell_ordinal)
    return receipt


@dataclass(frozen=True)
class EvaluationDispatch:
    """An immutable CPU request, explicitly not a scientific panel outcome."""
    request:str
    request_sha256:str

    def __post_init__(self):
        if type(self.request) is not str or not self.request:
            raise ValueError('owned CPU evaluation request path required')
        c._binding(self.request_sha256)


@dataclass(frozen=True)
class EvaluationOutcome:
    """An owned immutable report receipt, or an explicit unknown disposition."""
    status:str
    report:str|None=None
    report_sha256:str|None=None
    reason:str|None=None

    def __post_init__(self):
        if self.status not in ('RESULT','UNKNOWN'):raise ValueError('evaluation RESULT or UNKNOWN required')
        if (self.report is None)!=(self.report_sha256 is None):raise ValueError('complete evaluation report receipt required')
        if self.report is not None:
            if type(self.report) is not str or not self.report:raise ValueError('owned evaluation report path required')
            c._binding(self.report_sha256)
        if self.status=='RESULT' and (self.report is None or self.reason is not None):
            raise ValueError('evaluation RESULT requires exact report receipt')
        if self.status=='UNKNOWN' and (type(self.reason) is not str or not self.reason):
            raise ValueError('evaluation UNKNOWN requires a reason')


def manifest_iteration_game_counts(manifest):
    """Count a bound declaration's rounds without expanding its campaign ranges."""
    def batch_size(batch):
        games = batch['games']
        return len(GameRange(**games)) if type(games) is dict else len(games)

    return (sum(batch_size(batch) for batch in iteration) for iteration in manifest['iterations'])


def evaluation_milestones(iteration_game_counts, interval_games):
    """Map zero-based iteration ends to their exact declared game milestones."""
    if type(interval_games) is not int or interval_games <= 0:
        raise ValueError('positive declared evaluation interval required')
    counts=tuple(iteration_game_counts)
    if not counts or any(type(count) is not int or count<=0 for count in counts):
        raise ValueError('positive declared iteration game counts required')
    total=0;milestones={}
    for iteration,count in enumerate(counts):
        end=total+count
        boundary=(total//interval_games+1)*interval_games
        if boundary<end:raise ValueError('declared iteration crosses a declared evaluation milestone')
        if boundary==end:milestones[iteration]=end
        total=end
    return milestones


@dataclass(frozen=True)
class Watchdog:
    initial_window_seconds:float
    longest_multiplier:float=5.
    backstop_seconds:float=30*24*3600.
    poll_seconds:float=1.
    terminate_grace_seconds:float=10.

    def __post_init__(self):
        for name in self.__dataclass_fields__:
            value=getattr(self,name)
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<=0:
                raise ValueError('finite positive watchdog durations required')
        if self.longest_multiplier<3 or self.backstop_seconds<10*self.initial_window_seconds:
            raise ValueError('several-longest-game stall window and distant backstop required')


LEARNER_TOKEN_BACKWARD = 'fixed-role-fp32-v1'   # the declarable learner token-backward mode (Plan.learner_token_backward)


@dataclass(frozen=True)
class Plan:
    run_id:str
    model:V5ModelConfig
    loss:V5LossConfig
    train:training.TrainConfig
    iterations:tuple[tuple[Batch|CampaignBatch,...],...]
    pool_sha256:str
    selection_seed:int
    historical_fraction:float
    historical_window:int
    max_requests:int
    watchdog:Watchdog
    checkpoint_updates:int=32
    discount:float=1.0
    evaluation:EvaluationProtocol|None=None
    # V2 self_moves: the run's actors encode (and train on) own moves and PP on their self tokens. V5ModelConfig is
    # source-pinned, so the declaration lives here: the manifest records it only when on (an off plan's declaration,
    # resume and identity are byte-identical), and every collector, export and actor load of the run follows it.
    self_moves:bool=False
    historical_anchor_slots:int=0
    train_both_seats:bool=False
    # Workstream P's set-posterior law (pokezero.posterior_law_flag): 2 or 3 when declared, None = off. Like self_moves,
    # the manifest records it only when declared, and every collector, checkpoint, export and actor load follows it.
    set_posterior_law:int|None=None
    # A declared set source (pokezero.set_source): the pin every table and both vocabularies of the run are built from,
    # None = the default. The manifest records it (with its lineage digest) only when declared.
    set_source:str|None=None
    # A declared mechanics revision (pokezero.mechanics_revision): the Showdown commit the run's engine mechanics follow,
    # None = the champion's. The manifest records it only when declared.
    mechanics_revision:str|None=None
    # A declared run's v5 calculator commitment (pokezero.declared_binding.calculator_commitment): the sha256 of the
    # calculator layer declaration its verified inputs compile to, bound here BEFORE the run so admission recompiles and
    # compares, and every later reader compares with this value, never an artifact's own. Declared runs only; recorded
    # only when present, so no undeclared manifest changes.
    v5_calc_sha256:str|None=None
    # A declared learner token-backward method (pokezero.v2_fused_state.FIXED_ROLE_FP32), the gradient method the run
    # trains with from its FIRST update: every launch of the run, fresh or resumed, must use it from the scratch
    # initializer (v2_fused.check_declared_token_backward). None = unspecified (an undeclared run may still adopt it at a
    # committed cut). Compact plans only, since the fused route alone enforces it; recorded only when declared.
    learner_token_backward:str|None=None
    # Declared learner options of the fused route, each recorded only when declared, compact plans only, and stated by
    # every launch (v2_fused_state.check_declared_learner_options). None = undeclared, exactly as before.
    lr_trunk:str|None=None                    # 'wsd': warmup, then the constant peak, with no horizon (--lr-trunk)
    fork_tail_end_lr:float|None=None          # a linear tail's non-zero floor (--fork-linear-tail)
    learner_matmul_precision:str|None=None    # 'highest' or 'high' (run_manifest; --learner-matmul-precision)
    # A weighted mixture of set sources (pokezero.set_source_mixture.SetSourceMixture), exclusive with set_source.
    set_source_mixture:object|None=None
    # A declared opponent pool (pokezero.opponent_pool): a named slot rule and its frozen outsiders, bound by digest.
    # None = the original rule. Compact plans only; recorded only when declared.
    opponent_pool:OpponentPool|None=None
    pool_addressing:str="global"
    smoke:bool=False
    continuous_schedule:multimeta_trunk.PowerSchedule|None=None
    row_permutation_seed:int|None=None
    checkpoint_retention:multimeta_trunk.CheckpointRetention|None=None

    mixture_calc:str|None=None

    def __post_init__(self):
        # The mixture and learner-option checks are written out here, never in a wrapper around this method: the reviewed
        # guard approval in tests/test_v6_contract.py commits to this method's source.
        set_source=self.set_source   # the set source the single-source checks below read
        if self.set_source_mixture is not None:
            from .set_source_mixture import check as check_mixture
            mixture=check_mixture(self.set_source_mixture,context='plan')
            if self.set_source is not None:
                raise ValueError('plan: a set-source mixture and a set source are exclusive')
            if self.mechanics_revision is None:
                raise ValueError('plan: a set-source mixture needs its one declared mechanics revision')
            from .mixture_layers import calc_fields
            if calc_fields(self) and (self.model.width!=512 or type(self.model.dropout) is not float
                    or self.model.dropout!=0.0 or self.learner_token_backward!=LEARNER_TOKEN_BACKWARD
                    or self.learner_matmul_precision!='highest' or self.model.arm=='D'):
                raise ValueError('plan: mixture calculator requires the fixed Arm-2 learner')
            if self.set_posterior_law is not None and (type(self.set_posterior_law) is not int
                    or self.set_posterior_law!=3 or self.self_moves is not True):
                raise ValueError('plan: mixture set_posterior_law requires version 3 and self_moves')
            set_source=mixture.formats[0].set_source   # every format is a declared source: the first stands for them
        elif self.mixture_calc is not None:
            raise ValueError('plan: mixture calculator requires a mixture')
        if type(self.self_moves) is not bool:raise ValueError('explicit bool self_moves required')
        from .set_source import check as check_set_source
        check_set_source(set_source,context='plan')
        from .mechanics_revision import check as check_mechanics,require_supported
        check_mechanics(self.mechanics_revision,context='plan')
        require_supported(set_source,self.mechanics_revision,context='plan')
        if self.v5_calc_sha256 is not None:
            if set_source is None and self.mechanics_revision is None:
                raise ValueError('plan: v5_calc_sha256 is declared only beside a set source or mechanics revision')
            if (type(self.v5_calc_sha256) is not str or len(self.v5_calc_sha256)!=64
                    or any(c not in '0123456789abcdef' for c in self.v5_calc_sha256)):
                raise ValueError('plan: v5_calc_sha256 is a sha256 hex str')
        from .posterior_law_flag import check as check_law
        check_law(self.set_posterior_law,context='plan')
        if type(self.train_both_seats) is not bool:raise ValueError('explicit bool train_both_seats required')
        if (type(self.historical_anchor_slots) is not int or self.historical_anchor_slots not in (0,8)
                or self.historical_anchor_slots and self.historical_window!=32):
            raise ValueError('log-spaced history reserves eight of 32 opponent slots')
        object.__setattr__(self,'iterations',tuple(tuple(x) for x in self.iterations))
        _seed(self.selection_seed);c._binding(self.pool_sha256)
        if isinstance(self.discount,bool) or not isinstance(self.discount,Real) or not math.isfinite(self.discount) or not 0<=self.discount<=1:
            raise ValueError('finite explicit discount in0..1 required')
        object.__setattr__(self,'discount',float(self.discount))
        if (type(self.run_id) is not str or not self.run_id or type(self.model) is not V5ModelConfig
                or type(self.loss) is not V5LossConfig or type(self.train) is not training.TrainConfig
                or self.loss.arm!=self.model.arm or type(self.watchdog) is not Watchdog
                or not self.iterations or any(not x or any(type(b) not in (Batch, CampaignBatch) for b in x) for x in self.iterations)):
            raise ValueError('explicit same-arm scratch model/loss/trainer and finite declaration required')
        if self.set_source_mixture is not None:
            if self.model.arm=='D':
                raise ValueError('plan: a set-source mixture cannot declare arm D')
            self.set_source_mixture.check_model(self.model,context='plan')
        if (self.model.value_hidden,self.model.value_bins)!=((512,512),101):
            raise ValueError('declared trunk shape outside RUN_SHAPES or Phase C value head differs')
        declared_run_shape(self.model)
        if not self.compact and run_shape(self.model)!=ORIGINAL_RUN_SHAPE:
            raise ValueError('literal banks require the original Phase C 512x3 shape')
        if self.model.arm!='A' and (self.model.value_sigma_ratio!=.75 or self.loss.entropy_coefficient<=0
                or self.loss.uniform_kl_coefficient<=0 or self.loss.auxiliary_weight<=0):
            raise ValueError('declared Phase C HL-Gauss sigma/entropy/uniform-KL/auxiliary treatment required')
        if (type(self.historical_window) is not int or self.historical_window<=0
                or type(self.max_requests) is not int or self.max_requests<=0
                or type(self.checkpoint_updates) is not int or self.checkpoint_updates<=0
                or isinstance(self.historical_fraction,bool) or not isinstance(self.historical_fraction,(int,float))
                or not math.isfinite(self.historical_fraction) or not 0<=self.historical_fraction<=1
                or (self.model.arm=='A')!=(self.historical_fraction==0)):
            raise ValueError('declared A selfplay or treatment historical mixture/window required')
        if self.compact:
            ordinal = stream_end = team_end = 0
            for iteration in self.iterations:
                for batch in iteration:
                    if type(batch) is not CampaignBatch:
                        raise ValueError('campaign declarations require ranges in every batch')
                    games = batch.games
                    if (games.run_id != self.run_id or games.first_ordinal != ordinal
                            or games.stream_start < stream_end or games.team_start < team_end):
                        raise ValueError('campaign ranges must be ordered and cannot reuse roots or teams')
                    ordinal += len(games)
                    stream_end = games.stream_start + len(games)
                    team_end = games.team_start + 2 * len(games)
        else:
            if any(type(batch) is not Batch for iteration in self.iterations for batch in iteration):
                raise ValueError('literal declarations require literal batches throughout')
            games=self.games
            if (len({g.stream_id for g in games})!=len(games) or len({g.battle_id for g in games})!=len(games)
                    or len({t for g in games for t in g.team_indices})!=2*len(games)):
                raise ValueError('one fixed ordered bank, no reused roots/teams required')
        if self.evaluation is not None:
            if type(self.evaluation) is not EvaluationProtocol:raise ValueError('typed evaluation protocol required')
            self.evaluation_milestones()
        if self.learner_token_backward is not None:
            # The one declarable mode, v2_fused_state.FIXED_ROLE_FP32, spelled here so this module imports nothing new
            # (tests/test_v5_run_token_backward pins the two spellings equal).
            if type(self.learner_token_backward) is not str or self.learner_token_backward!=LEARNER_TOKEN_BACKWARD:
                raise ValueError(f'plan: learner_token_backward is exactly {LEARNER_TOKEN_BACKWARD!r} when declared')
            if not self.compact:
                raise ValueError('plan: a declared learner token backward requires a compact plan (the fused route)')
        # The fused route's declared learner options; an undeclared plan passes untouched.
        names=('lr_trunk','fork_tail_end_lr','learner_matmul_precision','set_source_mixture')
        declared=[name for name in names if getattr(self,name) is not None]
        if declared:
            if not self.compact:
                raise ValueError(f"plan: {', '.join(declared)} requires a compact plan (the fused route)")
            from .run_manifest import check_learner_matmul_precision
            check_learner_matmul_precision(self.learner_matmul_precision,context='plan')
            if self.learner_matmul_precision=='high' and self.learner_token_backward is not None:
                raise ValueError("plan: the fixed learner token backward requires learner_matmul_precision 'highest'")
            if self.lr_trunk is not None:
                from .v2_campaign_schedule import LR_TRUNK
                if type(self.lr_trunk) is not str or self.lr_trunk!=LR_TRUNK:
                    raise ValueError(f'plan: lr_trunk is exactly {LR_TRUNK!r} when declared')
                if self.fork_tail_end_lr is not None:
                    raise ValueError('plan: a stable trunk and a linear tail are separate runs; declare one')
            if self.fork_tail_end_lr is not None and (type(self.fork_tail_end_lr) is not float
                    or not math.isfinite(self.fork_tail_end_lr) or self.fork_tail_end_lr<=0):
                raise ValueError('plan: fork_tail_end_lr is a finite float above zero when declared')
        multimeta_trunk.check_plan(self)
        _check_opponent_pool(self)

    def evaluation_milestones(self):
        if self.evaluation is None:
            return {}
        counts = (sum(len(batch.games) for batch in batches) for batches in self.iterations)
        return evaluation_milestones(counts, self.evaluation.interval_games)

    @property
    def compact(self):
        return type(self.iterations[0][0]) is CampaignBatch

    @cached_property
    def game_offsets(self):
        return tuple(accumulate((sum(len(batch.games) for batch in iteration) for iteration in self.iterations), initial=0))

    @property
    def games(self):
        if self.compact:
            raise ValueError('campaign games are available one batch at a time')
        return tuple(g for iteration in self.iterations for batch in iteration for g in batch.games)

    def manifest(self):
        value=dict(schema=SCHEMA,run_id=self.run_id,model=self.model.metadata(),loss=self.loss.metadata(),
            train=training.train_config_metadata(self.train),iterations=[[asdict(b) for b in x] for x in self.iterations],pool_sha256=self.pool_sha256,
            selection_seed=self.selection_seed,historical_fraction=self.historical_fraction,historical_window=self.historical_window,
            max_requests=self.max_requests,watchdog=asdict(self.watchdog),checkpoint_updates=self.checkpoint_updates,discount=self.discount,
            contract_sha256=_sha(c.contract_descriptor()),opponent_rule='UNIFORM_RECENT_PAST_SNAPSHOTS_NO_OUTCOME_ADAPTATION',
            initial_history='EMPTY_POOL_EXPLICIT_SELFPLAY',actor='RAW_POLICY',
            game_seed_scope='TRAJECTORY_IDENTITY_ONLY_BATCH_CONSTRUCTOR_AND_SAMPLING_SEEDS_DRIVE_RNG',scientific_qualification=False)
        if self.evaluation is not None:value['evaluation']=self.evaluation.metadata()
        if self.self_moves:value['self_moves']=True
        if self.set_source_mixture is None and self.set_posterior_law is not None:   # the version and its law hash (derived; written only when declared)
            from .posterior_law_flag import run_declaration,write_declaration
            write_declaration(value,*run_declaration(self.set_posterior_law,self.set_source))
        if self.set_source is not None:   # the pin and its lineage digest (derived; written only when declared)
            from .set_source import write_declaration as write_set_source
            write_set_source(value,self.set_source)
        if self.mechanics_revision is not None:   # written only when declared
            from .mechanics_revision import write_declaration as write_mechanics
            write_mechanics(value,self.mechanics_revision)
        if self.v5_calc_sha256 is not None:value['v5_calc_sha256']=self.v5_calc_sha256   # declared runs only
        if self.learner_token_backward is not None:value['learner_token_backward']=self.learner_token_backward   # declared only
        value.update(multimeta_trunk.manifest_options(self))
        if self.lr_trunk is not None:value['lr_trunk']=self.lr_trunk
        if self.fork_tail_end_lr is not None:value['fork_tail_end_lr']=self.fork_tail_end_lr
        if self.learner_matmul_precision is not None:
            from .run_manifest import write_learner_matmul_precision
            write_learner_matmul_precision(value,self.learner_matmul_precision)
        if self.pool_addressing != 'global' or self.smoke is not False:
            if self.set_source_mixture is None or self.pool_addressing not in ('global', 'packed') or type(self.smoke) is not bool:
                raise ValueError('packed pools and smoke are explicit mixture options')
            if self.pool_addressing == 'packed':value['pool_addressing']='packed'
            if self.smoke:value['smoke']=True
        if self.set_source_mixture is not None:   # the whole mixture and its digest
            from .set_source_mixture import write_declaration as write_mixture
            from .mixture_layers import fields,calc_fields
            value.update(calc_fields(self))
            write_mixture(value,self.set_source_mixture)
            value.update(fields(self.set_source_mixture,self.mechanics_revision,self.set_posterior_law))
        if self.train_both_seats:value['train_both_seats']=True
        if self.historical_anchor_slots:
            rule = ('UNIFORM_24_RECENT_8_EXACT_LOG_AGE_SLOTS_ELSE_CURRENT_AFTER_WARMUP'
                    if self.compact else 'UNIFORM_24_RECENT_8_LOG_AGE_PAST_SNAPSHOTS_NO_OUTCOME_ADAPTATION')
            value.update(historical_anchor_slots=self.historical_anchor_slots,
                         opponent_rule=rule)
        if self.opponent_pool is not None:   # written only when declared
            value.update(opponent_pool=self.opponent_pool.metadata(),opponent_rule=self.opponent_pool.spec.opponent_rule)
        return value


def _check_opponent_pool(plan):
    """What a declared opponent pool needs of its plan. Plan.__post_init__ calls it last, after its other checks."""
    pool = plan.opponent_pool
    if pool is None:
        return
    if type(pool) is not OpponentPool:
        raise ValueError('plan: typed opponent pool required')
    if not plan.compact:
        raise ValueError('plan: a declared opponent pool requires a compact plan (the fused route)')
    if not plan.historical_fraction:
        raise ValueError('plan: a declared opponent pool requires historical games')
    if plan.historical_anchor_slots:
        raise ValueError('plan: an opponent pool and historical_anchor_slots are exclusive')
    if plan.historical_window != pool.spec.slots:
        raise ValueError(f'plan: opponent pool {pool.rule} needs historical_window {pool.spec.slots}')
    pool.check_model(_sha(plan.model.metadata()))


def _publish(path,blob):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,prefix='.pending-',delete=False) as stream:
        temporary=Path(stream.name);stream.write(blob);stream.flush();os.fsync(stream.fileno())
    os.link(temporary,path);temporary.unlink();path.chmod(0o444)


class Store:
    def __init__(self,path,plan,*,resume=False):
        self._journal_lock=threading.RLock()
        self.path=Path(path);self.plan=plan;self.path.mkdir(parents=True,exist_ok=True)
        declaration=self.path/'declaration.json';blob=_json(plan.manifest()).encode()
        if resume:
            # Earlier declarations omitted discount and used exactly1.0. Accept
            # only that identical historical recipe; never rewrite its bytes.
            legacy=plan.manifest();legacy.pop('discount')
            compatible=plan.discount==1.0 and declaration.is_file() and declaration.read_bytes()==_json(legacy).encode()
            if not declaration.is_file() or declaration.read_bytes()!=blob and not compatible:
                raise ValueError('original immutable run declaration required')
        else:
            if any(self.path.iterdir()):raise FileExistsError('fresh run directory required')
            _publish(declaration,blob)
        self.events=[];previous=None
        for index,path in enumerate(sorted((self.path/'journal').glob('*.json'))):
            event=json.loads(path.read_text());digest=event.pop('sha256',None)
            if path.name!=f'{index:09d}.json' or event['sequence']!=index or event['previous']!=previous or _sha(event)!=digest:
                raise ValueError('original ordered run journal changed')
            event['sha256']=digest;self.events.append(event);previous=digest
        if not self.events:self.emit('RUN_STARTED',declaration_sha256=_sha(json.loads(declaration.read_bytes())))
        if (self.events[0]['kind']!='RUN_STARTED'
                or self.events[0]['payload'].get('declaration_sha256')!=_sha(json.loads(declaration.read_bytes()))):
            raise ValueError('RUN_STARTED original declaration binding differs')

    def emit(self,kind,**payload):
        with self._journal_lock:return self._emit(kind,**payload)

    def _emit(self,kind,**payload):
        event=dict(sequence=len(self.events),previous=self.events[-1]['sha256'] if self.events else None,
            time=time.time(),kind=kind,payload=payload)
        event['sha256']=_sha(event)
        _publish(self.path/'journal'/f'{len(self.events):09d}.json',_json(event).encode())
        self.events.append(event);return event

    def matching(self,kind,**fields):
        with self._journal_lock:
            return [event['payload'] for event in self.events if event['kind']==kind
                and all(event['payload'].get(key)==value for key,value in fields.items())]

    def resolve(self,relative,digest):
        path=(self.path/relative).resolve()
        actual=path/'metadata.json' if path.is_dir() else path
        if not path.is_relative_to(self.path.resolve()) or not actual.is_file() or _file_sha(actual)!=digest:
            raise ValueError('immutable run artifact changed/missing')
        return path

    def artifact(self,relative,blob,*,kind,**facts):
        path=(self.path/relative).resolve()
        if not path.is_relative_to(self.path.resolve()):raise ValueError('owned run artifact path required')
        _publish(path,blob)
        value=dict(path=relative,sha256=_file_sha(path),**facts)
        self.emit(kind,**value);return value

    def checkpoint(self,runtime,*,iteration):
        if type(runtime.self_moves) is not bool or runtime.self_moves!=self.plan.self_moves:
            raise ValueError('checkpoint runtime self_moves differs from the plan')
        relative=f'artifacts/train-{iteration}-{uuid.uuid4().hex}.pt';path=self.path/relative;path.parent.mkdir(exist_ok=True)
        receipt=training.save_checkpoint(path,runtime);path.chmod(0o444)
        value=dict(iteration=iteration,path=relative,sha256=receipt['sha256'],steps=runtime.steps,rows=runtime.rows,
            **(dict(encoding_receipt=receipt['encoding_receipt']) if 'encoding_receipt' in receipt else {}))
        self.emit('CHECKPOINT',**value);return value

    def checkpoint_provenance(self,checkpoint):
        from .checkpoint_self_moves import run_checkpoint
        _,actual,proof=run_checkpoint(self.path,checkpoint['path'],checkpoint['sha256'],iteration=checkpoint['iteration'])
        if actual!=self.plan.self_moves:raise ValueError('checkpoint self_moves differs from the plan')
        return proof

    def snapshot(self,checkpoint,*,iteration):
        from gpu_engine import v5_model
        if getattr(self.plan,'set_source',None) is not None or getattr(self.plan,'mechanics_revision',None) is not None:
            # a declared run's arguments are checked before anything is read or named from them
            if type(checkpoint) is not dict:
                raise ValueError(f'declared run snapshot: checkpoint record must be an exact dict, not {type(checkpoint).__name__}')
            if (type(iteration) is not int or type(checkpoint.get('iteration')) is not int
                    or type(checkpoint.get('path')) is not str or type(checkpoint.get('sha256')) is not str):
                raise ValueError(f"declared run snapshot: the checkpoint record's iteration {checkpoint.get('iteration')!r} "
                                 f'is not the snapshot iteration {iteration!r}')
        path=self.resolve(checkpoint['path'],checkpoint['sha256'])
        relative=f'artifacts/actor-{iteration}-{uuid.uuid4().hex}.npz'
        expect={f'expected_{n}':getattr(self.plan,n,None) for n in ('set_source','mechanics_revision','v5_calc_sha256')
            if getattr(self.plan,n,None) is not None}   # the run's declarations (none: exactly as before)
        if getattr(self.plan,'set_source',None) is not None or getattr(self.plan,'mechanics_revision',None) is not None:
            expect['expected_set_posterior_law']=getattr(self.plan,'set_posterior_law',None)   # a declared run's law
            record_iteration=checkpoint['iteration']   # (its type and the snapshot iteration's are checked above)
            if record_iteration!=iteration:
                raise ValueError(f"declared run snapshot: the checkpoint record's iteration {record_iteration!r} "
                                 f'is not the snapshot iteration {iteration!r}')
            if iteration==-1 and (getattr(self.plan,'v5_calc_sha256',None) is not None
                                  or getattr(self.plan,'set_posterior_law',None) is not None):
                # The run's own untrained initializer predates the calculator and law it trains with: proved here from
                # this run's journal (bound to this plan's declaration), never from a caller's value.
                from gpu_engine import layer_provenance
                expect['pre_layer']=layer_provenance.of_initializer_checkpoint(self.path,checkpoint,
                    expected_declaration_sha256=_sha(self.plan.manifest()))
        metadata=v5_model.export(path,self.path/relative,expected_checkpoint_sha256=checkpoint['sha256'],enable_v5=True,
            self_moves=self.plan.self_moves,off_provenance=self.checkpoint_provenance(checkpoint),**expect)
        if self.plan.evaluation is not None and self.plan.evaluation.deferred:
            from .v5_deferred_evaluation import sync_actor
            sync_actor(self.path / relative)
        (self.path/relative).chmod(0o444)
        value=Snapshot(iteration=iteration,checkpoint=checkpoint['path'],checkpoint_sha256=checkpoint['sha256'],
            archive=relative,archive_sha256=metadata['weights_archive_sha256'],model_sha256=_sha(self.plan.model.metadata()))
        self.emit('SNAPSHOT',**asdict(value));return value


def opponent_history(plan,current,past,*,warmup_floor=None):
    """Select the same bounded bank for construction, assignment and retention."""
    pool=getattr(plan,'opponent_pool',None)
    if pool is not None:return pool.select(current,past,warmup_floor=warmup_floor)
    slots=getattr(plan,'historical_anchor_slots',0)
    compact = getattr(plan, 'compact', False)
    if not slots and not compact:return tuple(past[-plan.historical_window:])
    recent_count=plan.historical_window-slots
    if compact:
        floor = 0 if warmup_floor is None else warmup_floor
        start = bisect_left(past, floor, key=attrgetter('iteration'))
        recent = max(start, len(past) - recent_count)
        anchors = []
        for slot in range(slots, 0, -1):
            target = current.iteration - plan.historical_window * 2**slot
            index = bisect_left(past, target, lo=start, hi=recent, key=attrgetter('iteration'))
            anchors.append(past[index] if index < recent and past[index].iteration == target else None)
        return (*anchors, *past[recent:])
    older=list(past[:-recent_count]);chosen=[]
    for slot in range(1,min(slots,len(older))+1):
        target=current.iteration-plan.historical_window*(2**slot)
        index=min(range(len(older)),key=lambda i:(abs(older[i].iteration-target),older[i].iteration))
        chosen.append(older.pop(index))
    return (*sorted(chosen,key=lambda item:item.iteration),*past[-recent_count:])


def assignment(plan,game,ordinal,current,past,*,history=None):
    """Stateless declared-seed selection, independent of outcomes and compaction."""
    digest=hashlib.sha256(_json([plan.selection_seed,game.stream_id,ordinal]).encode()).digest()
    draw=int.from_bytes(digest[:8],'big')/2**64
    if history is None:history=opponent_history(plan,current,past)
    use=plan.model.arm!='A' and bool(history) and draw<plan.historical_fraction
    selected=history[int.from_bytes(digest[8:16],'big')%len(history)] if use else None
    opponent=selected if selected is not None else current
    return dict(stream_id=game.stream_id,learner_side=ordinal%2,opponent=opponent,
        opponent_kind='HISTORICAL' if selected is not None else 'SELFPLAY',selection_digest=digest.hex())


def require_treatment_ready(plan,backend):
    if plan.model.arm=='D':
        checker=getattr(backend,'require_teacher',None)
        if checker is None:raise MissingDependency('D current-root public-world materializer/teacher is not integrated')
        checker()  # Must refuse missing materializer before any actual construction.


class Progress:
    def __init__(self,policy,*,started=None):
        self.policy=policy;self.started=time.monotonic() if started is None else started
        self.last=self.started;self.longest=0.;self.completed=0

    def completed_game(self,duration):
        if not math.isfinite(duration) or duration<0:raise ValueError('actual per-game completion time required')
        self.completed+=1;self.longest=max(self.longest,duration);self.last=time.monotonic()

    def check(self):
        now=time.monotonic()
        if now-self.started>self.policy.backstop_seconds:raise TimeoutError('distant total-time backstop')
        window=max(self.policy.initial_window_seconds,self.policy.longest_multiplier*self.longest)
        if now-self.last>window:raise TimeoutError('no actual completed game within adaptive stall window')


def learning_rate_window(plan,iteration):
    """Progress uses every DECLARED game ordinal, never accepted/cache rows."""
    if type(plan) is not Plan or type(iteration) is not int or not 0<=iteration<len(plan.iterations):
        raise ValueError('original declared iteration required for schedule window')
    offsets = plan.game_offsets
    return training.DeclaredGameWindow(offsets[iteration], offsets[iteration + 1], offsets[-1])


def _evaluation_binding(store,snapshot):
    milestones=store.plan.evaluation_milestones()
    if snapshot.iteration not in milestones:raise ValueError('evaluation requires exact declared milestone snapshot')
    return dict(iteration=snapshot.iteration,declared_games=milestones[snapshot.iteration],
        declaration_sha256=_sha(json.loads((store.path/'declaration.json').read_bytes())),
        protocol_sha256=store.plan.evaluation.protocol_sha256,snapshot=asdict(snapshot))


def _evaluation_request(store,snapshot):
    binding=_evaluation_binding(store,snapshot)
    checkpoint=store.resolve(snapshot.checkpoint,snapshot.checkpoint_sha256)
    archive=store.resolve(snapshot.archive,snapshot.archive_sha256)
    if snapshot.model_sha256!=_sha(store.plan.model.metadata()):raise ValueError('evaluation snapshot model namespace differs')
    return EvaluationRequest(binding['declared_games'],binding['declaration_sha256'],binding['protocol_sha256'],
        snapshot,store.path.resolve(),checkpoint,archive)


def _checked_evaluation_start(store,event):
    payload=event['payload'];iteration=payload.get('iteration');sequence=event['sequence']
    if store.plan.evaluation is None:raise ValueError('evaluation progress requires opted-in original plan')
    prior=[e for e in store.events if e['sequence']<sequence]
    snapshots=[e['payload'] for e in prior if e['kind']=='SNAPSHOT' and e['payload'].get('iteration')==iteration]
    if len(snapshots)!=1:raise ValueError('original prior milestone snapshot required')
    snapshot=Snapshot(**snapshots[0]);binding=_evaluation_binding(store,snapshot)
    expected=dict(**binding,evaluation_sha256=_sha(binding))
    if payload!=expected:raise ValueError('original evaluation start binding differs')
    checkpoints=[e for e in prior if e['kind']=='CHECKPOINT' and e['payload'].get('iteration')==iteration
        and e['payload'].get('path')==snapshot.checkpoint and e['payload'].get('sha256')==snapshot.checkpoint_sha256]
    if len(checkpoints)!=1:raise ValueError('evaluation snapshot requires original prior checkpoint')
    if store.matching('RUN_STARTED')!=[dict(declaration_sha256=binding['declaration_sha256'])]:
        raise ValueError('original accepted evaluation run declaration required')
    milestones=store.plan.evaluation_milestones()
    for earlier in (i for i in milestones if i<iteration):
        if not any(e['kind'] in ('EVALUATION_RESULT','EVALUATION_UNKNOWN','EVALUATION_DISPATCHED') and e['payload'].get('iteration')==earlier for e in prior):
            raise ValueError('evaluation milestone order differs')
    _evaluation_request(store,snapshot)
    return expected


def _checked_evaluation_dispatch(store,snapshot,dispatch):
    if type(dispatch) is not EvaluationDispatch:
        raise ValueError('typed original CPU evaluation dispatch required')
    path=store.resolve(dispatch.request,dispatch.request_sha256)
    from .v5_deferred_evaluation import checked_dispatch_document
    request=_evaluation_request(store,snapshot)
    key=_sha(_evaluation_binding(store,snapshot))
    prior=tuple(EvaluationCompletion(**x['completion']) for x in store.matching('EVALUATION_GAME_END',evaluation_sha256=key))
    checked_dispatch_document(json.loads(path.read_bytes()),replace(request,prior_completions=prior))
    return dispatch


def _evaluation_history(store):
    """Verify panel attempts; an interrupted panel keeps its untouched suffix."""
    declaration_sha256=_sha(json.loads((store.path/'declaration.json').read_bytes()))
    if store.matching('RUN_STARTED')!=[dict(declaration_sha256=declaration_sha256)]:
        raise ValueError('original accepted run declaration binding required')
    milestones=store.plan.evaluation_milestones()
    starts={};closed={};published={};completed={};dispatched=set()
    for event in store.events:
        if event['kind']=='SNAPSHOT':
            snapshot=Snapshot(**event['payload'])
            if snapshot.iteration in published:raise ValueError('one original snapshot per iteration required')
            published[snapshot.iteration]=snapshot
        if event['kind']=='ITERATION_COMPLETE' and event['payload'].get('iteration') in milestones:
            iteration=event['payload']['iteration']
            if iteration not in published or _sha(_evaluation_binding(store,published[iteration])) not in set(closed)|dispatched:
                raise ValueError('milestone iteration completed without an attempted evaluation disposition')
        if event['kind'] not in ('EVALUATION_STARTED','EVALUATION_RESUMED','EVALUATION_RESULT','EVALUATION_UNKNOWN','EVALUATION_GAME_END','EVALUATION_DISPATCHED'):continue
        if store.plan.evaluation is None:raise ValueError('evaluation journal requires original opted-in declaration')
        payload=event['payload'];iteration=payload.get('iteration')
        if iteration not in published:raise ValueError('evaluation requires one original published snapshot')
        snapshot=published[iteration];binding=_evaluation_binding(store,snapshot)
        expected=dict(**binding,evaluation_sha256=_sha(binding))
        if {key:payload.get(key) for key in expected}!=expected:
            raise ValueError('original evaluation snapshot/protocol/declaration binding changed')
        key=expected['evaluation_sha256']
        if event['kind']=='EVALUATION_STARTED':
            if key in starts or set(payload)!=set(expected):raise ValueError('evaluation attempt replay/extra fields')
            starts[key]=_checked_evaluation_start(store,event)
        elif event['kind']=='EVALUATION_RESUMED':
            if (key not in starts or payload!=starts[key]
                    or key in dispatched or key in closed and closed[key].status!='UNKNOWN'):
                raise ValueError('only an unfinished original evaluation can resume')
            closed.pop(key,None)
        elif event['kind']=='EVALUATION_DISPATCHED':
            if key not in starts or key in closed or key in dispatched or set(payload)!=set(expected)|{'dispatch'}:
                raise ValueError('one original durable CPU panel dispatch required')
            _checked_evaluation_dispatch(store,snapshot,EvaluationDispatch(**payload['dispatch']))
            dispatched.add(key)
        elif event['kind']=='EVALUATION_GAME_END':
            if key not in starts or key in closed or key in dispatched:
                raise ValueError('evaluation completion requires open original attempt')
            _checked_evaluation_progress(payload,starts[key],completed.setdefault(key,set()))
        else:
            if key not in starts or key in closed or key in dispatched or set(payload)!=set(expected)|{'outcome'}:
                raise ValueError('evaluation result requires one durable original attempt')
            outcome=EvaluationOutcome(**payload['outcome'])
            if event['kind']!='EVALUATION_'+outcome.status:raise ValueError('evaluation disposition differs')
            if outcome.report is not None:store.resolve(outcome.report,outcome.report_sha256)
            closed[key]=outcome
    return closed


def _evaluate_snapshot(store,snapshot,hook):
    """Accept a result or durable external dispatch; only RESULT is a score."""
    binding=_evaluation_binding(store,snapshot);key=_sha(binding)
    outcomes=[e['payload']['outcome']for e in store.events
        if e['kind'] in ('EVALUATION_RESULT','EVALUATION_UNKNOWN') and e['payload'].get('evaluation_sha256')==key]
    if outcomes and outcomes[-1]['status']=='RESULT':return True
    queued=store.matching('EVALUATION_DISPATCHED',evaluation_sha256=key)
    if queued:
        if len(queued)!=1:raise ValueError('CPU panel dispatch replayed')
        _checked_evaluation_dispatch(store,snapshot,EvaluationDispatch(**queued[0]['dispatch']))
        return True
    request=_evaluation_request(store,snapshot)
    bound=dict(**binding,evaluation_sha256=key)
    store.emit('EVALUATION_RESUMED' if store.matching('EVALUATION_STARTED',evaluation_sha256=key) else 'EVALUATION_STARTED',**bound)
    completed={e['completion']['cell_ordinal']:EvaluationCompletion(**e['completion'])for e in
        store.matching('EVALUATION_GAME_END',evaluation_sha256=key)}
    carried=set(completed);delivered=set()
    def actual_completion(receipt):
        _checked_evaluation_completion(receipt)
        _checked_completion_protocol(receipt,bound)
        if receipt.cell_ordinal in completed:
            if completed[receipt.cell_ordinal]!=receipt:raise ValueError('completed evaluation source changed on resume')
            if receipt.cell_ordinal not in carried or receipt.cell_ordinal in delivered:
                raise ValueError('completed evaluation cell replayed')
            delivered.add(receipt.cell_ordinal)
            return  # The stored panel ledger is delivered again, never its game.
        store.emit('EVALUATION_GAME_END',**bound,status='COMPLETE',duration_seconds=receipt.duration_seconds,
            completion=asdict(receipt))
        completed[receipt.cell_ordinal]=receipt
    request=replace(request,progress_callback=actual_completion,prior_completions=tuple(completed.values()))
    try:
        outcome=hook(request)
        if type(outcome) not in (EvaluationOutcome,EvaluationDispatch):raise ValueError('typed evaluation outcome or dispatch required')
        # The callback cannot replace its published input or return a foreign
        # output receipt. Snapshot metadata itself stays the original object.
        if _evaluation_binding(store,snapshot)!=binding:raise ValueError('evaluation input metadata changed during callback')
        _evaluation_request(store,snapshot)
        if type(outcome) is EvaluationDispatch:_checked_evaluation_dispatch(store,snapshot,outcome)
        elif outcome.report is not None:store.resolve(outcome.report,outcome.report_sha256)
    except Exception as error:
        outcome=EvaluationOutcome('UNKNOWN',reason=type(error).__name__+': '+str(error))
    if type(outcome) is EvaluationDispatch:
        store.emit('EVALUATION_DISPATCHED',**bound,dispatch=asdict(outcome))
        return True
    store.emit('EVALUATION_'+outcome.status,**bound,outcome=asdict(outcome))
    return outcome.status=='RESULT'


def _journal_diagnostics(value):
    """Keep accepted-update diagnostics JSON-safe without inventing a value.

    A diagnostic can overflow even when an update is otherwise accepted. Its
    kind and sign remain explicit; optimizer state and strict journal encoding
    are untouched. Finite values, identities and collection order are retained.
    """
    if isinstance(value,float) and not math.isfinite(value):
        return dict(kind='NONFINITE_DIAGNOSTIC',
            classification='NAN' if math.isnan(value) else 'INFINITY',
            sign='negative' if math.copysign(1.,value)<0 else 'positive')
    if isinstance(value,dict):
        return {key:_journal_diagnostics(item) for key,item in value.items()}
    if isinstance(value,list):return [_journal_diagnostics(item) for item in value]
    if isinstance(value,tuple):return tuple(_journal_diagnostics(item) for item in value)
    return value


@dataclass
class PendingCache:
    """Background data work; publication happens only on the owner thread."""
    future: object
    publish: object

    def result(self,*,check_progress=None):
        from concurrent.futures import TimeoutError
        while not self.future.done():
            if check_progress is not None:check_progress()
            try:self.future.result(timeout=.25)
            except TimeoutError:
                # A finished worker can itself have raised TimeoutError. It
                # remains a failure, not another unfinished wait to retry.
                if self.future.done():break
        if check_progress is not None:check_progress()
        return self.publish(self.future.result())


def run(plan,path,*,backend,**kwargs):
    try:return _run(plan,path,backend=backend,**kwargs)
    finally:
        close=getattr(backend,'close',None)
        if close is not None:close()


def _run(plan,path,*,backend,resume=False,enable_v5=False,evaluation_hook=None,measure_timings=False,iteration_policy_lag=0):
    """Bounded collect/cache/train iterations, with explicit original RNG resume.

    Backend collects only fixed supplied batches and writes a genuine v5 cache;
    no outcome-dependent allocation exists. An explicitly declared external
    milestone hook records its result; it never promotes or retunes an arm.
    """
    if getattr(plan,'mechanics_revision',None) is not None:
        raise MissingDependency(f"a plan declaring mechanics revision {plan.mechanics_revision} trains on the V2 fused route only")
    if getattr(plan,'set_source',None) is not None:
        # The v5 trainer's checkpoints and snapshots do not record a set source; a declared run trains on the V2 fused
        # route (gpu_engine.v2_fused), whose trainer, checkpoints and archives carry it.
        raise MissingDependency(f"a plan declaring set source '{plan.set_source}' trains on the V2 fused route only")
    if type(measure_timings)is not bool:raise ValueError('explicit runtime timing choice required')
    if type(iteration_policy_lag)is not int or iteration_policy_lag not in (0,1):
        raise ValueError('explicit zero or one iteration policy lag required')
    if enable_v5 is not True or type(plan) is not Plan:raise ValueError('explicit v5 finite run enablement required')
    if plan.compact:
        raise ValueError('campaign game ranges require the fused V2 runner')
    if plan.train_both_seats:
        raise ValueError('both-seat collection requires the fused V2 runner')
    milestones = plan.evaluation_milestones()
    deferred = plan.evaluation is not None and plan.evaluation.deferred
    if deferred and iteration_policy_lag:
        raise ValueError('deferred route checks require collection to start after its iteration boundary')
    if not deferred and plan.evaluation is not None and not callable(evaluation_hook):
        raise ValueError('legacy declaration requires the original evaluation hook')
    if plan.evaluation is None and evaluation_hook is not None:
        raise ValueError('evaluation hook requires opted-in immutable declaration')
    require_treatment_ready(plan,backend)
    backend.check_plan(plan)
    store=Store(path,plan,resume=resume)
    policy=store.matching('EXECUTION_POLICY')
    if policy and policy!=[dict(iteration_policy_lag=iteration_policy_lag)]:
        raise ValueError('original execution policy cannot change on resume')
    if iteration_policy_lag and not policy:store.emit('EXECUTION_POLICY',iteration_policy_lag=1)
    timing_iteration=None
    def measured(scope,callback,*args,**kwargs):
        if not measure_timings:return callback(*args,**kwargs)
        clock=time.perf_counter();status='FAILED'
        try:
            result=callback(*args,**kwargs);status='COMPLETE';return result
        finally:
            store.emit('RUNTIME_PHASE',scope=scope,wall_seconds=time.perf_counter()-clock,status=status,
                **(dict(iteration=timing_iteration)if iteration_policy_lag else{}),
                timing_scope='host wall inclusive of original operation and its data I/O; not pure GPU compute')
    if deferred:
        from .v5_deferred_evaluation import (
            MilestoneDispatch, retain_full_checkpoints, retained_full_checkpoints, sync_directory,
        )
        dispatch = MilestoneDispatch(store.path, plan.evaluation, milestones,
            store.matching('RUN_STARTED')[0]['declaration_sha256'],
            report_observer_error=lambda reason: store.emit('EVALUATION_STOP_READ_ERROR', reason=reason))
    elif plan.evaluation is not None:
        _evaluation_history(store)
    checkpoints=store.matching('CHECKPOINT')
    if checkpoints:
        checkpoint=checkpoints[-1];verified=store.resolve(checkpoint['path'],checkpoint['sha256'])
        # Deserialize an owned immutable snapshot, not a second read of a mutable path.
        with tempfile.TemporaryDirectory(prefix='v5-resume-') as directory:
            snapshot=Path(directory)/'snapshot.pt';snapshot.write_bytes(verified.read_bytes())
            if _file_sha(snapshot)!=checkpoint['sha256']:raise ValueError('checkpoint snapshot digest differs')
            scheduled=plan.train.learning_rate_schedule!='constant'
            options=(dict(expected_learning_rate_window=learning_rate_window(plan,checkpoint['iteration']))
                if scheduled and checkpoint['iteration']>=0 else {})
            runtime=measured('TRAINER_RESUME',training.load_checkpoint,snapshot,enable_v5=True,expected_model_config=plan.model,
                expected_loss_config=plan.loss,expected_train_config=plan.train,expected_self_moves=plan.self_moves,
                off_provenance=store.checkpoint_provenance(checkpoint),expected_checkpoint_sha256=checkpoint['sha256'],**options)
    else:
        runtime=measured('TRAINER_CREATE_COLD',training.create,plan.model,plan.loss,plan.train,enable_v5=True,
            self_moves=plan.self_moves)
        checkpoint=measured('CHECKPOINT_WRITE',store.checkpoint,runtime,iteration=-1)
    snapshots=[Snapshot(**value) for value in store.matching('SNAPSHOT')]
    if not snapshots:snapshots=[measured('ACTOR_EXPORT',store.snapshot,checkpoint,iteration=-1)]
    if deferred:
        kept_checkpoints = retained_full_checkpoints(checkpoints, milestones)
        # Older journals pruned the penultimate non-milestone. Verify it when present,
        # while still requiring the initializer, latest checkpoint and all milestones.
        if len(snapshots) >= 3:
            previous = snapshots[-2]
            if previous.iteration not in milestones and not os.path.lexists(store.path / previous.checkpoint):
                kept_checkpoints.discard(previous.checkpoint)
    for snapshot in snapshots:
        if not deferred or snapshot.checkpoint in kept_checkpoints or snapshot.iteration == -1:
            store.resolve(snapshot.checkpoint, snapshot.checkpoint_sha256)
        store.resolve(snapshot['archive'],snapshot['archive_sha256'])
        if snapshot['model_sha256']!=_sha(plan.model.metadata()):raise ValueError('historical model namespace differs')
    if getattr(backend,'deferred_game_starts',False):backend.recover_game_ends(store)
    statuses={g.stream_id:'NOT_ATTEMPTED' for g in plan.games}
    for event in store.events:
        if event['kind']=='BATCH_STARTED':
            if not event['payload'].get('deferred_starts',False):
                for stream in event['payload']['streams']:statuses[stream]='RUNNING'
        elif event['kind']=='GAME_STARTED':
            stream=event['payload']['stream_id']
            if statuses.get(stream)!='NOT_ATTEMPTED':raise ValueError('unexpected/replayed actual game start')
            statuses[stream]='RUNNING'
        elif event['kind']=='GAME_END':statuses[event['payload']['stream_id']]=event['payload']['status']
    # In-flight roots have no restorable original Session. Preserve attempts,
    # never replay them; only the next declared not-attempted roots may start.
    for stream,status in tuple(statuses.items()):
        if status=='RUNNING':statuses[stream]='FAILED';store.emit('GAME_END',stream_id=stream,status='FAILED',reason='interrupted-original-session-not-replayed')
    if getattr(backend,'deferred_game_starts',False):backend.recover_caches(store,statuses)
    if resume and (getattr(backend,'cache_workers',0)or getattr(backend,'deferred_game_starts',False)):
        # Background cache completion is not a durable CACHE receipt. Recover
        # only published original game parts, retaining missing rows explicitly.
        from .v5_phasec_throughput import recover_published_parts
        recover_published_parts(store,plan)
    ordinal={g.stream_id:i for i,g in enumerate(plan.games)}
    cancel=threading.Event()
    def collect_iteration(iteration,current,past):
        batches=plan.iterations[iteration]
        history=opponent_history(plan,current,past)
        progress=Progress(plan.watchdog)
        original_check=progress.check
        def check():
            if cancel.is_set():raise RuntimeError('owned collection cancelled after pipeline failure')
            original_check()
        progress.check=check
        if iteration_policy_lag:
            if not store.matching('COLLECTION_ITERATION_STARTED',iteration=iteration):
                store.emit('COLLECTION_ITERATION_STARTED',iteration=iteration,actor=asdict(current))
            collection_start_epoch=next(e['time']for e in store.events if e['kind']=='COLLECTION_ITERATION_STARTED'
                and e['payload']['iteration']==iteration)
        pending=[]
        def publish_cache(index,result):
            if result is not None:
                cache_path,digest=result
                store.resolve(cache_path,digest)
                store.emit('CACHE',iteration=iteration,batch=index,path=cache_path,sha256=digest)
        def drain(*,all_pending=False):
            while pending and (all_pending or pending[0][1].future.done()or len(pending)>=2):
                index,result=pending.pop(0);publish_cache(index,result.result(check_progress=progress.check))
        for index,batch in enumerate(batches):
            if all(statuses[g.stream_id]!='NOT_ATTEMPTED' for g in batch.games):continue
            deferred=getattr(backend,'deferred_game_starts',False)
            if deferred:
                selected=[i for i,g in enumerate(batch.games)if statuses[g.stream_id]=='NOT_ATTEMPTED']
                batch=replace(batch,games=tuple(batch.games[i]for i in selected),
                    gender_root_ids=tuple(batch.gender_root_ids[i]for i in selected)if batch.gender_seed is not None else ())
            try:drain()
            except Exception as error:
                store.emit('STOP',iteration=iteration,reason='CACHE: '+type(error).__name__+': '+str(error))
                return dict(status='STOPPED',reason='CACHE: '+str(error),statuses=statuses)
            remaining=[g.stream_id for g in plan.games if statuses[g.stream_id]=='NOT_ATTEMPTED']
            if [g.stream_id for g in batch.games]!=remaining[:len(batch.games)]:raise ValueError('next fixed not-attempted prefix required')
            assignments=tuple(assignment(plan,g,ordinal[g.stream_id],current,past,history=history) for g in batch.games)
            try:
                if iteration_policy_lag:progress.check()
                prepared_batch=backend.prepare_batch(plan,batch,current,assignments,store)
            except Exception as error:
                store.emit('STOP',iteration=iteration,reason='PREPARATION: '+type(error).__name__+': '+str(error))
                return dict(status='STOPPED',reason='PREPARATION: '+str(error),statuses=statuses)
            batch_event=store.emit('BATCH_STARTED',iteration=iteration,batch=index,streams=[g.stream_id for g in batch.games],assignments=assignments,
                **(dict(deferred_starts=True,actor=asdict(current))if deferred else{}))
            if not deferred:
                for g in batch.games:statuses[g.stream_id]='RUNNING'
            def started(stream_id):
                if stream_id not in {g.stream_id for g in batch.games}or statuses.get(stream_id)!='NOT_ATTEMPTED':
                    raise ValueError('unexpected/replayed actual game start')
                store.emit('GAME_STARTED',stream_id=stream_id,iteration=iteration,batch=index,batch_sequence=batch_event['sequence'])
                statuses[stream_id]='RUNNING'
            def ended(stream_id,status,**facts):
                if statuses.get(stream_id)!='RUNNING':raise ValueError('unexpected/replayed game completion')
                statuses[stream_id]=status
                if status=='COMPLETE':progress.completed_game(facts['duration_seconds'])
                store.emit('GAME_END',stream_id=stream_id,status=status,iteration=iteration,batch=index,**facts)
            try:result=backend.collect(prepared_batch,store,ended,progress.check,**(dict(on_start=started)if deferred else{}))
            except Exception as error:
                for g in batch.games:
                    if statuses[g.stream_id]=='RUNNING':ended(g.stream_id,'FAILED',reason=type(error).__name__+': '+str(error))
                store.emit('STOP',iteration=iteration,reason=type(error).__name__+': '+str(error))
                return dict(status='STOPPED',reason=type(error).__name__+': '+str(error),statuses=statuses)
            for g in batch.games:
                if statuses[g.stream_id]=='RUNNING':ended(g.stream_id,'FAILED',reason='collector-returned-without-final-disposition')
            if type(result)is PendingCache:pending.append((index,result))
            else:publish_cache(index,result)
        try:drain(all_pending=True)
        except Exception as error:
            store.emit('STOP',iteration=iteration,reason='CACHE: '+type(error).__name__+': '+str(error))
            return dict(status='STOPPED',reason='CACHE: '+str(error),statuses=statuses)
        caches=sorted(store.matching('CACHE',iteration=iteration),key=lambda x:x['batch'])
        if not caches:
            store.emit('STOP',iteration=iteration,reason='NO_ACTUAL_TRAINING_ROWS_NO_REFILL')
            return dict(status='STOPPED',reason='NO_ACTUAL_TRAINING_ROWS_NO_REFILL',statuses=statuses)
        paths=[store.resolve(x['path'],x['sha256']) for x in caches]
        if iteration_policy_lag and not store.matching('COLLECTION_ITERATION_COMPLETE',iteration=iteration):
            store.emit('COLLECTION_ITERATION_COMPLETE',iteration=iteration,wall_seconds=time.time()-collection_start_epoch,
                actor=asdict(current),policy_lag=1,original_start_epoch=collection_start_epoch,includes_interruption=resume)
        return dict(status='COLLECTION_COMPLETE',paths=paths)

    def actors(iteration):
        latest=iteration-(2 if iteration_policy_lag and iteration else 1)
        current=max((x for x in snapshots if x.iteration<=latest),key=lambda x:x.iteration)
        past=tuple(x for x in snapshots if x.iteration<current.iteration)
        if iteration_policy_lag:
            binding=dict(iteration=iteration,policy_lag=1,current=asdict(current),past=[asdict(x)for x in past])
            recorded=store.matching('ITERATION_ACTOR_BINDING',iteration=iteration)
            if recorded and recorded!=[binding]:raise ValueError('frozen lagged actor binding changed')
            if not recorded:
                # An authorized transition can retain an old iteration-zero
                # prefix only when its exact assignments already match.
                history=opponent_history(plan,current,past)
                for started in store.matching('BATCH_STARTED',iteration=iteration):
                    for actual in started['assignments']:
                        game=next(g for g in plan.games if g.stream_id==actual['stream_id'])
                        expected=json.loads(_json(assignment(plan,game,ordinal[game.stream_id],current,past,history=history)))
                        if actual!=expected:raise ValueError('existing collector prefix used a different acting policy')
                store.emit('ITERATION_ACTOR_BINDING',**binding)
        return current,past

    from concurrent.futures import ThreadPoolExecutor
    executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='v5-collect-next')if iteration_policy_lag else None
    prefetched={}
    if deferred and resume:
        # Repair the hand-off if the trainer died after committing a round.
        committed = {row['iteration'] for row in store.matching('ITERATION_COMPLETE')}
        for snapshot in snapshots:
            if (snapshot.iteration in committed and snapshot.iteration in milestones
                    and dispatch.request_missing(snapshot)):
                dispatch.publish_committed(snapshot, report_error=lambda problem: store.emit(
                    'EVALUATION_REQUEST_ERROR', iteration=snapshot.iteration, reason=problem))
        retain_full_checkpoints(store.path, [c for c in checkpoints if c['iteration'] in committed], milestones)
    try:
        for iteration,batches in enumerate(plan.iterations):
            timing_iteration=iteration
            if store.matching('ITERATION_COMPLETE',iteration=iteration):continue
            if (deferred and (stop := dispatch.stop_at_boundary(iteration)) is not None
                    and not store.matching('BATCH_STARTED', iteration=iteration)):
                store.emit('STOP', iteration=iteration, reason='S0_TRANSFER_FAIL', stop_request=stop)
                return dict(status='STOPPED', reason='S0_TRANSFER_FAIL', stop_request=stop,
                            statuses=statuses, steps=runtime.steps, rows=runtime.rows,
                            scientific_qualification=False)
            current,past=actors(iteration)
            if deferred:
                new_checkpoints = [c for c in store.matching('CHECKPOINT') if c['iteration'] >= iteration - 2]
            collection=prefetched.pop(iteration,None)
            if collection is None:collection=collect_iteration(iteration,current,past)
            if collection['status']!='COLLECTION_COMPLETE':return collection
            paths=collection['paths']
            next_collection=None;window=None
            if executor is not None and iteration+1<len(plan.iterations):
                next_current,next_past=actors(iteration+1)
                start=dict(training_iteration=iteration,collection_iteration=iteration+1,
                    actor=asdict(next_current),policy_lag=1)
                starts=store.matching('POLICY_LAG_WINDOW_STARTED',training_iteration=iteration)
                if starts and starts!=[start]:raise ValueError('original pipeline window differs')
                if not starts:store.emit('POLICY_LAG_WINDOW_STARTED',**start)
                window=next(e for e in store.events if e['kind']=='POLICY_LAG_WINDOW_STARTED'
                    and e['payload']['training_iteration']==iteration)
                next_collection=executor.submit(collect_iteration,iteration+1,next_current,next_past)
            existing=store.matching('SNAPSHOT',iteration=iteration)
            if not existing:
                if runtime.progress is not None and runtime.progress['complete'] and checkpoint['iteration']!=iteration:
                    store.emit('DATASET_TRANSITION',iteration=iteration,prior_complete_cursor=runtime.progress)
                    if plan.train.learning_rate_schedule=='constant':
                        runtime.progress=None  # Only after the exact previous finite cursor completed.
                options=(dict(learning_rate_window=learning_rate_window(plan,iteration))
                    if plan.train.learning_rate_schedule!='constant' else {})
                while (runtime.progress is None or not runtime.progress['complete']
                        or options and checkpoint['iteration']!=iteration):
                    if next_collection is not None and next_collection.done():
                        next_result=next_collection.result()
                        if next_result['status']!='COLLECTION_COMPLETE':return next_result
                    report=measured('TRAIN_CACHES_INCLUSIVE',training.train_caches,runtime,paths,max_updates=plan.checkpoint_updates,**options)
                    # Preserve the original per-update diagnostics with their step
                    # and row identities. Do not recompute losses or average away
                    # changes needed for the declared dilution/cycling checks.
                    store.emit('TRAIN_PROGRESS',iteration=iteration,steps=runtime.steps,rows=runtime.rows,
                        updates=_journal_diagnostics(report.get('updates',[])))
                    checkpoint=measured('CHECKPOINT_WRITE',store.checkpoint,runtime,iteration=iteration)
                    if deferred:
                        new_checkpoints.append(checkpoint)
                    if report['complete']:break
                current=measured('ACTOR_EXPORT',store.snapshot,checkpoint,iteration=iteration);snapshots.append(current)
            published=Snapshot(**existing[0]) if existing else current
            if next_collection is not None:
                prefetched[iteration+1]=next_collection.result()
                if prefetched[iteration+1]['status']!='COLLECTION_COMPLETE':return prefetched[iteration+1]
                if not store.matching('POLICY_LAG_WINDOW_COMPLETE',training_iteration=iteration):
                    store.emit('POLICY_LAG_WINDOW_COMPLETE',training_iteration=iteration,collection_iteration=iteration+1,
                        wall_seconds=time.time()-window['time'],original_start_epoch=window['time'],
                        includes_interruption=resume,scope='one full next collection plus five-epoch prior training/checkpoint/export; overlap, not additive')
            if not deferred and iteration in milestones and not _evaluate_snapshot(store,published,evaluation_hook):
                store.emit('STOP',iteration=iteration,reason='EVALUATION_UNKNOWN_NO_AUTOMATIC_REPLAY')
                return dict(status='STOPPED',reason='EVALUATION_UNKNOWN_NO_AUTOMATIC_REPLAY',statuses=statuses,
                    steps=runtime.steps,rows=runtime.rows,scientific_qualification=False)
            store.emit('ITERATION_COMPLETE',iteration=iteration,snapshot=published,
                counts={name:list(statuses.values()).count(name) for name in ('NOT_ATTEMPTED','RUNNING','COMPLETE','CAPPED','REFUSED','FAILED')})
            if deferred:
                sync_directory(store.path / 'journal')
                dispatch.publish_committed(published, report_error=lambda problem: store.emit(
                    'EVALUATION_REQUEST_ERROR', iteration=iteration, reason=problem))
                retain_full_checkpoints(store.path, new_checkpoints, milestones)
    finally:
        cancel.set()
        if executor is not None:executor.shutdown(wait=True,cancel_futures=True)
    if deferred and (stop := dispatch.stop_at_boundary(len(plan.iterations))) is not None:
        store.emit('STOP', iteration=len(plan.iterations), reason='S0_TRANSFER_FAIL', stop_request=stop)
        return dict(status='STOPPED', reason='S0_TRANSFER_FAIL', stop_request=stop,
                    statuses=statuses, steps=runtime.steps, rows=runtime.rows, scientific_qualification=False)
    return dict(status='COMPLETE_DECLARATION',statuses=statuses,steps=runtime.steps,rows=runtime.rows,
        scientific_qualification=False)


def _stop_owned_group(process,grace,*,sleep):
    """Only the private session created below; finite waits before returning."""
    def alive():
        try:os.killpg(process.pid,0);return True
        except ProcessLookupError:return False
    def signal_group(value):
        try:os.killpg(process.pid,value)
        except ProcessLookupError:pass
    if alive():signal_group(signal.SIGTERM)
    end=time.monotonic()+grace
    while alive() and time.monotonic()<end:sleep(min(.1,max(0.,end-time.monotonic())))
    if alive():
        signal_group(signal.SIGKILL)
        end=time.monotonic()+grace
        while alive() and time.monotonic()<end:sleep(min(.1,max(0.,end-time.monotonic())))
    if alive():raise RuntimeError('owned worker process group remains after bounded cleanup')
    try:process.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        process.kill()
        try:process.wait(timeout=grace)
        except subprocess.TimeoutExpired as error:
            raise RuntimeError('owned worker leader remains after bounded cleanup') from error


def supervise_owned(command,*,plan,path,popen=subprocess.Popen,sleep=time.sleep):
    """Bound THIS owned invocation, including its privately owned descendants.

    Original journal time remains provenance. A later authorized resume gets a
    new invocation backstop while retaining completed/unknown root dispositions.
    Observation errors and interruption clean only this new process session.
    """
    started=time.monotonic();last=started;longest=0.;seen=0;previous=None;phase='PREPARE';last_steps=-1
    evaluation_store=Store.__new__(Store);evaluation_store.path=Path(path);evaluation_store.plan=plan;evaluation_store.events=[];evaluation_store._journal_lock=threading.RLock()
    evaluation_starts={};evaluation_closed={};evaluation_cells={};evaluation_dispatched=set()
    milestones = plan.evaluation_milestones() if plan.evaluation is not None and not plan.evaluation.deferred else {}
    process=popen(command,start_new_session=True)
    reason=None;observer_error=None
    try:
        while process.poll() is None:
            try:
                events=sorted((Path(path)/'journal').glob('*.json'))
                if len(events)<seen:reason='PROGRESS_JOURNAL_CHANGED'
                for item in events[seen:]:
                    event=json.loads(item.read_text());digest=event.pop('sha256',None)
                    if event.get('sequence')!=seen or event.get('previous')!=previous or _sha(event)!=digest:
                        reason='PROGRESS_JOURNAL_CHANGED';break
                    previous=digest;seen+=1;payload=event['payload']
                    if type(payload) is not dict:raise ValueError('original journal payload required')
                    kind=event['kind']
                    if kind in ('RUN_STARTED','CHECKPOINT','SNAPSHOT','EVALUATION_STARTED','EVALUATION_RESUMED','EVALUATION_GAME_END',
                            'EVALUATION_RESULT','EVALUATION_UNKNOWN','EVALUATION_DISPATCHED','ITERATION_COMPLETE'):
                        evaluation_store.events.append(event)
                    if kind=='EVALUATION_STARTED':
                        key=payload.get('evaluation_sha256')
                        if key in evaluation_starts:raise ValueError('evaluation start replayed')
                        evaluation_starts[key]=_checked_evaluation_start(evaluation_store,event)
                    elif kind=='EVALUATION_RESUMED':
                        key=payload.get('evaluation_sha256')
                        if (key not in evaluation_starts or payload!=evaluation_starts[key]
                                or key in evaluation_dispatched or key in evaluation_closed and evaluation_closed[key]!='UNKNOWN'):
                            raise ValueError('only an unfinished original evaluation can resume')
                        evaluation_closed.pop(key,None)
                        last=time.monotonic()
                    elif kind=='EVALUATION_DISPATCHED':
                        key=payload.get('evaluation_sha256');expected=evaluation_starts.get(key)
                        if (expected is None or key in evaluation_closed or key in evaluation_dispatched
                                or set(payload)!=set(expected)|{'dispatch'}
                                or any(payload[k]!=v for k,v in expected.items())):
                            raise ValueError('one original durable CPU panel dispatch required')
                        _checked_evaluation_dispatch(evaluation_store,Snapshot(**payload['snapshot']),EvaluationDispatch(**payload['dispatch']))
                        evaluation_dispatched.add(key)
                    elif kind=='EVALUATION_GAME_END':
                        key=payload.get('evaluation_sha256')
                        if key not in evaluation_starts or key in evaluation_closed or key in evaluation_dispatched:
                            raise ValueError('evaluation progress requires an open original milestone')
                        receipt=_checked_evaluation_progress(payload,evaluation_starts[key],evaluation_cells.setdefault(key,set()))
                        longest=max(longest,receipt.duration_seconds);last=time.monotonic()
                    elif kind in ('EVALUATION_RESULT','EVALUATION_UNKNOWN'):
                        key=payload.get('evaluation_sha256');expected=evaluation_starts.get(key)
                        if (expected is None or key in evaluation_closed or key in evaluation_dispatched or set(payload)!=set(expected)|{'outcome'}
                                or any(payload[k]!=v for k,v in expected.items())):
                            raise ValueError('evaluation disposition requires one original open milestone')
                        outcome=EvaluationOutcome(**payload['outcome'])
                        if kind!='EVALUATION_'+outcome.status:raise ValueError('evaluation disposition changed')
                        if outcome.report is not None:evaluation_store.resolve(outcome.report,outcome.report_sha256)
                        evaluation_closed[key]=outcome.status
                    elif kind=='ITERATION_COMPLETE' and payload.get('iteration') in milestones:
                        if not any((key in evaluation_closed or key in evaluation_dispatched) and binding['iteration']==payload['iteration']
                                for key,binding in evaluation_starts.items()):
                            raise ValueError('milestone iteration completed without original evaluation disposition')
                    if kind=='GAME_END' and payload['status']=='COMPLETE':
                        longest=max(longest,payload['duration_seconds']);last=time.monotonic()
                    elif event['kind']=='TRAIN_PROGRESS' and payload['steps']>last_steps:
                        phase='TRAIN';last_steps=payload['steps'];last=time.monotonic()
                    elif event['kind']=='BATCH_STARTED' and phase!='COLLECT':phase='COLLECT';last=time.monotonic()
            except (OSError,ValueError,KeyError,TypeError) as error:
                observer_error=type(error).__name__+': '+str(error)
                reason='PROGRESS_JOURNAL_CHANGED'
            now=time.monotonic()
            if reason is None:
                if now-started>plan.watchdog.backstop_seconds:reason='DISTANT_BACKSTOP'
                elif now-last>max(plan.watchdog.initial_window_seconds,plan.watchdog.longest_multiplier*longest):reason='NO_DURABLE_WORK_PROGRESS'
            if reason:break
            sleep(plan.watchdog.poll_seconds)
    finally:
        # Also reap descendants after a leader exits or an observer raises;
        # an exited leader alone does not establish resource/slot release.
        _stop_owned_group(process,plan.watchdog.terminate_grace_seconds,sleep=sleep)
    return dict(exit_code=process.returncode,stop_reason=reason,owned_pid=getattr(process,'pid',None),observer_error=observer_error)
