"""Opt-in complete ordinary output laws with independently produced carry.

This adapter changes no panel admission or historical result. Native domain
cuts and actual JAX-table cuts refine the SAME physical coordinates. Source
proofs lift forwarded coordinates into copy/constant expressions; the complete
pushforward is compared without enumerating a Cartesian saved random bank.
Unsupported positive outputs, caps and source drift refuse the whole slot.
The owning supervisor must retain its operation deadline.
"""
from dataclasses import asdict, dataclass
from fractions import Fraction
import hashlib
from importlib import import_module

from pokezero.search_world import require_native_oracle_revision
import json
from pathlib import Path

from . import carry_law as algebra, chance_consumers, conditioned_future, future_state as mapping
from .fidelity_panel import JaxCaseExecutor, WholeSlotUnknown, chunks
from .finite_law import (Axis, BOUNCE_ACCURACY_BOUND, BOUNCE_ACCURACY_COORDINATES, CONVERSION_TYPE_BOUND,
    CONVERSION_TYPE_COORDINATES, COORDINATES, DRAW_BOUNDS,
    EFFECT_BOUNDS, RANDOM_POWER_COORDINATES, CardinalityRefusal, DELAYED_ACCURACY_BOUND, DELAYED_ACCURACY_COORDINATES,
    HELD_EXTRA_BOUNDS, HELD_EXTRA_COORDINATES, ITEM_PICK_BOUND, ITEM_PICK_COORDINATES, LOCK_FATIGUE_BOUND,
    LOCK_FATIGUE_COORDINATES, MULTIHIT_BOUNDS, MULTIHIT_COORDINATES, Observation, Plan, QUICK_CLAW_BOUND,
    RESIDUAL_TIES_BOUND, RESIDUAL_TIES_COORDINATES, chance_fields)
from .finite_law import CRIT_THIRD_BOUND, CRIT_THIRD_COORDINATES   # Gen 3 batch W18 (G8)


# Complete transition-domain proof, including the copy/zero assignments in
# transition.step_with_chance (the four saved blocks and, since §6, the effect
# block at :2969-2970). A numeric representative alone is not proof.
# One whole-file sha256 per module, in chance_consumers.DOMAIN_MODULES order (it replaced a single DOMAIN_SHA256 over
# them; _source_certificate still returns that digest, computed from the same bytes).
DOMAIN_PINS = {
    'absorption.py': '2d684602eb9aa69bc470b215c188533b0e1c4d8495dd5b71ca2508dc38f20623',
    'action_history.py': 'a47bdb2712f7eadaed12d91ede70be2ebe9f1c1ae3f70fe56495437997212407',
    'baton.py': 'e30d896cfda2ff3e6668579d8c35356a22a61050ea0beff6933e19e52b16cb11',
    'berries.py': 'cd6b5d5e4b45ec054051c9d18a5aa45176df9939181c6776149e0c8702410dc4',
    'caller_wire.py': 'ba6be372c93e6037050e801394c49f8972cdaaf3cf47220853eafddf91b935a0',
    'callers.py': '0162ef83755b57c4565649a287d3d227ce876ce3c7f68b6c82b73ef296360334',
    'combat.py': 'f687af3b5699e160542eaf7b32bb6fc61d67ff877e77891db150da1e224365b0',
    'copy_moves.py': '5cef75c072f4abe2287d2ca8b36ef1e1a96d9cc41a0824a4d641860641f04c6d',
    'critical.py': '22ff5f703ed351a040c4f9f87adb6657440bdc9c045436fbd786659e074f9831',
    'damage_moves.py': '1c86c187a8fc5b5c2749e5b1e01c1676415889c6d1cb9c7f50c644b54e299101',
    'effects.py': 'e1f6e4ec1498e45d1561c4ff1fbe7853007a74ad83de6f17068daaf2ddba3d44',
    'encore.py': '3d5364dc1536a7a87ada62b9607ec184a61e6f97675df767fdd714f46af71af5',
    'entry.py': 'f10bd24fc0b6d9b571d8b7e3bf72ce29cbaf08ea1e15800bbb362b29256f9378',
    'focus_punch.py': '881bd17a84dc22576aa618256ada2b0f67bee29224dbb50508925b55e119585f',
    'forecast.py': '3c08324c4012ab60b8aa33f1a3d217c820783c4b85e0e0f5b0bdc2feade97bcf',
    'formula_moves.py': '6c2ba8c96e753ad6670cccaa0b3d38ff7d8ca2ec18433a417cf09b73aa778cd3',
    'future_attack.py': '5ccebec4282e0ecaec0b9430ad68e80332dc2feb6650784a2d36ae9b6727b6e6',
    'gated_moves.py': 'c9bf50387857a5b39901243ce85de0dbe0423462b36565e17dc9e6a8301d5c4b',
    'held_extra.py': '1028cca00293f22cc6f5cb318fa39329c6bd33a58925505728a810b58ee9dc82',
    'infatuation.py': '98d3617552048c93004c2cefc635cabd466bd6b424a003f29f07597fdbe1c3a2',
    'item_transfer.py': 'a790ad746f7cf2b172c17f305d47e7858908f2d945d84b6d9f87900a090982c9',
    'items.py': 'c58a0221080c0eef2cdf634dd31af86c780b2f260580549ec047a9fa4e1313d1',
    'linked_traps.py': '743c01ee69509162e7829ae555b85f069f1c20ec9bd19cec0779d066894bade4',
    'locked_moves.py': '2a89dc8fb4949d19fc8de7dfb00c5a9c14783da6731d405061b25f4fd5d79285',
    'markers.py': '9d41fbeb6fd78b2291773370fbe466cf77acd3634741e2478ad71216d62e5b3d',
    'mechanics.py': '0487c16b182c02853c7ad220cd8414bd98d95a6b693820bbf824629fefe1c7e7',
    'multihit.py': 'c40d2afe349be0490c5472da63e5b5d293c1b3bf78100d34a552c5871b2b490c',
    'ohko.py': '32b3231a10d2103be0a5c357cec0299933091bf01d03eb0404d8ce7beb6d36aa',
    'party_order.py': '7d927e1451f33a76685e737a9c78126af97cbb80b49c214c1daea03c3d9b8e28',
    'phazing.py': '0a457caedfca6c60272d251da18f619558f4e6a141eb31306020d4d7beaae792',
    'power_markers.py': 'f77d1e9916f3d5f2a6a6396f4f7327e5c1130e351550fd282018610ac25e32c8',
    'pressure.py': '73eefb16678fedf1885a4e11cbc8954d15706592742caa6b0b673fb4d63d698c',
    'pursuit.py': '4c1797bdac4635b88c640a474bedf34d92b7b2b46ad7f53cae54f1d6029160f5',
    'random_power.py': '19de7a7ae880a2e0a937a415aa166d96fb672d2f26af4d78e4ad292c4db46a6f',
    'reflect_steal.py': 'a77902262f46b614b79c6c237626872686bbcf3f4eac854080a47c158d4f61f7',
    'request_law.py': '8acf28d930a70919282730766efed27305bc3e227c403ef3952c590960cb8a20',
    'residual_order.py': '9626de85cfcba4ed55043a4907d71d1d74cd8cb509b6f645a41f8cb3987f27ca',
    'residual_volatiles.py': '84b6e38592e08a7ffa9fd6f07433ec8d735555f1be2a26cc3f37ad4274dea46b',
    'restrictions.py': 'ede16d14575cc4054b1bcca3d2300602e78e384af849ee2dded3853854872e32',
    'secondary.py': '6f5901c850a547dbadcf6e1f301a28afd18c937b9045c778a187c1cd2a1a420e',
    'self_destruct.py': 'b3c9df0ea093eca7c0960b4c4ffd4277e289a0ded6f32f914466c0752fa9b739',
    'side_conditions.py': '607a10bdb10c1d92e7354d4df9239b7dbfc103adb741e0a18f248742a65aebfc',
    'sleep_talk.py': '968a78ddde87158b13f68dfcacc2158f07336d82c1be472d2283421e8583c154',
    'solar_beam.py': '5463e103392e24df7cc560003740b7e425aba766a0d1bba90ff4428606849155',
    'special_damage.py': 'dea5cbd72a435d9b115f20957f87731438ae6b4393bad35a1c84282dabf57bd0',
    'state.py': '1049eb6fc6edb10490c1bdd5f307cb8025c06305e0755fee4aea0f00cd0c1dee',
    'stockpile.py': '19a1a0c6b28df3591b19272ca9e82b907a93028d586d8fb5aff8efa7c20e713c',
    'sustain.py': '0b575a55f091312679058e0ab990116b1f2348f163654ae777e293c1e7b51b24',
    'transform.py': 'e0f6319372ddcb533d5d5cdc3724461d171b940dd54d3fc16dec855eba90f3f3',
    'transition.py': 'e3daea0666e81d2ec7c1958e227b8cc3dfe55e9b5414fca694ad67fef8a67a2b',
    'two_turn.py': 'ff85923a1efa74c18c1d3b7befd0171378d751e88eb34e0a773def30f24d7819',
    'variable_moves.py': '0d3655aac5b547782457be46ebfee0b8b66ece3a360d05d4ec34cebbf801ea6d',
    'weather.py': '3c861027e16d27917fa47fa5cf5d6dc0c68d3a74af282108dfb94369d4db57e5',
}
# Filled only after reviewed implementation stabilizes; drift must refuse.
MAPPING_PINS = {
    'carry_law.py': '905b11660d3bd3adfcfa7c98af01b0e1c9261c726769a58a5521b07821f536db',
    'chance_consumers.py': 'af060daf9c0142ebcde0b97ae076faadf8802712a1407c9eb5be09aa5e011afa',
    'conditioned_future.py': '7b853aafc621f309728b3665ae0629e8adeec018ca0f356f4e305f956e44a76e',
    'fidelity_panel.py': 'ec399ca76feadbc9cf67188c5d1b21dde614abaffb1001c20385a818fbb0944c',
    'finite_law.py': 'f4a6384f506155313f5d6e611eb1404ee9f1de3193d6368ed2aec138c311efb7',
    'future_state.py': '23ef361c1da103375ed832ae40b24332da97d7fc3ab186007de0f6c624492e72',
}
NATIVE_BANK = tuple([(f'residual_draws.{s}.{i}', f'draws.{s}.{i}', bound)
    for s in range(2) for i,bound in enumerate(DRAW_BOUNDS)]
    + [(f'{field}_draws.{s}', f'{field}.{s}', bound)
        for field,bound in (('phazing',60),('secondary',100),('sleep_talk',60)) for s in range(2)])
# §6: the saved effect block (fidelity R) is the bank's last rows. It is JAX-only: the native wire (CAPSULE_FIELDS, the
# ordinary-step chance and bank) has no effect stream, so a native output takes it by the engine's save rule.
EFFECT_BANK = tuple((f'{conditioned_future.SAVED_BLOCK}.{s}.{c}', f'effect.{s}.{c}', bound)
    for s in range(2) for c,bound in enumerate(EFFECT_BOUNDS[:4])) + tuple(
        (f'{conditioned_future.SAVED_BLOCK}.{s}.4',f'effect.{s}.4',2) for s in range(2)) + tuple(
        (f'{conditioned_future.SAVED_CURE}.{s}',f'shed_skin.{s}',100) for s in range(2)) + tuple(
        # Gen 3 W03b F1: the saved random_power copy (transition.py:3367-3368), JAX-only exactly like the shed_skin block
        # above: the two RAW values in [0, 30300), never a mod-101 residue or a representative.
        (f'{conditioned_future.SAVED_RANDOM_POWER}.{s}',f'random_power.{s}',conditioned_future.RANDOM_POWER_BOUND)
        for s in range(2)) + tuple(
        # Gen 3 wave-1 integration (W13 binding): the saved residual_ties copy (transition.py's suspended save of
        # residual_tie_draws), JAX-only exactly like random_power above: the eight RAW columns, bound 2, after it.
        (f'{conditioned_future.SAVED_RESIDUAL_TIES}.{c}',coordinate,RESIDUAL_TIES_BOUND)
        for c,coordinate in enumerate(RESIDUAL_TIES_COORDINATES))
# Gen 3 batch W05 (wave-2 refit, VERDICT-W05-DESIGN Q2 "Correct the plan"): the saved multihit copy (transition.py's
# suspended save of multihit_draws, per lane (2,20)), JAX-only exactly like residual_ties above: all forty RAW cells,
# seat-major and column-minor (finite_law.MULTIHIT_COORDINATES order), each with its frozen MULTIHIT_BOUNDS column bound.
# Its own rows after EFFECT_BANK, which keeps K's rows unchanged. Every cell is in BANK, the output SPACE, the symbolic
# pending copies (_jax_output), the concrete native-output reconstruction (_native_output) and the capsule identity
# (CAPSULE), dormant columns (7-8) included: nothing is keyed on reachability.
MULTIHIT_BANK = tuple((f'{conditioned_future.SAVED_MULTIHIT}.{s}.{c}',f'multihit.{s}.{c}',bound)
    for s in range(2) for c,bound in enumerate(MULTIHIT_BOUNDS))
# Gen 3 batch W08 (wave-3 integration): the saved delayed_accuracy copy (transition.py's suspended save of
# delayed_accuracy_draws, per lane (2,)), JAX-only exactly like multihit above: both RAW values, by landing side, after it.
DELAYED_ACCURACY_BANK = tuple((f'{conditioned_future.SAVED_DELAYED_ACCURACY}.{s}',coordinate,DELAYED_ACCURACY_BOUND)
    for s,coordinate in enumerate(DELAYED_ACCURACY_COORDINATES))
# Gen 3 batch W06 (wave 5): the saved lock_fatigue copy (transition.py's suspended save of lock_fatigue_draws, per lane (2,)),
# JAX-only exactly like multihit above: the two RAW values, bound 4. Its own rows after DELAYED_ACCURACY_BANK, which keeps
# every earlier row unchanged.
LOCK_FATIGUE_BANK = tuple((f'{conditioned_future.SAVED_LOCK_FATIGUE}.{s}',coordinate,LOCK_FATIGUE_BOUND)
    for s,coordinate in enumerate(LOCK_FATIGUE_COORDINATES))
# Gen 3 batch W19 (wave 6): the saved item_pick copy (transition.py's suspended save of item_pick_draws), JAX-only exactly
# like multihit above: the two RAW values in [0, 60), its own rows after LOCK_FATIGUE_BANK.
ITEM_PICK_BANK = tuple((f'{conditioned_future.SAVED_ITEM_PICK}.{s}',coordinate,ITEM_PICK_BOUND)
    for s,coordinate in enumerate(ITEM_PICK_COORDINATES))
# Gen 3 batch W21 (WIRE-RULINGS P8, P9), its own rows after ITEM_PICK_BANK. The saved held_extra copy (per lane (2,15)) is
# JAX-only exactly like multihit: all thirty RAW cells, zero unless suspended. The battle-wide quick_claw_draw is a
# different rule: an admitted root is a live ordinary request, on which the engine takes the fresh draw and KEEPS it
# (held_extra.turn_quick_claw_draw), so its expression is Copy(quick_claw) whether or not the successor is suspended.
QUICK_CLAW_BANK = ((conditioned_future.SAVED_QUICK_CLAW,'quick_claw',QUICK_CLAW_BOUND),)
HELD_EXTRA_BANK = tuple((f'{conditioned_future.SAVED_HELD_EXTRA}.{s}.{c}',f'held_extra.{s}.{c}',bound)
    for s in range(2) for c,bound in enumerate(HELD_EXTRA_BOUNDS))
# Gen 3 batch W18 (G8): the saved crit_third copy (transition.py's suspended save of crit_third_draws, per lane (2,6)),
# JAX-only exactly like the multihit bank above and after HELD_EXTRA_BANK, so every earlier row keeps its place: both
# rows, six hit columns, bound 3 (row s, column h-1).
CRIT_THIRD_BANK = tuple((f'{conditioned_future.SAVED_CRIT_THIRD}.{s}.{h-1}',f'crit_third.{s}.{h}',CRIT_THIRD_BOUND)
    for s in range(2) for h in range(1,conditioned_future.CRIT_THIRD_HITS+1))
assert tuple(coordinate for _,coordinate,_ in CRIT_THIRD_BANK)==CRIT_THIRD_COORDINATES
# Gen 3 batch W26 (P7b): the saved conversion_type copy (transition.py's suspended save of conversion_type_draws), JAX-only
# like the multihit bank: the two RAW values in [0, 12252240). Its own rows after CRIT_THIRD_BANK, so every earlier row keeps
# its position. Its pending copy domain is a finite_law.ResidueDomain, never a listed 12252240-value tuple.
CONVERSION_TYPE_BANK = tuple((f'{conditioned_future.SAVED_CONVERSION_TYPE}.{s}',coordinate,CONVERSION_TYPE_BOUND)
    for s,coordinate in enumerate(CONVERSION_TYPE_COORDINATES))
# Gen 3 batch W27 (M15.R6 / G9): the saved bounce_accuracy copy (transition.py's suspended save of bounce_accuracy_draws),
# JAX-only exactly like multihit above: the two RAW values, bound 100, in their own rows after CONVERSION_TYPE_BANK.
BOUNCE_ACCURACY_BANK = tuple((f'{conditioned_future.SAVED_BOUNCE_ACCURACY}.{h}',coordinate,BOUNCE_ACCURACY_BOUND)
    for h,coordinate in enumerate(BOUNCE_ACCURACY_COORDINATES))
KEPT_FIELDS = frozenset({conditioned_future.SAVED_QUICK_CLAW})
JAX_ONLY_BANK = (EFFECT_BANK + MULTIHIT_BANK + DELAYED_ACCURACY_BANK + LOCK_FATIGUE_BANK + ITEM_PICK_BANK
    + QUICK_CLAW_BANK + HELD_EXTRA_BANK + CRIT_THIRD_BANK + CONVERSION_TYPE_BANK + BOUNCE_ACCURACY_BANK)
BANK = NATIVE_BANK + JAX_ONLY_BANK
SPACE = algebra.OutputSpace(tuple((name,bound) for name,_,bound in BANK))
BANK_FIELDS = {'residual_draws','phazing_draws','secondary_draws','sleep_talk_draws',conditioned_future.SAVED_BLOCK,conditioned_future.SAVED_CURE,
    conditioned_future.SAVED_RANDOM_POWER,conditioned_future.SAVED_RESIDUAL_TIES,conditioned_future.SAVED_MULTIHIT,
    conditioned_future.SAVED_DELAYED_ACCURACY,conditioned_future.SAVED_LOCK_FATIGUE,conditioned_future.SAVED_ITEM_PICK,
    conditioned_future.SAVED_QUICK_CLAW,conditioned_future.SAVED_HELD_EXTRA,conditioned_future.SAVED_CRIT_THIRD,
    conditioned_future.SAVED_CONVERSION_TYPE,conditioned_future.SAVED_BOUNCE_ACCURACY}
CAPSULE = (*conditioned_future.CAPSULE_FIELDS,conditioned_future.SAVED_BLOCK,conditioned_future.SAVED_CURE,
    conditioned_future.SAVED_RANDOM_POWER,conditioned_future.SAVED_RESIDUAL_TIES,conditioned_future.SAVED_MULTIHIT,
    conditioned_future.SAVED_DELAYED_ACCURACY,conditioned_future.SAVED_LOCK_FATIGUE,conditioned_future.SAVED_ITEM_PICK,
    conditioned_future.SAVED_QUICK_CLAW,conditioned_future.SAVED_HELD_EXTRA,conditioned_future.SAVED_CRIT_THIRD,
    conditioned_future.SAVED_CONVERSION_TYPE,conditioned_future.SAVED_BOUNCE_ACCURACY)
# The native ordinary-step wire (rust/pokezero-search/src/conditioned_step.rs:21) accepts EXACTLY these six chance fields.
# Every other ChanceInputs field is a JAX-only bank: the JAX executor receives it from the case, the native output takes its
# saved carry by the engine's save rule (_native_output).
NATIVE_STEP_CHANCE = ('draws','phazing','secondary','sleep_talk','entry_ties','initial_tie')
# Gen 3 batch W25: caller_pick and metronome are fixed operands here, not coordinates (finite_law.chance_fields).
JAX_ONLY_CHANCE = ('effect','shed_skin','random_power','residual_ties','multihit','delayed_accuracy','lock_fatigue',
    'item_pick','quick_claw','held_extra','crit_third','conversion_type','bounce_accuracy','caller_pick','metronome')
# Gen 3 W03b F1: version 1 of the native ordinary step has no random_power operand. A plan whose JAX source domain declares
# a random_power consumer (chance_consumers: a Psywave in a seat's closed selected set) refuses the whole slot by this
# name rather than stripping an operand the native successor would need.
RANDOM_POWER_REFUSAL = 'ORDINARY_NATIVE_RANDOM_POWER_CONSUMER'
# Gen 3 wave-1 integration (W13 binding), the same rule for residual_ties: excluded from the six-field native request, and
# a plan whose law declares ANY residual_ties column active refuses the whole slot by this name. Conservative: column 0
# (Ingrain) is state-inert, but no native operand is ever silently stripped from a declared consumer.
RESIDUAL_TIES_REFUSAL = 'ORDINARY_NATIVE_RESIDUAL_TIES_CONSUMER'
# Gen 3 batch W05 (wave-2 refit, VERDICT-W05-DESIGN Q2), the same rule for multihit: NATIVE_STEP_CHANCE stays at six, the
# multihit stream is excluded from the native request, and a plan whose law declares ANY multihit cell active (a
# multi-hit member reachable for a seat, or any other registered reader) refuses the whole slot by this name, both when
# the plan is bound (plan_for_state) and when a native request is built (_native_request; compare_plan rechecks). No
# native operand is ever silently stripped from a declared consumer.
MULTIHIT_REFUSAL = 'ORDINARY_NATIVE_MULTIHIT_CONSUMER'
# Gen 3 batch W08 (wave-3 integration), the same rule for delayed_accuracy. chance_consumers refuses every root that can
# land a delayed attack (DELAYED_IMPACT_UNPLANNED), so no plan it returns declares one; the guard keeps a later planner
# from silently stripping the operand.
DELAYED_ACCURACY_REFUSAL = 'ORDINARY_NATIVE_DELAYED_ACCURACY_CONSUMER'
# Gen 3 batch W06 (wave 5), the same rule for lock_fatigue: excluded from the six-field native request, and a plan whose law
# declares a lock_fatigue axis active refuses the whole slot by this name.
LOCK_FATIGUE_REFUSAL = 'ORDINARY_NATIVE_LOCK_FATIGUE_CONSUMER'
# Gen 3 batch W19 (wave 6), the same rule for item_pick: excluded from the six-field native request, and a plan whose law
# declares an item_pick.{s} axis active (a flavour-berry confusion Start may run) refuses the whole slot by this name. The
# native engine has no I2 berry and no item_pick operand: no silent native zero.
ITEM_PICK_REFUSAL = 'ORDINARY_NATIVE_ITEM_PICK_CONSUMER'
# Gen 3 batch W21, the same rule for quick_claw and held_extra: excluded from the six-field native request, and a plan
# whose law declares either active (a reachable Quick Claw, King's Rock or Focus Band) refuses the whole slot by this name.
HELD_EXTRA_REFUSAL = 'ORDINARY_NATIVE_HELD_ITEM_CONSUMER'
# Gen 3 batch W18 (G8; verdict section 6.8), the same rule for crit_third: excluded from the six-field native request (the
# wire stays six fields), and a plan whose law declares ANY crit_third coordinate active (a reachable ratio-4 crit,
# chance_consumers._crit_ratios) refuses the whole slot by this name: the native step cannot reproduce the saved draw.
CRIT_THIRD_REFUSAL = 'ORDINARY_NATIVE_CRIT_THIRD_CONSUMER'
# Gen 3 batch W26 (P7b), the same rule for conversion_type: excluded from the six-field native request, and a plan whose law
# declares a conversion_type coordinate active (a Conversion / Conversion 2 in a seat's closed selected set) refuses the
# whole slot by this name.
CONVERSION_TYPE_REFUSAL = 'ORDINARY_NATIVE_CONVERSION_TYPE_CONSUMER'
# Gen 3 batch W27 (M15.R6 / G9), the same rule for bounce_accuracy: excluded from the six-field native request, and a plan
# whose law declares a bounce_accuracy coordinate active (Magic Coat facing a reflectable numeric-accuracy move) refuses
# the whole slot by this name.
BOUNCE_ACCURACY_REFUSAL = 'ORDINARY_NATIVE_BOUNCE_ACCURACY_CONSUMER'


def _source_certificate():
    root=Path(__file__).parent
    if tuple(DOMAIN_PINS)!=tuple(name+'.py' for name in chance_consumers.DOMAIN_MODULES):
        raise ValueError('ORDINARY_CONSUMER_DOMAIN_DRIFT: DOMAIN_MODULES')
    data={name:(root/(name+'.py')).read_bytes() for name in chance_consumers.DOMAIN_MODULES}
    for name in chance_consumers.DOMAIN_MODULES:
        if hashlib.sha256(data[name]).hexdigest()!=DOMAIN_PINS[name+'.py']:raise ValueError('ORDINARY_CONSUMER_DOMAIN_DRIFT: '+name+'.py')
    digest=hashlib.sha256(b''.join(name.encode()+b'\0'+data[name]+b'\0' for name in chance_consumers.DOMAIN_MODULES)).hexdigest()
    if not MAPPING_PINS:raise ValueError('ORDINARY_MAPPING_PROOF_NOT_REGISTERED')
    for name,expected in MAPPING_PINS.items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=expected:
            raise ValueError('ORDINARY_MAPPING_DRIFT: '+name)
    from scripts import engine_build_fingerprint as fingerprint
    issues=fingerprint.check()
    if issues:raise ValueError('ORDINARY_NATIVE_BUILD_NOT_CURRENT: '+repr(issues))
    native_fingerprint=fingerprint.compute_fingerprint()['fingerprint']
    if native_fingerprint!='a6fa686c941c47afb4270967dd46419a3cefea9e5c1df31b5c24be0c376378d1':
        raise ValueError('ORDINARY_NATIVE_CONSUMER_DOMAIN_DRIFT')
    return (digest,tuple(MAPPING_PINS.items()),native_fingerprint,
        hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


def refine(jax_plan, native_requirements, *, cap):
    """Both engines must be constant on each resulting execution cell."""
    if not isinstance(jax_plan,Plan) or type(cap) is not int or cap<=0:
        raise ValueError('BOUND_PLAN_AND_POSITIVE_CAP_REQUIRED')
    cuts={name:[] for name,_ in COORDINATES}
    if type(native_requirements) is not list:raise ValueError('NATIVE_CONSUMERS_REQUIRED')
    for row in native_requirements:
        if type(row) is not dict or set(row)!={'coordinate','kind','argument'}:
            raise ValueError('NATIVE_CONSUMER_SCHEMA')
        name,kind,arg=(row[x] for x in ('coordinate','kind','argument'))
        if type(name) is not str or name not in cuts or type(kind) is not str or type(arg) is not int:
            raise ValueError('NATIVE_CONSUMER_COORDINATE_OR_TYPE')
        cuts[name].append(Observation(kind,arg))
    axes=[]
    for axis in jax_plan.axes:
        observations=tuple(dict.fromkeys((*axis.observations,*cuts[axis.coordinate])))
        uses=(*axis.source_uses,*(('native.conditioned_step.requirements',) if cuts[axis.coordinate] else ()))
        axes.append(Axis(axis.coordinate,observations,tuple(uses)) if observations else
            Axis(axis.coordinate,(),inactive_reason='JAX source domain and admitted native ordinary domain have no physical consumer'))
    result=Plan(tuple(axes))
    # Precount the common refinement before either engine executes a prefix.
    result.bounded_cases(cap)
    return result


def _capsule(values):
    if type(values) is not dict or set(values)!={*CAPSULE,'version','schema'}:
        raise ValueError('ORDINARY_CAPSULE_FIELDS')
    if type(values['version']) is not int or values['version']!=1 or values['schema']!='pokezero.suspended-turn':
        raise ValueError('ORDINARY_CAPSULE_SCHEMA')
    out={}
    for name in CAPSULE:
        value=mapping._freeze(values[name]);wanted=bool if name in ('pending_residual','forced_switch','baton_pass') else int
        if mapping._shape(value)!=mapping.SHAPES[name] or any(type(v) is not wanted for v in conditioned_future._leaves(value)):
            raise ValueError('ORDINARY_CAPSULE_TYPE_OR_SHAPE: '+name)
        out[name]=value
    if out['queued_actor'] not in (-1,0,1) or any(not 0<=v<4 for v in out['queued_actions']):
        raise ValueError('ORDINARY_CAPSULE_QUEUE')
    if any(v not in (0,2,4,8) for v in out['queued_stall']):raise ValueError('ORDINARY_CAPSULE_STALL')
    for name in ('keys','turn','replacement_count'):
        if any(not 0<=v<2**32 for v in conditioned_future._leaves(out[name])):
            raise ValueError('ORDINARY_CAPSULE_ADDRESS: '+name)
    for name,_,bound in BANK:
        if not 0<=_bank_value(out,name)<bound:raise ValueError('ORDINARY_CAPSULE_BANK: '+name)
    return tuple((name,out[name]) for name in CAPSULE)


def _bank_value(capsule,name):
    field,*indices=name.split('.');value=capsule[field]
    for index in indices:value=value[int(index)]
    return value


@dataclass(frozen=True)
class Output:
    physical: tuple
    capsule: tuple
    expressions: tuple

    def term(self,plan,cell):
        values=dict(cell.case.values);capsule=dict(self.capsule)
        for (name,expression),(wanted,_,_) in zip(self.expressions,BANK,strict=True):
            if name!=wanted:raise ValueError('INCOMPLETE_ORDERED_BANK_OUTPUT')
            value=values[expression.coordinate] if isinstance(expression,algebra.Copy) else expression.value
            if _bank_value(capsule,name)!=value:
                raise ValueError('NUMERIC_OUTPUT_DOES_NOT_MATCH_COPY_CONSTANT_PROOF: '+name)
        constant={name:value for name,value in self.capsule if name not in BANK_FIELDS}
        physical=tuple(sorted((*self.physical,*mapping._flat({'capsule':constant}))))
        return algebra.output_term(plan,cell,physical,self.expressions,SPACE)


def _jax_output(state,index,metadata,certificate):
    data=mapping._sample(state,index)
    expected,gaps,_,last,damage=mapping._prepare(data,metadata,certificate,boundary='coupled-output')
    if gaps:raise WholeSlotUnknown('UNSUPPORTED_POSITIVE_JAX_OUTPUT',asdict(mapping.Refused(tuple(gaps))))
    if (last,damage)!=(certificate.conditional_last,certificate.conditional_damage):
        raise ValueError('ORDINARY_CONDITIONAL_HISTORY_CHANGED')
    capsule=_capsule({**{name:data[name] for name in CAPSULE},
        'version':1,'schema':'pokezero.suspended-turn'})
    # Source proof: admitted roots are live ordinary requests, hence not
    # resuming; transition copies these exact fresh inputs iff defer_residual.
    # This proof is pinned transitively, rather than inferred from values at
    # a representative. The native expressions are produced independently.
    # Gen 3 W03b F1: BANK and CAPSULE include the saved random_power copy, so the capsule above carries the kernel's two raw
    # values and the expressions below carry Copy(random_power.s) when pending, Constant(0) otherwise.
    # Gen 3 wave-1 integration: likewise the saved residual_ties copy (eight raw columns; Copy(residual_ties.c) / 0).
    # Gen 3 batch W05 (wave-2 refit): likewise the saved multihit copy (forty raw cells; Copy(multihit.s.c) / 0), by the
    # engine's save rule transition.py `multihit_draws=where(defer_residual, multihit_draws, 0)`.
    # Gen 3 batch W08 (wave-3 integration): likewise the saved delayed_accuracy copy (Copy(delayed_accuracy.s) / 0).
    # Gen 3 batch W06 (wave 5): likewise the saved lock_fatigue copy (two raw values; Copy(lock_fatigue.s) / 0).
    pending=data['pending_residual']
    # Gen 3 batch W21: likewise the saved held_extra copy; quick_claw_draw (KEPT_FIELDS) is the fresh draw in every case.
    expressions=tuple((name,algebra.Copy(coordinate) if pending or name in KEPT_FIELDS else algebra.Constant(0))
        for name,coordinate,_ in BANK)
    return Output(tuple(mapping._flat(expected)),capsule,expressions)


def _native_output(branch,certificate,values,*,installations=None):
    if type(branch) is not dict or set(branch)!={'percentage','state','capsule','bank','instructions'}:
        raise ValueError('ORDINARY_NATIVE_BRANCH_SCHEMA')
    if type(branch['percentage']) not in (int,float) or branch['percentage']!=100:
        raise ValueError('FIXED_NATIVE_CASE_MUST_BE_DETERMINISTIC')
    # Gen 3 batch W17: the projected output binds both sides' party order. The native one is the root carry advanced by the
    # native installation evidence, never the JAX output's; without that proof the output is refused by name.
    physical=mapping._canonical_native_future(branch['state'],certificate,boundary='coupled-output',
        installations=installations)
    if isinstance(physical,mapping.Refused):
        raise WholeSlotUnknown('UNSUPPORTED_POSITIVE_NATIVE_OUTPUT',asdict(physical))
    native_capsule=branch['capsule']
    if type(native_capsule) is not dict or set(native_capsule)!={*conditioned_future.CAPSULE_FIELDS,'version','schema'}:
        raise ValueError('ORDINARY_CAPSULE_FIELDS')
    # The engine's save rule (transition.py:2969-2970): a suspended successor saves the case's effect and cure blocks, any other
    # carries 0. The native engine draws no effect stream, so its output takes the block by that rule.
    # Gen 3 W03b F1: the same rule saves the case's two raw random_power values (transition.py:3367-3368).
    # Gen 3 wave-1 integration: and the case's eight raw residual_ties columns (transition.py's residual_tie_draws save).
    # Gen 3 batch W05 (wave-2 refit): and the case's forty raw multihit cells [2][20] (transition.py's multihit_draws save).
    pending=native_capsule.get('pending_residual') is True
    effect=chance_fields(values)['effect']
    saved=[[value if pending else 0 for value in row] for row in effect]
    capsule=_capsule({**native_capsule,conditioned_future.SAVED_BLOCK:saved,
        conditioned_future.SAVED_CURE:[values[f'shed_skin.{side}'] if pending else 0 for side in range(2)],
        conditioned_future.SAVED_RANDOM_POWER:[values[f'random_power.{side}'] if pending else 0 for side in range(2)],
        conditioned_future.SAVED_RESIDUAL_TIES:[values[name] if pending else 0 for name in RESIDUAL_TIES_COORDINATES],
        conditioned_future.SAVED_MULTIHIT:[[values[f'multihit.{side}.{c}'] if pending else 0
            for c in range(len(MULTIHIT_BOUNDS))] for side in range(2)],
        conditioned_future.SAVED_DELAYED_ACCURACY:[values[name] if pending else 0 for name in DELAYED_ACCURACY_COORDINATES],
        # Gen 3 batch W06 (wave 5): and the case's two raw lock_fatigue values (transition.py's lock_fatigue_draws save).
        conditioned_future.SAVED_LOCK_FATIGUE:[values[name] if pending else 0 for name in LOCK_FATIGUE_COORDINATES],
        # Gen 3 batch W19 (wave 6): and the case's two raw item_pick values (transition.py's item_pick_draws save).
        conditioned_future.SAVED_ITEM_PICK:[values[name] if pending else 0 for name in ITEM_PICK_COORDINATES],
        # Gen 3 batch W21: the kept Quick Claw draw (every successor) and the thirty held_extra cells (suspended only).
        conditioned_future.SAVED_QUICK_CLAW:values['quick_claw'],
        conditioned_future.SAVED_HELD_EXTRA:[[values[f'held_extra.{side}.{c}'] if pending else 0
            for c in range(len(HELD_EXTRA_BOUNDS))] for side in range(2)],
        # Gen 3 batch W18 (G8): and the case's twelve raw crit_third values (transition.py's crit_third_draws save).
        conditioned_future.SAVED_CRIT_THIRD:[[values[f'crit_third.{side}.{hit}'] if pending else 0
            for hit in range(1,conditioned_future.CRIT_THIRD_HITS+1)] for side in range(2)],
        # Gen 3 batch W26 (P7b): and the case's two raw conversion_type values (transition.py's conversion_type_draws save).
        conditioned_future.SAVED_CONVERSION_TYPE:[values[name] if pending else 0 for name in CONVERSION_TYPE_COORDINATES],
        # Gen 3 batch W27 (G9): and the case's two raw bounce_accuracy values (transition.py's bounce_accuracy_draws save).
        conditioned_future.SAVED_BOUNCE_ACCURACY:[values[name] if pending else 0 for name in BOUNCE_ACCURACY_COORDINATES]})
    if type(branch['bank']) is not list or len(branch['bank'])!=len(NATIVE_BANK):
        raise ValueError('COMPLETE_NATIVE_BANK_OUTPUT_REQUIRED')
    expressions=[]
    for row,(name,_,_) in zip(branch['bank'],NATIVE_BANK,strict=True):
        if type(row) is not dict or set(row) not in ({'value','copy'},{'value','constant'}):
            raise ValueError('NATIVE_BANK_EXPRESSION_SCHEMA')
        if type(row['value']) is not int or row['value']!=_bank_value(dict(capsule),name):
            raise ValueError('NATIVE_BANK_VALUE_MISMATCH')
        if 'copy' in row:
            if type(row['copy']) is not str or row['copy'] not in dict(COORDINATES):
                raise ValueError('NATIVE_BANK_UNBOUND_COPY')
            expression=algebra.Copy(row['copy'])
        else:
            if type(row['constant']) is not int:raise ValueError('NATIVE_BANK_CONSTANT_TYPE')
            expression=algebra.Constant(row['constant'])
        expressions.append((name,expression))
    expressions.extend((name,algebra.Copy(coordinate) if pending or name in KEPT_FIELDS else algebra.Constant(0))
        for name,coordinate,_ in JAX_ONLY_BANK)
    return Output(physical.key,capsule,tuple(expressions))


@dataclass(frozen=True)
class OrdinaryPlan:
    law: Plan
    jax_plan: chance_consumers.ConsumerPlan
    address: tuple
    source_certificate: tuple

    @property
    def native_input(self):return self.jax_plan.native_input
    @property
    def native_actions(self):return self.jax_plan.native_actions
    @property
    def table_certificate(self):return self.jax_plan.table_certificate
    @property
    def metadata(self):return self.jax_plan.metadata

    def canonical_successor(self,state,index):
        return _jax_output(state,index,self.metadata,self.native_input.certificate)


def _random_power_consumers(law):
    """The random_power coordinates the bound law declares ACTIVE (a source-proven consumer, chance_consumers.py:514-516)."""
    return tuple(axis.coordinate for axis in law.axes
        if axis.coordinate in RANDOM_POWER_COORDINATES and axis.observations)


def _residual_ties_consumers(law):
    """Gen 3 wave-1 integration: the residual_ties coordinates the bound law declares ACTIVE (chance_consumers'
    _residual_tie_holders: a column whose kind both seats may hold)."""
    return tuple(axis.coordinate for axis in law.axes
        if axis.coordinate in RESIDUAL_TIES_COORDINATES and axis.observations)


def _multihit_consumers(law):
    """Gen 3 batch W05 (wave-2 refit): the multihit coordinates the bound law declares ACTIVE (a planner's registered
    multi-hit reader: count, later critical/damage, Triple Kick accuracy, Twineedle, contact or Effect Spore)."""
    return tuple(axis.coordinate for axis in law.axes
        if axis.coordinate in MULTIHIT_COORDINATES and axis.observations)


def _delayed_accuracy_consumers(law):
    """Gen 3 batch W08 (wave-3 integration): the delayed_accuracy coordinates the bound law declares ACTIVE."""
    return tuple(axis.coordinate for axis in law.axes
        if axis.coordinate in DELAYED_ACCURACY_COORDINATES and axis.observations)


def _lock_fatigue_consumers(law):
    """Gen 3 batch W06: the lock_fatigue coordinates the bound law declares ACTIVE (chance_consumers' _lock_fatigue_seats: a
    seat whose lockedmove fatigue confusion Start may run at this residual)."""
    return tuple(axis.coordinate for axis in law.axes
        if axis.coordinate in LOCK_FATIGUE_COORDINATES and axis.observations)


def _item_pick_consumers(law):
    """Gen 3 batch W19: the item_pick coordinates the bound law declares ACTIVE (chance_consumers._item_pick_seats)."""
    return tuple(axis.coordinate for axis in law.axes
        if axis.coordinate in ITEM_PICK_COORDINATES and axis.observations)


def _held_extra_consumers(law):
    """Gen 3 batch W21: the quick_claw and held_extra coordinates the bound law declares ACTIVE (chance_consumers'
    _held_reads)."""
    return tuple(axis.coordinate for axis in law.axes
        if (axis.coordinate=='quick_claw' or axis.coordinate in HELD_EXTRA_COORDINATES) and axis.observations)


def _crit_third_consumers(law):
    """Gen 3 batch W18: the crit_third coordinates the bound law declares ACTIVE (chance_consumers: a reachable crit ratio 4
    at that side and hit index)."""
    return tuple(axis.coordinate for axis in law.axes
        if axis.coordinate in CRIT_THIRD_COORDINATES and axis.observations)


def _conversion_type_consumers(law):
    """Gen 3 batch W26: the conversion_type coordinates the bound law declares ACTIVE (chance_consumers: a Conversion or
    Conversion 2 in that seat's closed selected set)."""
    return tuple(axis.coordinate for axis in law.axes
        if axis.coordinate in CONVERSION_TYPE_COORDINATES and axis.observations)


def _bounce_accuracy_consumers(law):
    """Gen 3 batch W27 (G9): the bounce_accuracy coordinates the bound law declares ACTIVE (chance_consumers: Magic Coat
    facing a reflectable numeric-accuracy move)."""
    return tuple(axis.coordinate for axis in law.axes
        if axis.coordinate in BOUNCE_ACCURACY_COORDINATES and axis.observations)


def _native_request(plan,fields):
    """The version-1 native ordinary-step request for one case's chance_fields: exactly NATIVE_STEP_CHANCE.

    The JAX-only banks are excluded as before; random_power, residual_ties, multihit, delayed_accuracy, lock_fatigue,
    item_pick, quick_claw, held_extra and crit_third only where the law proves they have no consumer. An active
    random_power axis refuses (RANDOM_POWER_REFUSAL), an active residual_ties axis refuses (RESIDUAL_TIES_REFUSAL), an
    active multihit axis refuses (MULTIHIT_REFUSAL), an active delayed_accuracy axis refuses (DELAYED_ACCURACY_REFUSAL),
    an active lock_fatigue axis refuses (LOCK_FATIGUE_REFUSAL), an active item_pick axis refuses (ITEM_PICK_REFUSAL), an
    active quick_claw or held_extra axis refuses (HELD_EXTRA_REFUSAL), and an active crit_third axis refuses
    (CRIT_THIRD_REFUSAL), never a silent strip of a needed operand."""
    consumers=_random_power_consumers(plan.law)
    if consumers:raise ValueError(RANDOM_POWER_REFUSAL+': '+','.join(consumers))
    consumers=_residual_ties_consumers(plan.law)
    if consumers:raise ValueError(RESIDUAL_TIES_REFUSAL+': '+','.join(consumers))
    consumers=_multihit_consumers(plan.law)
    if consumers:raise ValueError(MULTIHIT_REFUSAL+': '+','.join(consumers))
    consumers=_delayed_accuracy_consumers(plan.law)
    if consumers:raise ValueError(DELAYED_ACCURACY_REFUSAL+': '+','.join(consumers))
    consumers=_lock_fatigue_consumers(plan.law)
    if consumers:raise ValueError(LOCK_FATIGUE_REFUSAL+': '+','.join(consumers))
    consumers=_item_pick_consumers(plan.law)
    if consumers:raise ValueError(ITEM_PICK_REFUSAL+': '+','.join(consumers))
    consumers=_held_extra_consumers(plan.law)
    if consumers:raise ValueError(HELD_EXTRA_REFUSAL+': '+','.join(consumers))
    consumers=_crit_third_consumers(plan.law)
    if consumers:raise ValueError(CRIT_THIRD_REFUSAL+': '+','.join(consumers))
    consumers=_conversion_type_consumers(plan.law)
    if consumers:raise ValueError(CONVERSION_TYPE_REFUSAL+': '+','.join(consumers))
    consumers=_bounce_accuracy_consumers(plan.law)
    if consumers:raise ValueError(BOUNCE_ACCURACY_REFUSAL+': '+','.join(consumers))
    if type(fields) is not dict or set(fields)!={*NATIVE_STEP_CHANCE,*JAX_ONLY_CHANCE}:
        raise ValueError('ORDINARY_CHANCE_FIELDS_DIFFER')
    chance={name:value for name,value in fields.items() if name not in JAX_ONLY_CHANCE}
    if tuple(chance)!=NATIVE_STEP_CHANCE:raise ValueError('ORDINARY_NATIVE_CHANCE_FIELDS: '+repr(tuple(chance)))
    return {'version':1,'schema':'pokezero.ordinary-step','actions':plan.native_actions.raw_actions,
        'chance':chance,'address':dict(plan.address)}


ROOT_DOMAIN_REFUSALS = frozenset({'STEP_UNSUPPORTED_FIELD_CONTEXT','STEP_UNSUPPORTED_SIDE_CONTEXT',
    'STEP_UNSUPPORTED_ACTIVE_CONTEXT','STEP_UNSUPPORTED_SELECTED_MOVE','ORDINARY_MOVE_SLOT_REQUIRED',
    'ORDINARY_LIVE_REQUEST_REQUIRED','STEP_UNSUPPORTED_INCOMING_CONTEXT'})


def _native_requirements(native_input,actions,*,rules=None):
    # The crate's oracle implements the champion's rules only (pokezero.search_world).
    require_native_oracle_revision('ordinary_law._native_requirements',rules)
    module=import_module('pokezero_search')
    report=json.loads(module.conditioned_step_requirements(native_input.raw_native,json.dumps(actions)))
    if set(report)!={'version','schema','requirements'} or report['version']!=1 or report['schema']!='pokezero.native-step-consumers':
        raise ValueError('NATIVE_REQUIREMENTS_SCHEMA')
    return report['requirements']


def root_domain(native_input,actions):
    _source_certificate()
    if not isinstance(native_input,mapping.NativeInput):raise ValueError('RETAINED_CURRENT_ROOT_NATIVE_INPUT_REQUIRED')
    actions=mapping._freeze(actions)
    if len(actions)!=2 or any(type(v) is not int for v in actions):raise ValueError('EXACT_ROOT_ACTIONS_REQUIRED')
    try:_native_requirements(native_input,actions)
    except ValueError as error:
        # Exact root-only refusal codes, never fuzzy exception matching. Caps,
        # drift and execution failures cannot select the legacy comparator.
        if str(error) not in ROOT_DOMAIN_REFUSALS:raise
        return dict(supported=False,reason=str(error))
    return dict(supported=True)


def plan_for_state(state,actions,table,metadata,*,cap,native_input):
    source=_source_certificate()
    if not isinstance(native_input,mapping.NativeInput):
        raise ValueError('RETAINED_CURRENT_ROOT_NATIVE_INPUT_REQUIRED')
    native=native_input
    data=mapping._sample(state,0)
    slots=mapping._freeze(actions)
    if len(slots)!=2 or any(type(v) is not int or not 0<=v<9 for v in slots):
        raise ValueError('ORDINARY_EXACT_SLOTS_REQUIRED')
    if data['done'] or data['pending_residual'] or any(data['forced_switch']) or any(data['baton_pass']):
        raise ValueError('LIVE_ORDINARY_ROOT_REQUIRED')
    if not 0<=data['turn']<2**31-1:raise ValueError('ORDINARY_JAX_TURN_RANGE')
    jax_plan=chance_consumers.plan_for_state(state,0,slots,table,metadata,cap=cap,native_input=native,
        exact_move_slots=True)
    if isinstance(jax_plan,mapping.Refused):return jax_plan
    law=refine(jax_plan.law,_native_requirements(native,slots),cap=cap)
    consumers=_random_power_consumers(law)
    if consumers:
        # Whole-slot named refusal, the shape of chance_consumers' plan refusals and conditional_law's
        # SAVED_RANDOM_POWER_QUEUED_MOVE: never counted as agreement, never routed to a fallback.
        return mapping.Refused((mapping.Gap('ordinary_plan',RANDOM_POWER_REFUSAL,
            'The JAX source domain declares '+','.join(consumers)+' (Psywave reachable in the closed selected set); the '
            'version-1 native ordinary step (six chance fields) cannot receive the random_power operand'),),
            mapping._freeze(data),raw_actions=slots)
    consumers=_residual_ties_consumers(law)
    if consumers:
        # Gen 3 wave-1 integration: the same whole-slot named refusal for a declared residual_ties consumer.
        return mapping.Refused((mapping.Gap('ordinary_plan',RESIDUAL_TIES_REFUSAL,
            'The JAX source domain declares '+','.join(consumers)+' (an order-10 residual pair both seats may hold); the '
            'version-1 native ordinary step (six chance fields) cannot receive the residual_ties operand'),),
            mapping._freeze(data),raw_actions=slots)
    consumers=_multihit_consumers(law)
    if consumers:
        # Gen 3 batch W05 (wave-2 refit, VERDICT-W05-DESIGN Q2): the planning defence, the same whole-slot named refusal
        # for a declared multihit consumer. _native_request is the request-construction defence.
        return mapping.Refused((mapping.Gap('ordinary_plan',MULTIHIT_REFUSAL,
            'The JAX source domain declares '+','.join(consumers)+' (a multi-hit reader reachable for a seat); the '
            'version-1 native ordinary step (six chance fields) cannot receive the multihit operand'),),
            mapping._freeze(data),raw_actions=slots)
    consumers=_delayed_accuracy_consumers(law)
    if consumers:
        # Gen 3 batch W08 (wave-3 integration): the same planning defence for a declared delayed_accuracy consumer.
        return mapping.Refused((mapping.Gap('ordinary_plan',DELAYED_ACCURACY_REFUSAL,
            'The source domains declare '+','.join(consumers)+' (a delayed impact); the version-1 native ordinary step '
            '(six chance fields) cannot receive the delayed_accuracy operand'),),
            mapping._freeze(data),raw_actions=slots)
    consumers=_lock_fatigue_consumers(law)
    if consumers:
        # Gen 3 batch W06: the same whole-slot named refusal for a declared lock_fatigue consumer.
        return mapping.Refused((mapping.Gap('ordinary_plan',LOCK_FATIGUE_REFUSAL,
            'The JAX source domain declares '+','.join(consumers)+' (a lockedmove fatigue confusion that may start at this '
            'residual); the version-1 native ordinary step (six chance fields) cannot receive the lock_fatigue operand'),),
            mapping._freeze(data),raw_actions=slots)
    consumers=_item_pick_consumers(law)
    if consumers:
        # Gen 3 batch W19 (wave 6): the same whole-slot named refusal for a declared item_pick consumer.
        return mapping.Refused((mapping.Gap('ordinary_plan',ITEM_PICK_REFUSAL,
            'The JAX source domain declares '+','.join(consumers)+' (a residual 10/4 flavour-berry confusion Start may run); '
            'the version-1 native ordinary step (six chance fields) cannot receive the item_pick operand'),),
            mapping._freeze(data),raw_actions=slots)
    consumers=_held_extra_consumers(law)
    if consumers:
        # Gen 3 batch W21: the same whole-slot named refusal for a declared quick_claw or held_extra consumer.
        return mapping.Refused((mapping.Gap('ordinary_plan',HELD_EXTRA_REFUSAL,
            'The JAX source domain declares '+','.join(consumers)+" (a Quick Claw, King's Rock or Focus Band reachable); the "
            'version-1 native ordinary step (six chance fields) cannot receive the operand'),),
            mapping._freeze(data),raw_actions=slots)
    consumers=_crit_third_consumers(law)
    if consumers:
        # Gen 3 batch W18 (G8): the same whole-slot named refusal for a declared crit_third consumer.
        return mapping.Refused((mapping.Gap('ordinary_plan',CRIT_THIRD_REFUSAL,
            'The JAX source domain declares '+','.join(consumers)+' (a reachable crit ratio 4); the version-1 native '
            'ordinary step (six chance fields) cannot receive the crit_third operand'),),
            mapping._freeze(data),raw_actions=slots)
    consumers=_conversion_type_consumers(law)
    if consumers:
        # Gen 3 batch W26: the same whole-slot named refusal for a declared conversion_type consumer.
        return mapping.Refused((mapping.Gap('ordinary_plan',CONVERSION_TYPE_REFUSAL,
            'The JAX source domain declares '+','.join(consumers)+' (Conversion / Conversion 2 reachable in the closed '
            'selected set); the version-1 native ordinary step (six chance fields) cannot receive the conversion_type '
            'operand'),),mapping._freeze(data),raw_actions=slots)
    consumers=_bounce_accuracy_consumers(law)
    if consumers:
        # Gen 3 batch W27 (G9): the same whole-slot named refusal for a declared bounce_accuracy consumer.
        return mapping.Refused((mapping.Gap('ordinary_plan',BOUNCE_ACCURACY_REFUSAL,
            'The JAX source domain declares '+','.join(consumers)+' (Magic Coat facing a reflectable numeric-accuracy '
            'move); the version-1 native ordinary step (six chance fields) cannot receive the bounce_accuracy operand'),),
            mapping._freeze(data),raw_actions=slots)
    import jax
    # Bind advancement before any transition is executed. Never read it from
    # a JAX successor to label a native one.
    next_keys=tuple(int(v) for v in jax.random.split(state.keys[0],2)[0].tolist())
    address=(('turn',data['turn']),('keys',data['keys']),('next_keys',next_keys))
    return OrdinaryPlan(law,jax_plan,address,source)


def validate_output_address(output,address):
    expected=dict(address);capsule=dict(output.capsule)
    if (capsule['turn']!=expected['turn']+1 or capsule['keys']!=expected['next_keys']
            or capsule['replacement_count']!=0):
        raise ValueError('ORDINARY_OUTPUT_ADDRESS_CHANGED')


def _unknown(error,completed=0):
    return dict(status='UNKNOWN',identified_mass='0',unknown_mass='1',partial_laws_accepted=False,
        category='CASE_CAP' if isinstance(error,CardinalityRefusal) else getattr(error,'category',type(error).__name__),
        detail=error.detail if isinstance(error,WholeSlotUnknown) else str(error),
        completed_cases=completed,scientific_qualification=False)


def compare_slot(state,actions,table,metadata,*,cap,batch_size,max_nodes,native_input):
    """Standalone opt-in API; the collector supplies an already bound plan."""
    try:plan=plan_for_state(state,actions,table,metadata,cap=cap,native_input=native_input)
    except (ValueError,WholeSlotUnknown,CardinalityRefusal) as error:return _unknown(error)
    if isinstance(plan,mapping.Refused):return _unknown(WholeSlotUnknown('INPUT_OR_PLAN_REFUSED',asdict(plan)))
    return compare_plan(plan,state,actions,table,cap=cap,batch_size=batch_size,max_nodes=max_nodes)


def compare_plan(plan,state,actions,table,*,cap,batch_size,max_nodes,retain_evidence=False):
    """Complete laws only; persistence retains ordered paired cell emissions."""
    completed=0
    try:
        if not isinstance(plan,OrdinaryPlan) or _source_certificate()!=plan.source_certificate:
            raise ValueError('CURRENT_BOUND_ORDINARY_PLAN_REQUIRED')
        consumers=_random_power_consumers(plan.law)
        if consumers:raise ValueError(RANDOM_POWER_REFUSAL+': '+','.join(consumers))
        consumers=_residual_ties_consumers(plan.law)
        if consumers:raise ValueError(RESIDUAL_TIES_REFUSAL+': '+','.join(consumers))
        consumers=_multihit_consumers(plan.law)
        if consumers:raise ValueError(MULTIHIT_REFUSAL+': '+','.join(consumers))
        consumers=_delayed_accuracy_consumers(plan.law)
        if consumers:raise ValueError(DELAYED_ACCURACY_REFUSAL+': '+','.join(consumers))
        consumers=_lock_fatigue_consumers(plan.law)
        if consumers:raise ValueError(LOCK_FATIGUE_REFUSAL+': '+','.join(consumers))
        consumers=_item_pick_consumers(plan.law)
        if consumers:raise ValueError(ITEM_PICK_REFUSAL+': '+','.join(consumers))
        consumers=_held_extra_consumers(plan.law)
        if consumers:raise ValueError(HELD_EXTRA_REFUSAL+': '+','.join(consumers))
        consumers=_crit_third_consumers(plan.law)
        if consumers:raise ValueError(CRIT_THIRD_REFUSAL+': '+','.join(consumers))
        consumers=_conversion_type_consumers(plan.law)
        if consumers:raise ValueError(CONVERSION_TYPE_REFUSAL+': '+','.join(consumers))
        consumers=_bounce_accuracy_consumers(plan.law)
        if consumers:raise ValueError(BOUNCE_ACCURACY_REFUSAL+': '+','.join(consumers))
        # execution_cells checks the complete cardinality before returning.
        # Keep only the current batch instead of materializing the full grid.
        cells=algebra.execution_cells(plan.law,cap=cap)
        execute=JaxCaseExecutor(state,actions,table,plan,batch_size=batch_size)
        require_native_oracle_revision('ordinary_law.compare_plan')
        reference=[];native=[];emissions=[];module=import_module('pokezero_search')
        installations=mapping.plan_installations(plan.jax_plan)
        for batch in chunks(iter(cells),batch_size):
            outputs=execute(tuple(cell.case for cell in batch))
            for cell,output in zip(batch,outputs,strict=True):
                validate_output_address(output,plan.address)
                reference.append(output.term(plan.law,cell))
                v=dict(cell.case.values)
                # The native ordinary-step wire carries only the six original fields. The JAX executor
                # receives every JAX-only bank (effect, shed_skin, random_power, residual_ties, multihit,
                # delayed_accuracy, lock_fatigue, item_pick, quick_claw, held_extra, crit_third) explicitly; their
                # native carry is supplied by _native_output. An active consumer of any of them refuses inside
                # _native_request.
                request=_native_request(plan,chance_fields(v))
                report=json.loads(module.conditioned_step(plan.native_input.raw_native,json.dumps(request)))
                if set(report)!={'version','schema','branches'} or report['version']!=1 or report['schema']!='pokezero.ordinary-step-result':
                    raise ValueError('ORDINARY_NATIVE_REPORT_SCHEMA')
                if type(report['branches']) is not list or len(report['branches'])!=1:
                    raise ValueError('FIXED_NATIVE_CASE_MUST_BE_DETERMINISTIC')
                native_output=_native_output(report['branches'][0],plan.native_input.certificate,v,
                    installations=installations)
                validate_output_address(native_output,plan.address)
                native.append(native_output.term(plan.law,cell))
                if retain_evidence:
                    from .ordinary_panel import emission
                    emissions.append(emission(completed,cell,output,native_output))
                completed+=1
        if _source_certificate()!=plan.source_certificate:raise ValueError('ORDINARY_SOURCES_CHANGED_DURING_EXECUTION')
        result=algebra.compare(algebra.OutputLaw(SPACE,tuple(reference)),algebra.OutputLaw(SPACE,tuple(native)),
            mass_tolerance=Fraction(),max_nodes=max_nodes)
        value=dict(status='AGREE' if result.half_l1==0 else 'DIVERGE',identified_mass='1',unknown_mass='0',
            execution_cells=completed,exact_cases=completed,comparison=asdict(result),scientific_qualification=False)
        if retain_evidence:
            from .ordinary_panel import evidence,EVIDENCE
            value.update(comparison_schema=EVIDENCE,ordinary_output_laws=evidence(plan.law,emissions))
        return value
    except (ValueError,WholeSlotUnknown,CardinalityRefusal) as error:return _unknown(error,completed)
