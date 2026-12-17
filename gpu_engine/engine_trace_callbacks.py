"""Literal Gen3 Trace copy at the actual entry assignment, partial only.

The finite capability is canonical Trace -> Sturdy/Natural Cure/Oblivious,
plus the measured Levitate/Pressure copies. The receipt carries both
actual physical identities and the old/new/foe ability reads from that SAME
call. It never invokes the copied ability Start. Other copies remain UNKNOWN.
Public names/encounters are resolved by the original owning FULL consumers.
"""
import jax.numpy as jnp
from . import engine_public_events as public

TRACE_COPY = 27
UNKNOWN_TRACE = 256


def entry_trace(tape, side, physical, foe_physical, old_ability, new_ability,
                foe_ability, table, *, eligible):
    if not hasattr(tape, 'event_turn'):
        return tape
    b=tape.count.shape[0];rows=jnp.arange(b);z=jnp.zeros_like(tape.count)
    side=jnp.broadcast_to(jnp.asarray(side,jnp.int32),(b,));safe=jnp.clip(side,0,1)
    n=table.trace.shape[0]
    valid=((side>=0)&(side<2)&(physical>=0)&(physical<6)&(foe_physical>=0)&(foe_physical<6)
        &(physical==tape.cursor.physical_active[rows,safe])
        &(foe_physical==tape.cursor.physical_active[rows,1-safe])
        &(old_ability>0)&(old_ability<n)&(new_ability>0)&(new_ability<n)
        &table.trace[jnp.clip(old_ability,0,n-1)]&(new_ability==foe_ability))
    if table.trace_copy is None:
        valid &= False
    else:
        copied=jnp.clip(new_ability,0,n-1)
        # These original engine masks name only the two measured targets.
        # Gen3 setAbility emits the same Trace line and never starts the copy.
        # Names alone do not admit arbitrary/banned/unmapped ability families.
        supported=table.trace_copy[copied] | table.levitate[copied]
        if table.pressure is not None:
            supported |= table.pressure[copied]
        valid &= supported
    inside=(tape.count>=0)&(tape.count<tape.words.shape[1])
    at=jnp.clip(tape.count,0,tape.words.shape[1]-1)
    valid &= ~inside|jnp.all(tape.switch_details[rows,at]==0,axis=1)
    tape=public._append(tape,TRACE_COPY,old_ability,new_ability,side,physical,
        (1-side,foe_physical,foe_ability,z,z),eligible&valid)
    return tape._replace(refusal=tape.refusal|jnp.where(eligible&~valid,UNKNOWN_TRACE,0))


# Gen 3 batch A3: the Trace public writer over every Gen 3 ability, read from the simulator.
#
# A Gen 3 ability is one with 1 <= num <= 76 (sim/dex-abilities.ts:52-67 gives gen 3 to 1 <= num < 77), and
# data/abilities.ts has exactly one entry per num 1-76 (the rows below). Gen 3 Trace
# (data/mods/gen3/abilities.ts:232-243) has no notrace check (onUpdate: undefined, :234; flags: {}, :242): onStart
# takes the random foe, returns if there is none or it fainted (:237-238), and calls setAbility on the foe's current
# ability (:239-240). setAbility (sim/pokemon.ts:1931-1969) refuses only at 0 HP (:1935), on a cantsuppress flag
# (:1940; no ability with num 1-76 carries one) or through a SetAbility handler (:1943-1944; the only handlers are
# Ability Shield, data/items.ts:11, and the Gen 4 Multitype and Griseous Orb, data/mods/gen4/abilities.ts:312 and
# data/mods/gen4/items.ts:182, none of them Gen 3). It emits '-ability|X|<ability.name>|<old ability
# name>|[from] ability: Trace|[of] Y' even when the two ids are equal (:1957), and in Gen 3 it never starts the copied
# ability (:1964). So Trace itself (num 36) is copyable: a foe's Trace is copied and the copy does nothing.
#
# The host rule (admitted_trace_copy, applied by mechanics_guard.compile_admitted_tables to the engine entry table
# before any public catalog binds it): an engine ability row is a supported Trace copy exactly when its normalized id
# is one of these 76 and the admitted public catalog gives it a positive int id. Unmapped, absent and invalid ids stay
# unsupported, so entry_trace above writes UNKNOWN_TRACE for them; forged actors or donors fail its identity checks.
# The lifecycle compiler (trace_public) and the FULL writer (trace_names) read the same table.
# (num, id, display name) in num order; each comment cites the data/abilities.ts `name:` line (num is two lines
# below it, three for Early Bird).
GEN3_ABILITIES = (
    (1, 'stench', 'Stench'),                # data/abilities.ts:4628
    (2, 'drizzle', 'Drizzle'),              # data/abilities.ts:1084
    (3, 'speedboost', 'Speed Boost'),       # data/abilities.ts:4462
    (4, 'battlearmor', 'Battle Armor'),     # data/abilities.ts:358
    (5, 'sturdy', 'Sturdy'),                # data/abilities.ts:4698
    (6, 'damp', 'Damp'),                    # data/abilities.ts:825
    (7, 'limber', 'Limber'),                # data/abilities.ts:2383
    (8, 'sandveil', 'Sand Veil'),           # data/abilities.ts:4019
    (9, 'static', 'Static'),                # data/abilities.ts:4555
    (10, 'voltabsorb', 'Volt Absorb'),      # data/abilities.ts:5361
    (11, 'waterabsorb', 'Water Absorb'),    # data/abilities.ts:5384
    (12, 'oblivious', 'Oblivious'),         # data/abilities.ts:3037
    (13, 'cloudnine', 'Cloud Nine'),        # data/abilities.ts:559
    (14, 'compoundeyes', 'Compound Eyes'),  # data/abilities.ts:674
    (15, 'insomnia', 'Insomnia'),           # data/abilities.ts:2189
    (16, 'colorchange', 'Color Change'),    # data/abilities.ts:584
    (17, 'immunity', 'Immunity'),           # data/abilities.ts:2111
    (18, 'flashfire', 'Flash Fire'),        # data/abilities.ts:1379
    (19, 'shielddust', 'Shield Dust'),      # data/abilities.ts:4235
    (20, 'owntempo', 'Own Tempo'),          # data/abilities.ts:3166
    (21, 'suctioncups', 'Suction Cups'),    # data/abilities.ts:4709
    (22, 'intimidate', 'Intimidate'),       # data/abilities.ts:2209
    (23, 'shadowtag', 'Shadow Tag'),        # data/abilities.ts:4170
    (24, 'roughskin', 'Rough Skin'),        # data/abilities.ts:3946
    (25, 'wonderguard', 'Wonder Guard'),    # data/abilities.ts:5580
    (26, 'levitate', 'Levitate'),           # data/abilities.ts:2314
    (27, 'effectspore', 'Effect Spore'),    # data/abilities.ts:1175
    (28, 'synchronize', 'Synchronize'),     # data/abilities.ts:4879
    (29, 'clearbody', 'Clear Body'),        # data/abilities.ts:539
    (30, 'naturalcure', 'Natural Cure'),    # data/abilities.ts:2890
    (31, 'lightningrod', 'Lightning Rod'),  # data/abilities.ts:2364
    (32, 'serenegrace', 'Serene Grace'),    # data/abilities.ts:4140
    (33, 'swiftswim', 'Swift Swim'),        # data/abilities.ts:4826
    (34, 'chlorophyll', 'Chlorophyll'),     # data/abilities.ts:519
    (35, 'illuminate', 'Illuminate'),       # data/abilities.ts:2052
    (36, 'trace', 'Trace'),                 # data/abilities.ts:5159
    (37, 'hugepower', 'Huge Power'),        # data/abilities.ts:1893
    (38, 'poisonpoint', 'Poison Point'),    # data/abilities.ts:3353
    (39, 'innerfocus', 'Inner Focus'),      # data/abilities.ts:2164
    (40, 'magmaarmor', 'Magma Armor'),      # data/abilities.ts:2512
    (41, 'waterveil', 'Water Veil'),        # data/abilities.ts:5455
    (42, 'magnetpull', 'Magnet Pull'),      # data/abilities.ts:2530
    (43, 'soundproof', 'Soundproof'),       # data/abilities.ts:4449
    (44, 'raindish', 'Rain Dish'),          # data/abilities.ts:3767
    (45, 'sandstream', 'Sand Stream'),      # data/abilities.ts:4002
    (46, 'pressure', 'Pressure'),           # data/abilities.ts:3446
    (47, 'thickfat', 'Thick Fat'),          # data/abilities.ts:5041
    (48, 'earlybird', 'Early Bird'),        # data/abilities.ts:1128
    (49, 'flamebody', 'Flame Body'),        # data/abilities.ts:1326
    (50, 'runaway', 'Run Away'),            # data/abilities.ts:3952
    (51, 'keeneye', 'Keen Eye'),            # data/abilities.ts:2274
    (52, 'hypercutter', 'Hyper Cutter'),    # data/abilities.ts:1952
    (53, 'pickup', 'Pickup'),               # data/abilities.ts:3278
    (54, 'truant', 'Truant'),               # data/abilities.ts:5209
    (55, 'hustle', 'Hustle'),               # data/abilities.ts:1922
    (56, 'cutecharm', 'Cute Charm'),        # data/abilities.ts:807
    (57, 'plus', 'Plus'),                   # data/abilities.ts:3327
    (58, 'minus', 'Minus'),                 # data/abilities.ts:2653
    (59, 'forecast', 'Forecast'),           # data/abilities.ts:1501
    (60, 'stickyhold', 'Sticky Hold'),      # data/abilities.ts:4642
    (61, 'shedskin', 'Shed Skin'),          # data/abilities.ts:4198
    (62, 'guts', 'Guts'),                   # data/abilities.ts:1779
    (63, 'marvelscale', 'Marvel Scale'),    # data/abilities.ts:2542
    (64, 'liquidooze', 'Liquid Ooze'),      # data/abilities.ts:2412
    (65, 'overgrow', 'Overgrow'),           # data/abilities.ts:3140
    (66, 'blaze', 'Blaze'),                 # data/abilities.ts:476
    (67, 'torrent', 'Torrent'),             # data/abilities.ts:5073
    (68, 'swarm', 'Swarm'),                 # data/abilities.ts:4793
    (69, 'rockhead', 'Rock Head'),          # data/abilities.ts:3914
    (70, 'drought', 'Drought'),             # data/abilities.ts:1094
    (71, 'arenatrap', 'Arena Trap'),        # data/abilities.ts:211
    (72, 'vitalspirit', 'Vital Spirit'),    # data/abilities.ts:5347
    (73, 'whitesmoke', 'White Smoke'),      # data/abilities.ts:5500
    (74, 'purepower', 'Pure Power'),        # data/abilities.ts:3614
    (75, 'shellarmor', 'Shell Armor'),      # data/abilities.ts:4225
    (76, 'airlock', 'Air Lock'),            # data/abilities.ts:106
)


def _frozen_names():
    from types import MappingProxyType
    return MappingProxyType({ability: name for _, ability, name in GEN3_ABILITIES})


# Normalized Gen 3 ability id -> display name (the `name:` field that setAbility's line prints, sim/pokemon.ts:1957).
GEN3_TRACE_NAMES = _frozen_names()


def admitted_trace_copy(ability_names, public_ids):
    """Host rule: bool mask over the ORIGINAL engine ability rows. A row is True exactly when its normalized name is
    one of the 76 Gen 3 abilities (GEN3_TRACE_NAMES) and ``public_ids`` (the admitted public catalog's
    ``abilities.ids``) gives it a positive int id. Row 0, non-Gen-3 names, absent ids and invalid ids (non-int, bool,
    zero or negative) stay False."""
    from collections.abc import Mapping
    import numpy as np
    from pokezero.dex import normalize_id
    if type(ability_names) not in (list, tuple) or not isinstance(public_ids, Mapping):
        raise ValueError('Trace copy admission needs the engine ability names and a public ability id mapping')
    mask = np.zeros(len(ability_names), bool)
    for row, name in enumerate(ability_names):
        key = normalize_id(name) if row and type(name) is str else ''
        value = public_ids.get(key, 0) if key in GEN3_TRACE_NAMES else 0
        mask[row] = type(value) is int and value > 0
    return mask


def with_admitted_trace_copy(engine_table, ability_names, public_ids):
    """``engine_table`` with its entry table's ``trace_copy`` replaced by ``admitted_trace_copy`` (a new table; the
    given table and its arrays are never mutated). Called by the host admission owner BEFORE the table is digested,
    registered or bound by a public catalog.

    - A table with no entry table, or whose entry table has no ``trace_copy``, is returned unchanged (entry_trace
      already refuses every copy for it, :28-29).
    - With no engine ability names or no public ability mapping nothing can be admitted: ``trace_copy`` becomes None,
      so entry_trace refuses every copy, the measured Levitate/Pressure masks included.
    - The measured Levitate/Pressure masks entry_trace ORs in (:35-37) never widen the rule: if the table has a Trace
      holder row and a Levitate or Pressure row is not admitted by the rule, this raises ValueError.
    """
    from collections.abc import Mapping
    import numpy as np
    entry = getattr(engine_table, 'entry', None)
    if entry is None or getattr(entry, 'trace_copy', None) is None:
        return engine_table
    rows = int(np.shape(entry.trace_copy)[0])
    if type(ability_names) not in (list, tuple) or not isinstance(public_ids, Mapping):
        return engine_table._replace(entry=entry._replace(trace_copy=None))
    if len(ability_names) != rows:
        raise ValueError('Trace copy admission: engine ability names differ from the entry table rows')
    mask = admitted_trace_copy(ability_names, public_ids)
    holders = np.zeros(rows, bool) if entry.trace is None else np.asarray(entry.trace, bool)
    measured = np.asarray(entry.levitate, bool)
    if entry.pressure is not None:
        measured = measured | np.asarray(entry.pressure, bool)
    if holders.shape != (rows,) or measured.shape != (rows,):
        raise ValueError('Trace copy admission: entry table ability masks differ in rows')
    if bool(holders.any()) and bool(np.any(measured & ~mask)):
        raise ValueError('Trace copy admission: a measured copy mask row has no positive public ability id')
    return engine_table._replace(entry=entry._replace(trace_copy=jnp.asarray(mask)))
