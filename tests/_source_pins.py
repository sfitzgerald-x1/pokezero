"""The engine's source-pin tables, read from the files' text (stdlib only; no engine import), shared by the tests that
bind them.

PIN_COUNTS is the one place a pinned file is added or dropped: each table's size is a deliberate review act, asserted
by tests/test_gpu_engine_source_pin_refresh.py against the same tables scripts/refresh_source_pins.py rewrites.
Every other test reads tables through `table()` and the counts through PIN_COUNTS, so a new pin edits one number here
instead of every test that once repeated it."""
import ast
import hashlib
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / 'gpu_engine'
# (file, table) -> entries. SOURCE_PINS / MAPPING_PINS are sorted by file; DOMAIN_PINS / KERNEL_PINS hold one entry per
# transition-domain module, in their module list's order.
PIN_COUNTS = {
    ('engine_source_frame_witness.py', 'SOURCE_PINS'): 116,   # Rage / Leppa batch: berries, power_markers; wave 3 (W08 / W12): future_attack, gated_moves; wave 4 (W16): stockpile; wave 5 (W06): locked_moves; wave 6 (W07): two_turn; wave 7 (W10): restrictions; W17: party_order, special_damage; wave 10 (W24): item_transfer; wave 11 (W26): copy_moves; wave 12 (W27): reflect_steal; wave 13 (W25): caller_wire, callers; includes residual_order, transform, infatuation, forecast, request_law, ohko, formula_moves, side_conditions, random_power (W03b), residual_volatiles (wave-1 integration, W13) and held_extra, markers, multihit (wave 2, W05)
    ('chance_consumers_pins.py', 'SOURCE_PINS'): 17,   # wave-1 integration: residual_volatiles.py (FAINT_CLEAR feeds the residual_ties holder proof); wave 2: held_extra.py (imported directly by the planner)
    ('chance_consumers_pins.py', 'DOMAIN_PINS'): 53,   # Rage / Leppa batch: berries.py, power_markers.py; W03b: random_power.py (between pursuit and request_law); wave-1: residual_volatiles.py (after residual_order); wave 2 (W05): held_extra.py, markers.py, multihit.py; wave 3 (W08 / W12): future_attack.py, gated_moves.py (after formula_moves); wave 4 (W16): stockpile.py; wave 5 (W06): locked_moves.py (between linked_traps and markers); wave 6 (W07): two_turn.py (after transition); wave 7 (W10): restrictions.py (after residual_volatiles); W17: party_order.py (after ohko), special_damage.py (after solar_beam); wave 10 (W24): item_transfer.py (between infatuation and items); wave 11 (W26): copy_moves.py (between combat and critical); wave 12 (W27): reflect_steal.py (between random_power and request_law); wave 13 (W25): caller_wire.py, callers.py (between berries and combat)
    ('phase_d_chance.py', 'SOURCE_PINS'): 17,   # wave-1 integration: residual_volatiles.py; wave 2: held_extra.py; as chance_consumers_pins
    ('phase_d_chance.py', 'DOMAIN_PINS'): 53,
    ('ordinary_law.py', 'MAPPING_PINS'): 6,
    ('ordinary_law.py', 'DOMAIN_PINS'): 53,
    ('conditional_law.py', 'MAPPING_PINS'): 4,
    ('conditional_law.py', 'KERNEL_PINS'): 53,
}
# per-module tables -> (file holding the module list, list name); the gates require the table to name it in order
DOMAIN_TABLES = {
    ('chance_consumers_pins.py', 'DOMAIN_PINS'): ('chance_consumers.py', 'DOMAIN_MODULES'),
    ('phase_d_chance.py', 'DOMAIN_PINS'): ('phase_d_chance.py', 'DOMAIN_MODULES'),
    ('ordinary_law.py', 'DOMAIN_PINS'): ('chance_consumers.py', 'DOMAIN_MODULES'),
    ('conditional_law.py', 'KERNEL_PINS'): ('conditional_law.py', 'KERNEL_MODULES'),
}


def assignment(file, name, text=None):
    """The value node of the module-level `name = ...` in gpu_engine/`file` (or in `text`)."""
    tree = ast.parse((ENGINE / file).read_text() if text is None else text)
    return next(n.value for n in tree.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in n.targets))


def table(file, name, text=None):
    """A pin table's literal, as the module that holds it would load it."""
    return ast.literal_eval(assignment(file, name, text))


def modules(file, name, text=None):
    """A module list (`NAME = tuple("a b c".split())`) as its names, in order."""
    source = (ENGINE / file).read_text() if text is None else text
    return re.search(rf'^{name} = tuple\("([^"]*)"\.split\(\)\)$', source, re.M).group(1).split()


def sha(name, root=ENGINE):
    return hashlib.sha256((root / name).read_bytes()).hexdigest()


def domain_digest(names, read):
    """The single transition-domain digest the per-module tables replaced: sha256 over name, NUL, bytes, NUL in order."""
    return hashlib.sha256(b''.join(n.encode() + b'\0' + read(n + '.py') + b'\0' for n in names)).hexdigest()
