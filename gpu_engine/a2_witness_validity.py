"""Observation parity: the witness validity precondition for the own-PP comparison.

Own PP stays compared between the Python ledger encoder and the owning wire encoder on witness runs. Both charge
Pressure's extra PP against a foe whose species is always-Pressure in the set source they are bound to
(own_moves.pressure_species). A witness run binds a literal universe built from the authored sets of the run's
witnesses, so the comparison is only meaningful when that universe and the declared set source agree, for every
species the witness shows, on whether the species is always-Pressure.

A witness PASSES when, for each species present in it, the always-Pressure answer of the universe its run binds equals
the bound source's:
- a witness bound to a DECLARED universe (pokezero.a2.belief_universe.v1, run in its own universe) is checked against
  that universe's declared variants;
- every other witness runs in the pooled literal universe of the registered witness set, so both its own authored sets
  and the pooled sets of all undeclared witnesses must agree. Together these make the answer the same for any run
  roster that contains the witness: an always-Pressure species stays so in every subset of an all-Pressure pool, and a
  species the witness itself authors without Pressure is never always-Pressure in a roster containing it.

Standard library only. ``pressure_species`` is passed in (the reader's own function); ``bound`` is that function's
answer on the declared set source.
"""
import json
import re

SCHEMA = 'pokezero.a2.witness_pressure_validity.v1'


def normalize_id(value):
    """pokezero.dex.normalize_id's rule."""
    return re.sub(r'[^a-z0-9]+', '', str(value or '').lower())


class _Variant:
    __slots__ = ('ability',)

    def __init__(self, ability):
        self.ability = ability


class _Universe:
    __slots__ = ('variants',)

    def __init__(self, variants):
        self.variants = variants


class LiteralUniverse:
    """A set source over authored sets: ``universes[species].variants[i].ability``, the shape pressure_species reads."""

    def __init__(self, teams_list=(), declared=None):
        grouped = {}
        for teams in teams_list:
            for team in teams:
                for member in team:
                    grouped.setdefault(normalize_id(member['species']), set()).add(normalize_id(member.get('ability') or ''))
        for species, variants in (declared or {}).items():
            grouped[normalize_id(species)] = {normalize_id(v.get('ability') or '') for v in variants}
        self.universes = {species: _Universe([_Variant(a) for a in sorted(abilities)]) for species, abilities in grouped.items()}


def species_of(teams):
    return sorted({normalize_id(member['species']) for team in teams for member in team})


def _scenario_name(key):
    return key.rsplit('/', 1)[-1]


def check(witnesses, bound, pressure_species, universes=None):
    """``witnesses``: {key: teams}; ``universes``: {name: belief universe document} for witnesses run in a declared
    universe (bound by the document's ``scenarios``). Returns the per-witness results (PASS, or FAIL with the failing
    species and the scope that disagrees)."""
    if type(bound) is not frozenset:
        raise TypeError('bound must be pressure_species(declared source), a frozenset of species ids')
    declared_of = {}
    for name, universe in sorted((universes or {}).items()):
        if type(universe) is not dict or universe.get('schema') != 'pokezero.a2.belief_universe.v1':
            raise ValueError(f'universe {name} is not a pokezero.a2.belief_universe.v1 document')
        for scenario in universe.get('scenarios', ()):
            if scenario in declared_of:
                raise ValueError(f'scenario {scenario} is bound to two declared universes')
            declared_of[scenario] = (name, pressure_species(LiteralUniverse(declared=universe['species'])))
    undeclared = [teams for key, teams in witnesses.items() if _scenario_name(key) not in declared_of]
    pooled = pressure_species(LiteralUniverse(undeclared))
    results = {}
    for key, teams in sorted(witnesses.items()):
        failures = []
        declared = declared_of.get(_scenario_name(key))
        own = None if declared else pressure_species(LiteralUniverse([teams]))
        for species in species_of(teams):
            expected = species in bound
            if declared:
                if (species in declared[1]) != expected:
                    failures.append(dict(species=species, bound=expected, witness=species in declared[1],
                                         scope='declared universe ' + declared[0]))
            elif (species in own) != expected:
                failures.append(dict(species=species, bound=expected, witness=species in own, scope='witness'))
            elif (species in pooled) != expected:
                failures.append(dict(species=species, bound=expected, witness=species in pooled, scope='registered set'))
        results[key] = dict(status='FAIL' if failures else 'PASS', species=species_of(teams), failures=failures,
                            universe=declared[0] if declared else 'pooled')
    return results


def document(witnesses, bound, pressure_species, *, source_hash, head, universes=None):
    results = check(witnesses, bound, pressure_species, universes)
    return dict(schema=SCHEMA, source_hash=source_hash, head=head, bound_pressure_species=sorted(bound),
                witnesses=len(results), failing=sorted(k for k, v in results.items() if v['status'] != 'PASS'),
                results=results)


def refuse_unless_pass(result_document, witness_key):
    """The evaluator's gate: a witness is admitted only with a PASS result in the frozen file."""
    result = result_document.get('results', {}).get(witness_key)
    if result is None or result.get('status') != 'PASS':
        raise ValueError(f'witness {witness_key} has no PASS pressure-validity result')
    return True


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--witnesses', required=True, help="JSON {'<dir>/<scenario>': teams} of the registered witness set")
    p.add_argument('--set-source', required=True)
    p.add_argument('--root', required=True, help='the declared set source root')
    p.add_argument('--head', required=True)
    p.add_argument('--universes', default=None, help='JSON {name: belief universe document} of the declared universes')
    p.add_argument('--out', required=True)
    a = p.parse_args(argv)
    from pokezero import set_source
    from pokezero.own_moves import pressure_species
    source = set_source.load_source(a.set_source, a.root)
    witnesses = json.load(open(a.witnesses, encoding='utf-8'))
    universes = json.load(open(a.universes, encoding='utf-8')) if a.universes else None
    doc = document(witnesses, pressure_species(source), pressure_species,
                   source_hash=source.metadata.source_hash, head=a.head, universes=universes)
    with open(a.out, 'w', encoding='utf-8') as stream:
        json.dump(doc, stream, indent=1, sort_keys=True)
    print(json.dumps(dict(witnesses=doc['witnesses'], failing=doc['failing'])))
    return 0 if not doc['failing'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
