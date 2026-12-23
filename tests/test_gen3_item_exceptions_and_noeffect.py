"""Items 36 and 96: which Gen 3 items share an engine id, which keep their own, and which are refused.

Item 36: the 54 Gen 3 items with no battle effect share ONE non-empty id (1, distinct from 0 = no item); Mail keeps its
own id; the 60 items with a battle effect keep one id each.
Item 96: the 13 past-generation items and Berry Juice (14 names) are refused by name. They never get an id and never
become the shared no-effect id or "no item".

The names are written out here, not read from gpu_engine.ported, so a change there cannot change the expectation.
Stdlib only; the full 129-name vocabulary comes from a committed fixture.
"""
import json
from pathlib import Path
import unittest

from gpu_engine import ported

ROOT = Path(__file__).resolve().parents[1]
FULL_VOCABULARY = ROOT / 'tests' / 'fixtures' / 'kernel_witness' / 'part1_pool_metadata.json'

NOEFFECT = tuple((
    'belueberry blukberry clawfossil cornnberry diveball domefossil dragonscale durinberry enigmaberry fastball '
    'firestone friendball greatball grepaberry heavyball helixfossil hondewberry kelpsyberry leafstone levelball '
    'loveball lureball luxuryball magostberry masterball moonball moonstone nanabberry nestball netball nomelberry '
    'oldamber pamtreberry pinapberry pokeball pomegberry premierball qualotberry rabutaberry razzberry repeatball '
    'rootfossil safariball spelonberry sportball sunstone tamatoberry thunderstone timerball ultraball upgrade '
    'waterstone watmelberry wepearberry').split())
EFFECT = tuple((
    'aguavberry apicotberry aspearberry blackbelt blackglasses brightpowder charcoal cheriberry chestoberry '
    'choiceband deepseascale deepseatooth dragonfang figyberry focusband ganlonberry hardstone iapapaberry kingsrock '
    'lansatberry laxincense leftovers leppaberry liechiberry lightball luckypunch lumberry machobrace magnet '
    'magoberry mentalherb metalcoat metalpowder miracleseed mysticwater nevermeltice oranberry pechaberry '
    'persimberry petayaberry poisonbarb quickclaw rawstberry salacberry scopelens seaincense sharpbeak shellbell '
    'silkscarf silverpowder sitrusberry softsand souldew spelltag starfberry stick thickclub twistedspoon whiteherb '
    'wikiberry').split())
PAST = tuple((
    'berry berserkgene bitterberry burntberry goldberry iceberry mintberry miracleberry mysteryberry pinkbow '
    'polkadotbow przcureberry psncureberry').split())
REFUSED = (*PAST, 'berryjuice')
SHARED = '#noeffect'


def vocabulary(plist, items):
    """A pool vocabulary that satisfies every id the list names, with the given item list."""
    ids = {key: set(names) for key, names in plist.referenced_ids().items()}
    ids['species'].add('snorlax');ids['types'].add('normal');ids['moves'].add('tackle');ids['abilities'].add('thickfat')
    out = {key: ['_none', *sorted(names - {'_none'})] for key, names in ids.items()}
    out['items'] = list(items)
    return out


def holder(vocab, item):
    """A complete member holding item id `item` (an index into the vocabulary)."""
    at = lambda key, name: vocab[key].index(name)
    return ported.Member(0, 0, at('species', 'snorlax'), (at('types', 'normal'), 0), (at('moves', 'tackle'), 0, 0, 0),
                         item, at('abilities', 'thickfat'))


class ItemListTests(unittest.TestCase):
    def test_the_four_groups_partition_the_gen3_item_vocabulary(self):
        self.assertEqual((len(NOEFFECT), len(EFFECT), len(PAST), len(REFUSED)), (54, 60, 13, 14))
        groups = (NOEFFECT, EFFECT, ('mail',), REFUSED)
        union = set().union(*groups)
        self.assertEqual(len(union), sum(map(len, groups)))   # no name twice, within or across groups
        self.assertEqual(len(union), 129)
        raw = json.loads(FULL_VOCABULARY.read_text(encoding='utf-8'))['vocabulary']['items']
        self.assertEqual(set(raw) - {'_none'}, union)

    def test_the_engine_lists_are_these_names(self):
        self.assertEqual(ported.GEN3_NOEFFECT_ITEMS, frozenset(NOEFFECT))
        self.assertEqual(ported.GEN3_EFFECT_ITEMS, frozenset(EFFECT))
        self.assertEqual((ported.NONE_ID, ported.SHARED_NOEFFECT_ITEM, ported.MAIL), ('_none', SHARED, 'mail'))


class SharedIdTests(unittest.TestCase):
    """Item 36."""

    def setUp(self):
        self.plist = ported.load()
        self.vocab = vocabulary(self.plist, ported.LINEAGE2_ITEMS)

    def test_ids_are_distinct_and_the_shared_id_is_not_no_item(self):
        items = ported.LINEAGE2_ITEMS
        self.assertEqual(items, ('_none', SHARED, *sorted((*EFFECT, 'mail'))))
        self.assertEqual((len(items), len(set(items))), (63, 63))
        self.assertEqual((items.index('_none'), items.index(SHARED)), (0, 1))
        own = {name: items.index(name) for name in (*EFFECT, 'mail')}
        self.assertEqual(sorted(own.values()), list(range(2, 63)))
        self.assertFalse(set(NOEFFECT) & set(items))   # the 54 have no id of their own

    def test_the_admission_adapter_keeps_every_id_and_names_the_shared_one_as_a_held_item(self):
        adapted = ported.admit_lineage2_vocabulary(self.vocab, ported=self.plist)
        self.assertEqual(adapted['items'][0], '_none')
        self.assertIn(adapted['items'][1], NOEFFECT)
        self.assertEqual(adapted['items'][2:], list(ported.LINEAGE2_ITEMS[2:]))
        for item in (0, 1):
            self.assertEqual(ported.unported([holder(adapted, item)], adapted, ported=self.plist, require_complete=True), ())

    def test_every_one_of_the_54_is_admitted_as_a_no_effect_item_and_nothing_else_is(self):
        self.assertEqual(self.plist.noop_items, frozenset(NOEFFECT))

    def test_mail_is_judged_as_mail_never_as_a_no_effect_item(self):
        adapted = ported.admit_lineage2_vocabulary(self.vocab, ported=self.plist)
        found = ported.unported([holder(adapted, ported.LINEAGE2_ITEMS.index('mail'))], adapted, ported=self.plist)
        self.assertEqual({(f.kind, f.id) for f in found}, set() if 'mail' in self.plist.items else {('item', 'mail')})
        self.assertNotIn('mail', self.plist.noop_items)

    def test_an_own_id_for_a_no_effect_item_is_refused(self):
        for name in NOEFFECT:
            with self.subTest(name), self.assertRaisesRegex(ported.PortedFragmentError, 'raw no-effect names'):
                ported.adapt_shared_item_vocabulary(dict(self.vocab, items=[*ported.LINEAGE2_ITEMS, name]),
                                                    ported=self.plist)

    def test_two_effect_items_cannot_share_an_id_and_none_can_lose_its_own(self):
        for name in (*EFFECT, 'mail'):
            items = [SHARED if i > 1 and item == name else item for i, item in enumerate(ported.LINEAGE2_ITEMS)]
            with self.subTest(name), self.assertRaises(ported.PortedFragmentError):
                ported.adapt_shared_item_vocabulary(dict(self.vocab, items=items), ported=self.plist)
            with self.subTest(name, removed=True), self.assertRaisesRegex(ported.PortedFragmentError, f"missing .*'{name}'"):
                ported.adapt_shared_item_vocabulary(
                    dict(self.vocab, items=[i for i in ported.LINEAGE2_ITEMS if i != name]), ported=self.plist)


class RefusedNameTests(unittest.TestCase):
    """Item 96."""

    def setUp(self):
        self.plist = ported.load()
        self.shared = vocabulary(self.plist, ported.LINEAGE2_ITEMS)

    def test_no_engine_list_holds_a_refused_name(self):
        for name in REFUSED:
            with self.subTest(name):
                self.assertNotIn(name, ported.LINEAGE2_ITEMS)
                self.assertNotIn(name, ported.GEN3_NOEFFECT_ITEMS)
                self.assertNotIn(name, ported.GEN3_EFFECT_ITEMS)
                self.assertNotIn(name, self.plist.items)
                self.assertNotIn(name, self.plist.noop_items)
                self.assertNotIn(name, self.plist.referenced_ids()['items'])

    def test_a_shared_id_vocabulary_with_a_refused_name_is_refused_by_name(self):
        """Appended, in place of no item, and in place of the shared id: each is refused, so no id is ever assigned."""
        for name in REFUSED:
            with self.subTest(name, at='own id'), \
                    self.assertRaisesRegex(ported.PortedFragmentError, rf"unexpected \['{name}'\]"):
                ported.admit_lineage2_vocabulary(dict(self.shared, items=[*ported.LINEAGE2_ITEMS, name]),
                                                 ported=self.plist)
            for index in (0, 1):
                items = list(ported.LINEAGE2_ITEMS)
                items[index] = name
                with self.subTest(name, at=index), \
                        self.assertRaisesRegex(ported.PortedFragmentError, rf"must start with .*'{name}'"):
                    ported.admit_lineage2_vocabulary(dict(self.shared, items=items), ported=self.plist)

    def test_a_raw_vocabulary_holder_is_refused_by_name(self):
        """A raw per-name vocabulary lists all 129 names; a holder is still refused, under its own name."""
        raw = json.loads(FULL_VOCABULARY.read_text(encoding='utf-8'))['vocabulary']['items']
        vocab = vocabulary(self.plist, raw)
        for name in REFUSED:
            with self.subTest(name):
                found = ported.unported([holder(vocab, raw.index(name))], vocab, ported=self.plist, require_complete=True)
                self.assertEqual(found, (ported.Finding(0, 0, 'item', name, 'unported'),))
        for name in ('pokeball', 'leftovers', '_none'):   # controls: admitted on the same vocabulary
            self.assertEqual(ported.unported([holder(vocab, raw.index(name))], vocab, ported=self.plist,
                                             require_complete=True), ())


if __name__ == '__main__':
    unittest.main()
