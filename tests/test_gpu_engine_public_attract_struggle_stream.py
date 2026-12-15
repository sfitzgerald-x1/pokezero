"""Captured activation spellings retain their real sleep and raw consumers."""
from dataclasses import replace
import importlib.util
import json
import unittest


class ActivationGrammarTests(unittest.TestCase):
    def test_closed_attract_and_struggle_shapes(self):
        from gpu_engine.public_annotations import classify
        self.assertEqual(classify('|-activate|p1a: Nick|move: Attract|[of] p2a: Absol'), 'attract')
        self.assertEqual(classify('|-activate|p2a: Absol|move: Struggle'), 'target')
        for line in ('|-activate|p1a: Nick|move: Attract',
            '|-activate|p1a: Nick|Attract|[of] p2a: Absol',
            '|-activate|p1: Nick|move: Attract|[of] p2a: Absol',
            '|-activate|p1a: Nick|move: Attract|[of] p2: Absol',
            '|-activate|p1a: Nick|move: Attract|[of] p2a: Absol|extra',
            '|-activate|p1a: Nick|move: Attract|[from] ability: Cute Charm|[of] p2a: Absol',
            '|-activate|p2a: Absol|move: Struggle|extra',
            '|-activate|p2a: Absol|move: Struggle|[of] p1a: Nick'):
            self.assertIsNone(classify(line), line)


@unittest.skipUnless(importlib.util.find_spec('jax'), 'requires isolated JAX')
class ActivationStreamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from test_gpu_engine_public_switch_context import SwitchContextTests
        SwitchContextTests.setUpClass()
        cls.f = SwitchContextTests.f
        cls.step = cls.f.jax.jit(lambda s,c:cls.f.e.fold_chunk(s,c,cls.f.catalog))
        cls.encode = cls.f.jax.jit(lambda s,o,p:cls.f.e.encode(s,o,cls.f.catalog,observer_sides=p))
        cls._catalogs = {}

    @classmethod
    def at(cls, revision):
        """(catalog, fold, encode) compiled at ``revision``: the fixture's own catalog where it is that revision's,
        else the same source, dex, vocabulary and masks compiled at ``revision``."""
        from gpu_engine import v4_encoder
        if v4_encoder.catalog_rules(cls.f.catalog).revision == revision:
            return cls.f.catalog, cls.step, cls.encode
        if revision not in cls._catalogs:
            catalog = cls.f.e.compile_encoder(cls.f.source, cls.f.catalog.dex, cls.f.vocab, checkpoint_sha256='a'*64,
                                              feature_masks=cls.f.masks, simulator_revision=revision)
            cls._catalogs[revision] = (catalog, cls.f.jax.jit(lambda s,c:cls.f.e.fold_chunk(s,c,catalog)),
                cls.f.jax.jit(lambda s,o,p:cls.f.e.encode(s,o,catalog,observer_sides=p)))
        return cls._catalogs[revision]

    def consume(self, lines, owner=0, revision=None):
        from gpu_engine import public_wire
        import numpy as np
        catalog, step, _ = type(self).at(revision) if revision else (self.f.catalog, type(self).step, None)
        state = self.f.e.initialize(catalog,stream_ids=self.f.j.array([1],self.f.j.int32),
            owner_sides=np.array([owner],np.int32))
        host = public_wire.WireState()
        for line in lines:
            host,projections = public_wire.project_lines(host,[line],**self.f.e.wire_kwargs(catalog))
            for chunk in self.f.chunks(projections):
                state,error = step(state,chunk)
                self.assertEqual(error.tolist(),[0],line)
        return state,host

    def revision(self, label=None):
        """The full registered simulator revision: the transcript's (by its short label) or the fixture catalog's."""
        from gpu_engine import v4_encoder
        from pokezero import replay_rules as rr
        if label is None:
            return v4_encoder.catalog_rules(self.f.catalog).revision
        (full,) = [r for r in rr.DESCRIBED_REVISIONS if r.startswith(label)]
        return full

    def source(self, state, lines, owner, sleeping_side=None, revision=None):
        import numpy as np
        from pokezero import showdown
        revision = revision or self.revision()
        catalog, _, encode = type(self).at(revision)
        packet = self.f.request(owner)
        if sleeping_side == owner:
            packet['side']['pokemon'][1]['condition'] = '120/247 slp'
        own = self.f.e.parse_own_requests(catalog,[packet],owner_sides=[owner])
        out = encode(state,own,self.f.j.array([owner],self.f.j.int32)).observation
        self.assertEqual(out.admitted.tolist(),[True])
        parser = showdown._ReplayParser('activation-fixture',complete_prefix=True,
            hp_visibility={f'p{s+1}':'exact' if s==owner else 'percentage' for s in (0,1)},
            simulator_revision=revision)
        for line in [*lines,'|request|'+json.dumps(packet)]:parser._feed_line(line)
        replay = parser.snapshot()
        normalized = showdown.normalize_for_player(replay,player_id=f'p{owner+1}',
            configured_showdown_slot=f'p{owner+1}',format_id='gen3randombattle',set_source=self.f.public.source, simulator_revision=revision)
        masks = replace(showdown.DEFAULT_OBSERVATION_FEATURE_MASKS,exact_state=True,
            opponent_tendency_stats_block=True,feature_pack_last_move=True,transition_token_budget=0)
        expected = showdown.observation_from_player_state(normalized,category_vocab=self.f.vocab,
            spec=showdown.V4_REPLAY_OBSERVATION_SPEC,dex=self.f.catalog.dex,feature_masks=masks)
        np.testing.assert_allclose(np.asarray(out.numeric_features[0]),expected.numeric_features,atol=1e-6,rtol=0)
        for field in ('categorical_ids','attention_mask','legal_action_mask','token_type_ids'):
            np.testing.assert_array_equal(np.asarray(getattr(out,field)[0]),getattr(expected,field))

    def test_attract_preserves_consumed_belief_sleep_before_optional_cant_and_reentry(self):
        from gpu_engine import public_wire, public_inputs
        for side,ident,source,bench,species in ((0,'p1a: Nick','p2a: Absol','p1a: Gardevoir','Snorlax'),
                (1,'p2a: Absol','p1a: Nick','p2a: Gardevoir','Absol')):
            activation=f'|-activate|{ident}|move: Attract|[of] {source}'
            base=[*self.f.public.prefix,'|turn|1',f'|-start|{ident}|Attract',
                f'|-status|{ident}|slp|[from] move: Rest','|upkeep','|turn|2',f'|cant|{ident}|slp']
            for owner in (0,1):
              with self.subTest(side=side,owner=owner):
                before,host=self.consume(base,owner)
                self.assertTrue(bool(before.context.sleep.pending[0,side,0]))
                next_host,frame=public_wire.project_line(host,activation,**self.f.e.wire_kwargs(self.f.catalog))
                facts=[e for e in frame.events if e.kind==public_inputs.Kind.SLEEP]
                self.assertEqual(facts,[])
                self.assertFalse(any(e.kind==public_inputs.Kind.MOVE for e in frame.events))
                for cant in (False,True):
                  with self.subTest(side=side,owner=owner,cant=cant):
                    lines=base+[activation,activation]+([f'|cant|{ident}|Attract'] if cant else [])
                    state,_=self.consume(lines,owner)
                    self.assertEqual(int(state.context.sleep.skipped[0,side,0]),0)
                    self.assertTrue(bool(state.context.sleep.pending[0,side,0]))
                    self.source(state,lines,owner,side)
                    final=lines+['|upkeep','|turn|3',f'|switch|{bench}|Gardevoir, L80|100/100',
                        f'|switch|{ident}|{species}, L80|100/100 slp']
                    state,_=self.consume(final,owner)
                    self.assertEqual(int(state.context.sleep.count[0,side,0]),1)
                    self.source(state,final,owner,side)
                for bad in (activation.replace(ident,'p1a: Unknown',1),
                        activation.replace(source,source[:2]+': '+source.split(': ',1)[1]),
                        activation+'|extra'):
                  with self.subTest(side=side,owner=owner,bad=bad), self.assertRaises(ValueError):
                        public_wire.project_line(host,bad,**self.f.e.wire_kwargs(self.f.catalog))
                self.assertEqual(host.live,next_host.live)

    def test_april_and_december_attract_cleanup_transcripts_after_an_entrant_spikes_ko(self):
        """The raw actor's public fold on both simulator revisions' transcripts of the same play: Absol is infatuated by
        Nick; Nick switches to Gardevoir, which faints to Spikes; Nick returns. f76228a1 runs an Update after the
        switch action and ends the relation there (its silent |-end|); 24c80eef runs none before the replacement
        request, so Absol is still infatuated when Nick returns (its next |-activate| shows it). The device fold must
        match the Python reference on each transcript at every boundary: the public relation follows the protocol
        lines, with no engine state, so the actor-only path is revision-neutral by construction."""
        start=[*self.f.public.prefix,'|turn|1','|-sidestart|p1: p1|Spikes','|-start|p2a: Absol|Attract','|upkeep','|turn|2',
            '|switch|p1a: Gardevoir|Gardevoir, L80|100/100']
        tail=['|-damage|p1a: Gardevoir|0 fnt|[from] Spikes','|faint|p1a: Gardevoir','|',
            '|switch|p1a: Nick|Snorlax, L80|100/100']
        april=start+['|-end|p2a: Absol|Attract|[silent]']+tail+['|turn|3','|move|p2a: Absol|Struggle|p1a: Nick']
        december=start+tail+['|turn|3','|-activate|p2a: Absol|move: Attract|[of] p1a: Nick','|cant|p2a: Absol|Attract']
        for label,lines in (('f76228a1',april),('24c80eef',december)):
            for owner in (0,1):
                with self.subTest(revision=label,owner=owner):
                    for cut in range(len(self.f.public.prefix)+1,len(lines)+1):
                      with self.subTest(revision=label,owner=owner,cut=cut):
                        # the device compiled at the transcript's own revision, against the reference at that revision
                        revision=self.revision(label)
                        state,_=self.consume(lines[:cut],owner,revision=revision)
                        self.source(state,lines[:cut],owner,revision=revision)

    def test_struggle_announcement_does_not_synthesize_move_or_pp(self):
        from gpu_engine import public_wire,public_inputs
        for owner in (0,1):
          with self.subTest(owner=owner):
            base=[*self.f.public.prefix,'|turn|1']
            before,host=self.consume(base,owner)
            _,frame=public_wire.project_line(host,'|-activate|p2a: Absol|move: Struggle',
                **self.f.e.wire_kwargs(self.f.catalog))
            self.assertFalse(any(e.kind==public_inputs.Kind.MOVE for e in frame.events))
            self.assertFalse(any(e.kind==public_inputs.Kind.SLEEP for e in frame.events))
            lines=base+['|-activate|p2a: Absol|move: Struggle']
            state,_=self.consume(lines,owner)
            self.source(state,lines,owner)
            import numpy as np
            for field in ('move_ids','uses','last_kind','last_id'):
              with self.subTest(owner=owner,field=field):
                np.testing.assert_array_equal(getattr(state.context.moves,field),getattr(before.context.moves,field))
            np.testing.assert_array_equal(state.context.refresh.controller.first_selected,before.context.refresh.controller.first_selected)
            lines+=['|move|p2a: Absol|Struggle|p1a: Nick']
            state,_=self.consume(lines,owner)
            self.source(state,lines,owner)
