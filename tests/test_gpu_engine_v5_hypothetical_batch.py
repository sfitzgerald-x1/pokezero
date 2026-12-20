"""Tiny original hypothetical components; no model/Native/game/scientific bank."""
from dataclasses import replace
import importlib
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch
import jax
import jax.numpy as j
import numpy as np

from gpu_engine import v5_hypothetical_batch as batch,v5_public_world as world,v5_public_branch as branch
from gpu_engine import v5_observation as observation,transition,private_team
from pokezero import v5_contract as contract
from pokezero.v5_model import V5ModelConfig

# An independent API bootstrap can be supplied while the separate provider
# lane is not yet merged. It is immutable ORIGINAL source, never a fake grid.
if importlib.util.find_spec('gpu_engine.v5_depth1_provider') is None and os.environ.get('POKEZERO_V5_GRID_API_DIR'):
    import gpu_engine
    gpu_engine.__path__.append(os.environ['POKEZERO_V5_GRID_API_DIR'])
from gpu_engine.v5_depth1_provider import GridCell,GridBatch


class LayoutTests(unittest.TestCase):
    def test_b8_global8_layout_and_drift_are_not_row_inferred(self):
        from typing import NamedTuple
        class Row(NamedTuple):
            row:object
            binding:object
        global8=j.arange(8,dtype=j.uint32)
        original=Row(j.array([[9,10]],j.int32),global8)
        stacked,layout=batch._stack([original]*8)
        self.assertEqual(stacked.row.shape,(8,2));self.assertIs(stacked.binding,global8)
        restored=batch._take(stacked,layout,7,8)
        self.assertEqual(restored.row.shape,(1,2));self.assertIs(restored.binding,global8)
        with self.assertRaises(ValueError):batch._stack([original,original._replace(binding=global8+1)])
        with self.assertRaises(ValueError):batch._take(stacked._replace(binding=j.tile(global8,(8,1))),layout,0,8)

    def test_chance_bounds_and_outer_trace_refuse_before_execution(self):
        good=transition.ChanceInputs(j.zeros((1,2,12),j.int32),*[j.zeros((1,2),j.int32) for _ in range(4)],j.zeros(1,j.int32))
        batch._chance(good)
        effect=j.zeros((1,2,len(transition.EFFECT_BOUNDS)),j.int32)
        batch._chance(good._replace(effect=effect.at[0,1,4].set(1)))
        with self.assertRaises(ValueError):batch._chance(good._replace(effect=effect.at[0,1,4].set(2)))
        with self.assertRaises(ValueError):batch._chance(good._replace(effect=effect[...,:4]))
        batch._chance(good._replace(shed_skin=j.array([[0,99]],j.int32)))
        for bad in (j.array([[-1,99]],j.int32),j.array([[0,100]],j.int32),
                    j.zeros((1,2,1),j.int32),j.zeros((1,2),j.float32)):
            with self.subTest(shed_skin=bad),self.assertRaises(ValueError):batch._chance(good._replace(shed_skin=bad))
        with self.assertRaises(ValueError):batch._chance(good._replace(draws=good.draws.at[0,0,0].set(2)))
        with self.assertRaises(ValueError):jax.jit(lambda dummy:batch._host() or dummy)(j.array(0))

    def test_mixed_optional_chance_presence_cannot_stack_so_grid_refuses_it_by_name(self):
        # Production finding B: a historical (six-field) and an explicit current (ten-field) block with identical
        # required fields each pass the per-block checks, but their device trees differ, so they cannot share a chunk.
        from gpu_engine import v5_depth1_provider as provider
        historical=transition.ChanceInputs(j.zeros((1,2,12),j.int32),*[j.zeros((1,2),j.int32) for _ in range(4)],j.zeros(1,j.int32))
        current=historical._replace(effect=j.zeros((1,2,len(transition.EFFECT_BOUNDS)),j.int32),shed_skin=j.zeros((1,2),j.int32),
            random_power=j.zeros((1,2),j.int32),residual_ties=j.zeros((1,transition.RESIDUAL_TIES_COLUMNS),j.int32))
        for value in (historical,current):batch._chance(value);provider.check_grid_chance(value)
        for pair in ((historical,current),(current,historical)):
            with self.subTest(order=[x.effect is None for x in pair]):
                with self.assertRaisesRegex(ValueError,'same original row tree structure required'):batch._stack(list(pair))
                with self.assertRaisesRegex(ValueError,'^'+provider.MIXED_CHANCE_PRESENCE+': effect,shed_skin,random_power,residual_ties$'):
                    provider.check_grid_chance_presence(pair)
        # Homogeneous grids, and a mix in only one stream (named alone), keep their existing admission/refusal.
        provider.check_grid_chance_presence((historical,historical));provider.check_grid_chance_presence((current,current))
        with self.assertRaisesRegex(ValueError,provider.MIXED_CHANCE_PRESENCE+': residual_ties$'):
            provider.check_grid_chance_presence((current,current._replace(residual_ties=None)))

    def test_transport_is_distinct_deterministic_and_preserves_original_global_and_physics(self):
        from types import SimpleNamespace as NS
        from typing import NamedTuple
        class Cursor(NamedTuple):
            stream_id:object
            binding:object
        class Record(NamedTuple):
            stream_ids:object
            origin_binding:object
        class Core(NamedTuple):
            cursor:object
            weather_profile:object
            physical:object
        global8=j.arange(8,dtype=j.uint32);cursor=Cursor(j.array([3401],j.int32),global8)
        record=Record(cursor.stream_id,j.arange(8,dtype=j.uint32)[None,:])
        physical=j.array([[3,4,5]],j.int32)
        row=batch._PreparedRow(Core(cursor,record,physical),(cursor,cursor),(cursor,cursor),record)
        root=NS(history=NS(stream_id=3401),origin_sha256='a'*64)
        cell=GridCell(contract.DecisionAddress(3401,2,1),0,0,1,2)
        transported=[]
        for index in range(8):
            value,mapping=batch._transport(row,root,cell,index+1,index,padding=index if index>3 else None)
            repeated,again=batch._transport(row,root,cell,index+1,index,padding=index if index>3 else None)
            self.assertEqual(mapping,again);self.assertEqual(value.core.cursor.stream_id.tolist(),[index+1])
            self.assertIs(value.core.cursor.binding,global8);self.assertIs(value.core.physical,physical)
            self.assertEqual(mapping['original_stream'],3401);self.assertEqual(mapping['address']['owner'],1)
            np.testing.assert_array_equal(value.record.origin_binding,repeated.record.origin_binding)
            transported.append(value)
        batch._unique_transport(transported)
        with self.assertRaisesRegex(ValueError,'unique'):batch._unique_transport([transported[0]]*8)
        with self.assertRaises(ValueError):batch._transport(row,root,cell,2**31,0)
        self.assertEqual(row.core.cursor.stream_id.tolist(),[3401])

    def test_mixed_owner_selection_uses_two_genuine_row_fields_and_never_global8(self):
        zero=observation.Observation(*(j.zeros((8,2),j.int32) for _ in range(12)))
        one=observation.Observation(*(j.ones((8,2),j.int32) for _ in range(12)))
        owners=j.array([0,1,0,1,1,0,1,0],j.int32)
        result=batch._own_view((zero,one),owners)
        for value in result:np.testing.assert_array_equal(value,j.repeat(owners[:,None],2,axis=1))
        with self.assertRaises(ValueError):batch._own_view((zero,one._replace(error=j.arange(8,dtype=j.uint32))),owners)


class ActualBatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import test_gpu_engine_v5_public_world as fixture
        fixture.PublicWorldTests.setUpClass();cls.f=fixture.PublicWorldTests();cls.runtime=cls.f.runtime
        census=contract.source_variant_census(cls.f.source)
        labels=contract.LabelVocabulary(census['source_rows_sha256'],tuple(cls.f.catalog.moves.names[1:]),census['species_variants'])
        category=np.asarray(private_team.vocabulary_binding(cls.f.catalog.vocabulary),dtype='>u4').tobytes().hex()
        config=V5ModelConfig(cls.f.catalog.vocabulary.size,category,labels,width=8,layers=1,attention_heads=2,
            expert_width=8,value_hidden=(8,8))
        cls.adapter=observation.compile_adapter(cls.f.catalog,model_config=config)
        root,start,history,static=cls.f.fixture(spent=True,slow_own=True)
        retained=world.public_carry(history,cls.runtime);roots=[]
        for seed in (5,6):
            value=world.materialize(root,start,prepared=cls.f.f.prepared,history=history,own_static=static,seed=seed,retained=retained)
            assert value.branch is not None,value.refusals;roots.append(value.branch)
        cls.roots=tuple(roots)
        draws=j.zeros((1,2,12),j.int32).at[:,:,4].set(1).at[:,:,5].set(0)
        cls.chance=transition.ChanceInputs(draws,*[j.zeros((1,2),j.int32) for _ in range(4)],j.zeros(1,j.int32))

    def _batched_and_scalar(self):
        # Shared set-up for parts a-c below. The original test was split into parts a-d, each run in its own
        # process, so that no single process compiles enough large programs to exhaust the per-process mapping limit.
        # TWO distinct worlds/actions share one real B2 numerical kernel call.
        cells=(GridCell(self.roots[0].root.address,0,0,0,0),GridCell(self.roots[1].root.address,1,1,1,0),
            GridCell(self.roots[0].root.address,0,0,4,0))
        executor=batch._executor(self.roots[0].prepared,self.adapter)
        # Numerical comparisons use device output via the immutable executor.
        original_contexts=[executor.prepare_row(self.roots[i]) for i in (0,1)]
        contexts=[batch._transport(value,self.roots[i],cells[i],i+1,i)[0] for i,value in enumerate(original_contexts)]
        core,layout=batch._stack([x.core for x in contexts]);pub,_=batch._stack([x.publics for x in contexts])
        streams,_=batch._stack([x.streams for x in contexts]);profiles,_=batch._stack([x.record for x in contexts])
        chance,_=batch._stack([self.chance,self.chance]);choices=j.array([[0,0],[1,0]],j.int32)
        routes=executor.route(core,choices)
        engine_actions=j.stack([x.engine_action for x in routes],axis=1)
        result=jax.block_until_ready(executor.run(core,pub,streams,profiles,engine_actions,chance,j.ones(2,bool)))
        scalar_results=[branch.step(self.roots[row],choice,chance_inputs=self.chance,hypothetical_profiles=True)
            for row,choice in enumerate(((0,0),(1,0)))]
        return original_contexts,contexts,routes,result,scalar_results

    def test_batched_original_kernel_full_public29_equals_scalar_and_preserves_unknown_cell__a_route_good_and_state(self):
        """Part of the original batched-kernel test: B2 routes and good rows, and the B2 state equals each scalar step."""
        original_contexts,contexts,routes,result,scalar_results=self._batched_and_scalar()
        self.assertTrue(bool((routes[0].admitted&routes[1].admitted).all()))
        if not bool(result.good.all()):
            comparison=[]
            for row,scalar in enumerate(scalar_results):
                different=[]
                for name in result.frame.state._fields:
                    if not np.array_equal(np.asarray(getattr(result.frame.state,name))[row:row+1],np.asarray(getattr(scalar.state,name))):different.append(name)
                comparison.append(dict(state_different=different,
                    batch_raw=np.asarray(result.frame.callbacks.words)[row,:int(result.frame.callbacks.count[row])].tolist(),
                    scalar_raw=np.asarray(scalar.raw_frame.callbacks.words)[0,:int(scalar.raw_frame.callbacks.count[0])].tolist(),
                    initial_public=[dict(hp=np.asarray(x.hp).tolist(),maximum=np.asarray(x.maximum).tolist(),status=np.asarray(x.status).tolist(),owner=np.asarray(x.causal.owner).tolist()) for x in contexts[row].streams]))
            Path('/tmp/pokezero-v5-batch-diagnostic.json').write_text(json.dumps(comparison))
        self.assertEqual(result.good.tolist(),[True,True],msg=str((result.diagnostics.tolist(),
            [(x.refusals,x.diagnostics) for x in scalar_results])))
        for row,scalar in enumerate(scalar_results):
            self.assertFalse(scalar.refusals,(scalar.refusals,scalar.diagnostics))
            for actual,expected in zip(jax.tree.leaves(result.frame.state),jax.tree.leaves(scalar.state),strict=True):
                np.testing.assert_array_equal(actual[row:row+1],expected)

    def test_batched_original_kernel_full_public29_equals_scalar_and_preserves_unknown_cell__b_full_words(self):
        """Part of the original batched-kernel test: each owner's B2 FULL words equal the scalar frame's consumed words."""
        original_contexts,contexts,routes,result,scalar_results=self._batched_and_scalar()
        import gc
        from gpu_engine import engine_execution_completeness as accounting
        from gpu_engine import v5_hypothetical_profile as profiles
        # Host copies of the completed B2 FULL frames the comparison reads, and completed scalar consume inputs.
        batched_frames=tuple((np.asarray(result.frames[owner].words),np.asarray(result.frames[owner].valid)) for owner in (0,1))
        jax.block_until_ready([(scalar.raw_frame,prior.streams,prior.publics) for scalar,prior in zip(scalar_results,original_contexts,strict=True)])
        # Release boundary: drops JAX's tracing/compilation caches and their CPU executables (B2 run, scalar step);
        # the executor and every operand stay alive, and no compared value below is recomputed from released code.
        jax.clear_caches();gc.collect()
        scalar_consume=jax.jit(lambda source,stream,public:accounting.consume_frame_device(
            source.callbacks.execution.ledger,source,stream,public,active=j.ones(1,bool),
            tables=self.runtime['execution_compiled'].device,adapter_tables=self.runtime['public'].device,
            catalog=self.runtime['catalog'],leftovers=self.runtime['leftovers_context'].data,
            leftovers_no_output=self.runtime['no_output_compiled'].device,
            hypothetical_hp=profiles.Context(source.weather_profile,self.runtime['speed_profile'].device)))
        for row,scalar in enumerate(scalar_results):
            for owner in (0,1):
                source=scalar.raw_frame
                prior=original_contexts[row]
                _,consumed=jax.block_until_ready(scalar_consume(source,prior.streams[owner],prior.publics[owner]))
                original_words=np.asarray(consumed.projection.frames.words)[:,0][np.asarray(consumed.projection.frames.valid)[:,0]]
                words,valid=batched_frames[owner]
                batched_words=words[:,row][valid[:,row]]
                np.testing.assert_array_equal(batched_words,original_words)

    def test_batched_original_kernel_full_public29_equals_scalar_and_preserves_unknown_cell__c_public29_append(self):
        """Part of the original batched-kernel test: each owner's B2 public29 append equals the scalar step's append."""
        original_contexts,contexts,routes,result,scalar_results=self._batched_and_scalar()
        for row,scalar in enumerate(scalar_results):
            for owner in (0,1):
                expected=observation.append_device(scalar.encoded[owner],scalar.public[owner],self.adapter,observer_sides=j.array([owner],j.int32))
                for name in ('numeric_features','categorical_ids','token_type_ids','attention_mask','legal_action_mask'):
                    np.testing.assert_array_equal(getattr(result.appended[owner],name)[row:row+1],getattr(expected,name),err_msg=name)

    def test_batched_original_kernel_full_public29_equals_scalar_and_preserves_unknown_cell__d_public_grid_chunks(self):
        """Part of the original batched-kernel test: public grid chunks keep every cell and the refused cell as UNKNOWN."""
        # This fixture's switched branch is refused by the actual pipeline;
        # it remains an executed UNKNOWN, never dropped or called an invalid route.
        cells=(GridCell(self.roots[0].root.address,0,0,0,0),GridCell(self.roots[1].root.address,1,1,1,0),
            GridCell(self.roots[0].root.address,0,0,4,0))
        declared=GridBatch(self.roots,(self.chance,self.chance),cells)
        executor=batch._executor(self.roots[0].prepared,self.adapter)
        chunks=list(batch.iter_execute(declared,self.adapter,max_rows=2))
        self.assertEqual(tuple(cell for chunk in chunks for cell in chunk.cells),cells)
        self.assertEqual([chunk.admitted.tolist() for chunk in chunks],[[True,True],[False]])
        self.assertEqual(chunks[0].model_indices,(0,1));self.assertEqual(chunks[0].inputs['numeric_features'].shape,(2,1,29,132))
        self.assertIsNone(chunks[1].inputs)
        self.assertEqual(chunks[1].refusals,(('actual-hypothetical-kernel-FULL-or-public29-refused',),))
        self.assertEqual((chunks[0].device_rows,chunks[0].active_rows,chunks[0].padding),(2,2,0))
        self.assertEqual((chunks[1].device_rows,chunks[1].active_rows,chunks[1].padding),(2,1,1))
        self.assertEqual(chunks[1].diagnostics['planned_transport'][0]['grid_ordinal'],2)
        self.assertEqual(chunks[1].diagnostics['planned_transport'][0]['stream'],3)
        # The actual refused cell still executes. Its denominator remains and
        # it never enters a model. A separate one-cell chunk tests frozen padding.
        mixed=GridBatch(self.roots,(self.chance,self.chance),(cells[0],cells[2]))
        chunk=next(batch.iter_execute(mixed,self.adapter,max_rows=2))
        self.assertEqual(chunk.admitted.tolist(),[True,False]);self.assertEqual(chunk.model_indices,(0,))
        self.assertEqual((chunk.device_rows,chunk.active_rows,chunk.padding),(2,2,0))
        self.assertEqual(chunk.inputs['history_mask'].shape,(1,1))
        padded=next(batch.iter_execute(GridBatch(self.roots,(self.chance,self.chance),(cells[0],)),self.adapter,max_rows=2))
        self.assertEqual(padded.admitted.tolist(),[True]);self.assertEqual(padded.model_indices,(0,))
        self.assertEqual((padded.device_rows,padded.active_rows,padded.padding),(2,1,1))
        self.assertEqual(padded.diagnostics['padding'][0]['stream'],2)
        with patch.object(executor,'run',lambda *a:None):
            with self.assertRaisesRegex(ValueError,'original fixed'):next(batch.iter_execute(declared,self.adapter,max_rows=2))

    def _mixed_chance_grid(self):
        # Shared construction for the five parts below (each runs in its own process; each compiles at most two
        # engine-step programs: one per distinct (rows, chance tree structure) pair it executes).
        from gpu_engine import v5_depth1_provider as provider
        historical=self.chance
        current=historical._replace(effect=j.zeros((1,2,len(transition.EFFECT_BOUNDS)),j.int32),shed_skin=j.zeros((1,2),j.int32),
            random_power=j.zeros((1,2),j.int32),residual_ties=j.zeros((1,transition.RESIDUAL_TIES_COLUMNS),j.int32))
        for name in transition.ChanceInputs._fields[:6]:self.assertIs(getattr(current,name),getattr(historical,name))
        cells=(GridCell(self.roots[0].root.address,0,0,0,0),GridCell(self.roots[1].root.address,1,1,1,0))
        refusal='^'+provider.MIXED_CHANCE_PRESENCE+': effect,shed_skin,random_power,residual_ties$'
        return provider,historical,current,cells,refusal

    def test_mixed_historical_and_current_chance_worlds_refuse_at_grid__a_refusals_both_orders(self):
        """Production finding B: one historical and one explicit current block, identical required fields.

        The declared grid contract is one optional-stream presence per grid; the refusal is named, raised at
        construction, and identical for one-row and two-row chunks and for the scalar component. No world's absent
        stream is filled from the other world's draws.
        """
        provider,historical,current,cells,refusal=self._mixed_chance_grid()
        for pair in ((historical,current),(current,historical)):
            label='historical-first' if pair[0] is historical else 'current-first'
            with self.subTest(order=label):
                with self.assertRaisesRegex(ValueError,refusal):GridBatch(self.roots,pair,cells)
                for max_rows in (1,2):
                    # Frozen-field drift after construction is revalidated before any chunk is planned or executed.
                    declared=GridBatch(self.roots,(historical,historical),cells)
                    object.__setattr__(declared,'chance_inputs',pair)
                    with self.subTest(max_rows=max_rows),self.assertRaisesRegex(ValueError,refusal):
                        next(batch.iter_execute(declared,self.adapter,max_rows=max_rows))
                declared=GridBatch(self.roots,(historical,historical),cells)
                object.__setattr__(declared,'chance_inputs',pair)
                with self.assertRaisesRegex(ValueError,refusal):next(provider._scalar_execute(declared,self.adapter))

    def test_mixed_historical_and_current_chance_worlds_refuse_at_grid__b_negative_control_historical_first(self):
        """Part of the original mixed-chance grid test: the negative control for the historical-first order."""
        provider,historical,current,cells,refusal=self._mixed_chance_grid()
        pair=(historical,current)
        with self.subTest(order='historical-first'):
            # Negative control: with the grid refusal removed, the defect is chunk-dependent. A two-row chunk throws
            # at stacking, outside the executor's refusal handling; one-row chunks stack and execute.
            with patch.object(provider,'check_grid_chance_presence',lambda chances:None):
                mixed=GridBatch(self.roots,pair,cells)
                with self.assertRaisesRegex(ValueError,'same original row tree structure required'):
                    list(batch.iter_execute(mixed,self.adapter,max_rows=2))
                single=list(batch.iter_execute(mixed,self.adapter,max_rows=1))
                self.assertEqual(tuple(cell for chunk in single for cell in chunk.cells),cells)

    def test_mixed_historical_and_current_chance_worlds_refuse_at_grid__c_negative_control_current_first(self):
        """Part of the original mixed-chance grid test: the negative control for the current-first order."""
        provider,historical,current,cells,refusal=self._mixed_chance_grid()
        pair=(current,historical)
        with self.subTest(order='current-first'):
            # Negative control: with the grid refusal removed, the defect is chunk-dependent. A two-row chunk throws
            # at stacking, outside the executor's refusal handling; one-row chunks stack and execute.
            with patch.object(provider,'check_grid_chance_presence',lambda chances:None):
                mixed=GridBatch(self.roots,pair,cells)
                with self.assertRaisesRegex(ValueError,'same original row tree structure required'):
                    list(batch.iter_execute(mixed,self.adapter,max_rows=2))
                single=list(batch.iter_execute(mixed,self.adapter,max_rows=1))
                self.assertEqual(tuple(cell for chunk in single for cell in chunk.cells),cells)

    def test_mixed_historical_and_current_chance_worlds_refuse_at_grid__d_homogeneous_historical(self):
        """Part of the original mixed-chance grid test: homogeneous historical, one-row chunks equal one two-row chunk."""
        provider,historical,current,cells,refusal=self._mixed_chance_grid()
        block=historical
        # Homogeneous grids remain admitted, and one-row chunks (individual execution) equal one two-row chunk.
        with self.subTest(homogeneous='historical'):
            declared=GridBatch(self.roots,(block,block),cells)
            single=list(batch.iter_execute(declared,self.adapter,max_rows=1))
            double=list(batch.iter_execute(declared,self.adapter,max_rows=2))
            self.assertEqual([len(x.cells) for x in single],[1,1]);self.assertEqual([len(x.cells) for x in double],[2])
            self.assertEqual([bool(x.admitted[0]) for x in single],double[0].admitted.tolist())
            self.assertEqual(tuple(x.refusals[0] for x in single),double[0].refusals)
            for index,chunk in enumerate(single):
                if chunk.model_indices:
                    row=double[0].model_indices.index(index)
                    for name in ('numeric_features','categorical_ids','token_type_ids','attention_mask','history_mask'):
                        np.testing.assert_array_equal(chunk.inputs[name][0],double[0].inputs[name][row],err_msg=name)
        self.assertEqual([bool(x) for x in next(batch.iter_execute(GridBatch(self.roots,(historical,historical),cells),
            self.adapter,max_rows=2)).admitted],[True,True])

    def test_mixed_historical_and_current_chance_worlds_refuse_at_grid__e_homogeneous_current(self):
        """Part of the original mixed-chance grid test: homogeneous current, one-row chunks equal one two-row chunk."""
        provider,historical,current,cells,refusal=self._mixed_chance_grid()
        block=current
        # Homogeneous grids remain admitted, and one-row chunks (individual execution) equal one two-row chunk.
        with self.subTest(homogeneous='current'):
            declared=GridBatch(self.roots,(block,block),cells)
            single=list(batch.iter_execute(declared,self.adapter,max_rows=1))
            double=list(batch.iter_execute(declared,self.adapter,max_rows=2))
            self.assertEqual([len(x.cells) for x in single],[1,1]);self.assertEqual([len(x.cells) for x in double],[2])
            self.assertEqual([bool(x.admitted[0]) for x in single],double[0].admitted.tolist())
            self.assertEqual(tuple(x.refusals[0] for x in single),double[0].refusals)
            for index,chunk in enumerate(single):
                if chunk.model_indices:
                    row=double[0].model_indices.index(index)
                    for name in ('numeric_features','categorical_ids','token_type_ids','attention_mask','history_mask'):
                        np.testing.assert_array_equal(chunk.inputs[name][0],double[0].inputs[name][row],err_msg=name)
