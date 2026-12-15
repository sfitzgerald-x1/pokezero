#!/usr/bin/env python3
"""One explicit champion GPU listener for one fixed rung or constructor table."""
import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import subprocess


def read_bound(path,digest):
    raw=Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=digest:raise ValueError('original bound startup input differs')
    return json.loads(raw)


def build(args):
    from gpu_engine.mechanics_guard import compile_admitted_tables, refuse_regression_fixture_world
    refuse_regression_fixture_world(args, context='phase_d_ladder_server.build')
    from gpu_engine.phase_d_protocol_constructor import load_inputs
    catalog,bound,metadata,config=load_inputs(args)
    import jax
    jax.config.update('jax_enable_x64',False);jax.config.update('jax_default_matmul_precision','highest')
    if len(jax.devices())!=1 or jax.devices()[0].platform!='gpu':raise ValueError('ONE shared GPU required')
    from pokezero.live_protocol_actor import ActorContract
    from gpu_engine.phase_d_ladder_search import Search
    contract=ActorContract.for_set_source(getattr(args,'set_source',None),getattr(args,'mechanics_revision',None))
    from gpu_engine.private_self_moves import refuse_search_serving   # V2 self_moves: fail closed until the search threading lands
    refuse_search_serving(catalog=catalog,context='phase_d ladder server')
    engine_tables,observation_tables=compile_admitted_tables(metadata,catalog,
        declared=contract.mechanics_revision,context='phase_d_ladder_server.build')
    return Search(args.archive,expected_archive_sha256=args.expected_archive_sha256,catalog=catalog,source=bound,metadata=metadata,
        engine_tables=engine_tables,observation_tables=observation_tables,
        rung=args.rung,owning_config=config,seed=args.seed,chance_cap=args.branch_cap,lanes=args.lanes,
        compute_dtype=args.compute_dtype,saved_root_admission=args.saved_root_admission,
        rollout_max_requests=args.rollout_max_requests,constructor_worlds=args.constructor_worlds,
        contract=contract)


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('showdown-root','node-binary','metadata','expected-metadata-sha256','vocabulary','expected-vocabulary-sha256','archive','expected-archive-sha256'):
        p.add_argument('--'+name,required=True)
    p.add_argument('--rung',choices=('R1','R3','R4','R7','R5'),required=True)
    p.add_argument('--host',default='127.0.0.1');p.add_argument('--port',type=int,required=True)
    p.add_argument('--seed',type=int,default=20261103);p.add_argument('--branch-cap',type=int,default=262144)
    p.add_argument('--lanes',type=int,default=4096);p.add_argument('--compute-dtype',choices=('float32','bfloat16'),default='bfloat16')
    p.add_argument('--saved-root-admission',action='store_true');p.add_argument('--constructor-worlds',type=int,choices=(16,32))
    p.add_argument('--rollout-max-requests',type=int,default=1024)
    p.add_argument('--batch-requests',type=int,default=32);p.add_argument('--batch-wait-seconds',type=float,default=.005)
    return p


if __name__=='__main__':
    args=parser().parse_args()
    from pokezero.phase_d_ladder_transport import Server
    asyncio.run(Server(build(args),max_requests=args.batch_requests,batch_wait_seconds=args.batch_wait_seconds).serve(args.host,args.port))
