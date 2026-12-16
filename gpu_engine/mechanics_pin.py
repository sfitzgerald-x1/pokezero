"""Pinned simulator revision for the GPU engine's Gen 3 mechanics and callbacks.

This revision is the Showdown commit the engine's mechanics, transitions, and
callback source hashes are implemented and proven against. It is distinct from
``pokezero.live_protocol_actor.CHAMPION_SHOWDOWN_REVISION`` (and
``ActorContract.champion().showdown_revision``), which pins the April-trained
champion actor contract and its belief set source.

Dependency-free (stdlib only) so light consumers and set-source tooling can
import ``ENGINE_MECHANICS_REVISION`` without loading JAX or PyTorch.
"""

ENGINE_MECHANICS_REVISION: str = '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7'
