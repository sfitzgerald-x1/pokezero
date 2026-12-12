# Offline target compilation

`gpu_engine.offline_target` is a version-gated adapter for compiling one GPU
executable using a CPU-only JAX backend. It is not a complete search-server cache
producer: discovering all programs and preparing helper programs in the
ordinary persistent cache remain separate responsibilities.

## Capture and produce

1. In a short allocation of the intended target, call `capture(private_dir)`.
   It captures the topology without compiling. Release the allocation at once.
2. Before importing or initializing JAX in the producer, set `JAX_PLATFORMS=cpu`,
   `CUDA_VISIBLE_DEVICES=''` and `NVIDIA_VISIBLE_DEVICES=void`. The producer must
   have no mapped NVIDIA device files. An already-initialized non-CPU backend,
   or a CPU-first configuration that also permits CUDA, is rejected.
3. With the same validated runtime and GPU compiler plugin installed, call
   `load(private_dir)`, then `compile(target, function, args, output_dir,
   source=exact_revision, program=identity)`.

`function` is a plain callable with static choices already closed over. `args`
is a positional array pytree; lowering uses shape, dtype and weak typing only.
Include every static choice and constant/model identity in `program`. Never
reuse an identity across different functions or constants. Source provenance is
a caller contract, not something this adapter independently proves.

The manifest binds source, program, input signature, compiler configuration,
target checksum and runtime, including compiler plugin versions. Producers
acquire an exclusive nonblocking per-identity file lock and recheck completed
artifacts under it. A competitor is refused rather than duplicating the compile.
The shared filesystem must honor file locks. Completed bytes are checksummed
and individually published atomically. A process interruption before final
manifest publication causes rebuilding on retry. Power-loss durability of the
whole directory tree is not claimed.

## Target identity

The runtime serializes the attached GPU topology with the entries of two
protocol-buffer map fields in a varying order, even between two calls in one
process, so raw bytes cannot identify a target. `target_identity(binary)` sorts
exactly those map entries by key and hashes the result. Every other field, and
the order of every non-map field, is kept: device model, architecture, compute
capability, limits and any other recorded property. Any retained difference
changes the identity, and the reader refuses. Malformed or foreign topologies
are refused. `capture()` records both the raw checksum (file integrity) and the
identity; artifacts and the reader compare identities. The map-field paths
are specific to the pinned runtime; upgrading the runtime requires
re-establishing them.

## Qualify and consume

Use `read_executable(output_dir, expected_identity=expected, device=device,
qualification_only=True)` in a **bounded qualification job**, with the warm-only
guard installed. `expected` must come from a trusted deployment contract or
approved build record, not blindly from the manifest being checked. The reader
checks identity, key, completion state, runtime, actual attached target and the
exact executable bytes **before unpickling**. It deserializes those verified
bytes without reopening the artifact path.

Identity matching is exact. Every identity field, including the input signature
and compiler configuration, must have its expected structure and JSON type, with
no extra or missing fields. The recorded and expected identities are compared as
canonical JSON bytes, so values that merely compare equal in Python, such as
`true` and `1`, do not match. Manifests are parsed as strict JSON: duplicate
fields and non-finite numbers are rejected.

Every refusal, including unsupported runtimes, device-policy failures, malformed
or missing target and executable files, empty executable payloads and native
load failures, raises `OfflineTargetError` with a stable `code` (see `ERROR_CODES`). Each
public entry point has one validation phase: errors raised while serialising,
parsing or validating identities, manifests and executable envelopes (including
oversized integers and deep nesting) become one refusal. That translation never
wraps lowering, backend compilation, loading or execution, and passes policy
refusals through unchanged. A failure to enumerate device files
is treated as a refusal, never as evidence that no GPU is present. No refusal
falls back to compilation.

Count actual compiler calls and cache requests and hits, and compare every output bitwise with an
ordinary target-compiled reference. No successful offline compile alone proves
numerical equivalence. Qualification permission does not promote the artifact:
the producer always publishes `compiled_unqualified`.

Serving calls omit `qualification_only`; the default rejects producer output.
Only a separate trusted qualification publisher, after the required execution
gates, may promote the manifest to `qualified`. That publisher and whole-server
admission are outside this adapter. Do not bypass these checks using the raw
AOT reader or treat the qualification flag as evidence of qualification.

Target descriptions and executables are private, trusted deployment inputs;
keep them outside the repository. Deserialization can execute code. Checksums
and identity matching detect damage or accidental substitution, not a malicious
writer who can replace the trusted deployment contract too.

The JAX adapter is explicitly pinned because its topology and compiler APIs are
experimental. Runtime upgrades require CPU-only compilation, zero-miss target
load and bitwise reference qualification again. No compiler flags are relaxed
to force compilation to succeed. Ordinary persistent-cache priming is not
claimed; the adapter's serialized artifact and resume path are separate.
