# Offline target compilation

`gpu_engine.offline_target` is a small, version-gated adapter for compiling a
single-device GPU executable using a CPU-only JAX backend. It is not a complete
search-server cache producer: discovering every program and populating helper
programs in the ordinary persistent cache are separate responsibilities.

1. In a short allocation of the intended target, call `capture(private_dir)`.
   It captures the attached topology without compiling a program. Release that
   allocation immediately.
2. In a CPU-only process with the same validated runtime and its GPU compiler
   plugin installed, set `JAX_PLATFORMS=cpu` and hide GPU devices. Call
   `load(private_dir)`, then `compile(target, function, args, output_dir,
   source=exact_revision, program=identity)`.
3. Qualify the resulting executable on the target in a separate bounded job.
   Load it with `depthn_aot._read` and the real device. Refuse backend compilation,
   count actual compilation-cache misses, and compare outputs bitwise against
   an ordinary target-compiled reference. A successful offline compile alone
   does not establish numerical equivalence.

`function` is a plain callable with static choices already closed over. `args`
contains positional array pytrees; only shape, dtype and weak typing are used
for lowering. Include every closed-over choice and constant/model identity in
`program`. Never reuse an identity across different functions or constants.

The output manifest binds the exact source identity, program, input signature,
compiler configuration, target checksum and runtime. Completed executable bytes
are checksummed and written atomically. Repeating the same request reuses a
complete matching artifact; an interrupted or corrupted artifact is rebuilt.
Concurrent writers to the same artifact directory are not supported. The state
is deliberately named `compiled_unqualified`, even after a successful compile.

Both captured target descriptions and executable artifacts are private,
trusted deployment inputs. Keep them outside the repository. Deserialization
can execute code; checksums detect damage, not malicious writers. A manifest
is an identity contract supplied by the caller, not source provenance proof.

The JAX adapter is explicitly version-gated because topology and compiler APIs
are experimental. Any runtime upgrade needs the same CPU-only compilation,
zero-miss target load, and bitwise reference qualification again. No compiler
flags are relaxed to force an offline compile to succeed.
