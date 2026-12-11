# Cache-only search-server admission

`depthn_live_server.py --warm-only` refuses backend compilation rather than
silently compiling when a serving process encounters a cold program.

Use it together with both `--aot-cache` and `--compilation-cache`. Populate those
caches in a separate preparation run using the exact serving source revision,
static options, runtime, device target, and request shapes. Do not relabel an
older source revision's artifacts. Cache directories must be trusted: executable
artifacts and their serialized Python metadata are not safe untrusted inputs.

The flag:

- installs a process-wide compile-refusal adapter before constructor/model work;
- permits persistent-cache deserialization and project AOT loads;
- refuses a missing or unreadable AOT entry before calling its builder;
- exits the whole process with status **78** on a refused compile, including a
  miss in a request-handling thread;
- rejects `--prepare-workers`, whose child processes do not inherit the adapter;
- adds `warm_only: true` to the readiness header only when enabled.

The JAX internal adapter currently validates version `0.12.0` and the expected
compile-entrypoint signature. An unvalidated runtime fails closed with the same
exit status. Supporting a new runtime requires inspecting its actual cold-compile
and cache-load paths and rerunning the process-level cache tests; changing the
version allowlist alone is insufficient.

Fatal diagnostics attempt one non-blocking write of `WARM_ONLY_MISS` to stderr,
then call `os._exit(78)`. The message can be dropped if stderr is full or closed.
There is deliberately no filesystem receipt, logger, thread creation, or cache
cleanup on the fatal path. The launcher must record process exit status, release
its allocation when the process exits, and impose a startup deadline as a
backstop for kernel-level stalls. A readiness flag is not proof of cache coverage:
exercise representative requests and record actual compilation-cache misses.

Without `--warm-only`, existing compilation and cache fallback behavior is
unchanged. This flag does not itself produce caches or establish that compilation
can run without an attached device.
