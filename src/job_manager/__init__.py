"""A small in-cluster job manager.

It keeps a declared number of pods of one Job template alive until the run's
own completion marker appears on a shared volume, resubmitting after eviction,
deadline or node loss with bounded attempts and backoff. It holds a leader
Lease, enforces hard resource caps before every create, and touches only Jobs
it created under its own fixed pool of names. See ``manager`` for the loop and
``spec`` for the run-spec and template checks.
"""
