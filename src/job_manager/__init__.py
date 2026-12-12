"""A small in-cluster job manager.

It keeps a declared run's pods alive as one Indexed Job per generation until
the run finishes, starting the next generation after a deadline and deleting
finished Jobs. Its durable state is one document in its own Lease, written by
compare-and-swap; it touches only Jobs under its own fixed pool of names, and
enforces hard resource caps before every create. ``manager`` holds the loop,
``state`` the state document, ``files`` the state directory, ``spec`` the
run-spec and Job checks, and ``cli`` the command line.
"""
