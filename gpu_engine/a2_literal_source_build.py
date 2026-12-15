"""Build a run's literal witness belief source in its OWN process and write it to a file with its sha256.

usage: python -m gpu_engine.a2_literal_source_build ROOT NODE OUT_FILE SCENARIO.json [SCENARIO.json ...]

The gate process then isolates from empty registries and reads the source back (--literal-source-file, sha-checked),
so its readers are built before anything fills a process-wide cache. Prints {"path", "sha256", "scenarios"}.
"""
import hashlib
import json
from pathlib import Path
import pickle
import sys


def main():
    root, node, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    paths = [Path(p) for p in sys.argv[4:]]
    from . import effect_probe as EP
    from .observation_parity_gate import witness_catalog_source
    scenarios = [EP.load_scenario(p) for p in paths]
    showdown = EP.Showdown(node, root)
    try:
        source = witness_catalog_source(scenarios, showdown, root)
    finally:
        close = getattr(showdown, 'close', None)
        if close:
            close()
    blob = pickle.dumps(source, protocol=pickle.HIGHEST_PROTOCOL)
    out.write_bytes(blob)
    print(json.dumps(dict(path=str(out), sha256=hashlib.sha256(blob).hexdigest(), bytes=len(blob),
                          scenarios=[p.stem for p in paths])))


if __name__ == '__main__':
    main()
