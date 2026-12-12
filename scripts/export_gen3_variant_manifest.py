#!/usr/bin/env python3
"""Export the source-bound variant order consumed by the offline Node compiler."""
import argparse
import json
from pathlib import Path

from pokezero.generator_weights import source_manifest
from pokezero.randbat import DEFAULT_GEN3_RULES, GEN3_RULES, load_gen3_randbat_source_cached


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rules", choices=GEN3_RULES, default=DEFAULT_GEN3_RULES,
                        help="generator rules version of the port (default: the pinned generator)")
    args = parser.parse_args()
    source = load_gen3_randbat_source_cached(args.root, rules=args.rules)
    args.output.write_text(json.dumps(source_manifest(source), ensure_ascii=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
