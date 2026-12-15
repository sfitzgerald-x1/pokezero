"""Consistency of tests/nightly_coverage.json, the nightly coverage jobs' module manifest."""
import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "tests" / "nightly_coverage.json"
WORKFLOWS = ROOT / ".github" / "workflows"
# Modules whose names other nightly jobs discover by pattern (GPU component tiers and DepthN light).
DISCOVERED = re.compile(r"^test_(?:gpu_engine|depthn_)")


def manifest():
    return json.loads(MANIFEST.read_text())


def listed(data):
    return [m for shard in data["plain_shards"] for m in shard] + list(data["native"])


class NightlyCoverageManifestTests(unittest.TestCase):
    def test_schema_and_nonempty_shards(self):
        data = manifest()
        self.assertEqual(data["schema"], "nightly-coverage.v1")
        self.assertTrue(data["plain_shards"])
        self.assertTrue(all(data["plain_shards"]))
        self.assertTrue(data["native"])

    def test_every_module_exists_once(self):
        names = listed(manifest())
        self.assertEqual(sorted(set(names)), sorted(names), "a module is listed twice")
        missing = [m for m in names if not (ROOT / "tests" / f"{m}.py").is_file()]
        self.assertEqual(missing, [])

    def test_no_module_is_selected_by_another_job(self):
        names = set(listed(manifest()))
        self.assertEqual(sorted(m for m in names if DISCOVERED.match(m)), [])
        for workflow in sorted(WORKFLOWS.glob("*.yml")):
            text = workflow.read_text()
            named = set(re.findall(r"\btests\.(test_\w+)", text))
            named |= {m for m in re.findall(r"(?<![\w./])(test_\w+)", text) if (ROOT / "tests" / f"{m}.py").is_file()}
            self.assertEqual(sorted(names & named), [], f"{workflow.name} already selects these modules")

    def test_workflow_matrix_matches_the_shard_count(self):
        text = (WORKFLOWS / "ci-nightly.yml").read_text()
        block = re.search(r"\n  coverage:\n(.*?)\n  \S", text, re.S)
        self.assertIsNotNone(block, "ci-nightly.yml has no coverage job")
        shards = re.search(r"shard: \[([0-9, ]+)\]", block.group(1))
        count = len(manifest()["plain_shards"])
        self.assertEqual([int(s) for s in shards.group(1).split(",")], list(range(count)))


if __name__ == "__main__":
    unittest.main()
