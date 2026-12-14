"""Invariants for the experiment registry and the commands produced by the planner."""

import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from epidemic_contact.causal import provenance, registry, run_all
from epidemic_contact.causal.spec import CUTOFF_DATES


def plan_for(*argv):
    args = run_all.parse_args(argv)
    plan = run_all.make_plan(args)
    # Work against an empty cache regardless of the developer's output directory.
    with patch.object(Path, "is_file", return_value=False), redirect_stdout(StringIO()):
        steps = run_all.stage_commands(plan, args)
    return plan, steps


class PlanningTests(unittest.TestCase):
    def test_registry_keys_are_unique_and_resolution_has_no_side_effects(self):
        keys = [s.key() for s in registry.ALL]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertFalse(set(keys) & {s.key() for s in registry.DIAG})
        example = registry.resolve(["P1"])[0]
        example.epochs = 1
        self.assertNotEqual(example.epochs, registry.resolve(["P1"])[0].epochs)

    def test_fold_subset_reuses_overlapping_cutoffs(self):
        plan, steps = plan_for("--groups", "P1", "P2", "--folds", "2", "3")
        self.assertEqual(plan.cutoffs, list(CUTOFF_DATES[1:5]))
        self.assertEqual([cmd[0] for cmd in steps], ["snapshot", "tdlg", "baselines"])
        for cmd in steps[:2]:
            self.assertEqual(cmd[cmd.index("--cutoffs") + 1:], plan.cutoffs)
        self.assertEqual(steps[-1][-3:], ["--folds", "2", "3"])

    def test_normalization_and_dimension_reach_the_builder(self):
        plan, steps = plan_for("--groups", "P1", "P7", "NORM", "--folds", "1")
        builds = [cmd for cmd in steps if cmd[0] == "tdlg"]
        self.assertEqual(len(builds), 2)
        modes = {cmd[cmd.index("--normalize") + 1]: int(cmd[cmd.index("--k-max") + 1])
                 for cmd in builds}
        self.assertEqual(modes, {"none": 32, "sym": 16})
        self.assertEqual(len({s["key"] for s in plan.embeddings}), 2)

    def test_invalid_folds_and_repeated_seeds_are_rejected(self):
        for argv in [("--folds", "0"), ("--folds", "6"), ("--seeds", "1", "1")]:
            with self.subTest(argv=argv), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                run_all.parse_args(argv)

    def test_reference_grid_and_overrides(self):
        path = Path(__file__).resolve().parents[1] / "configs/causal/reference.yaml"
        argv = ("--config", str(path))
        args = run_all.parse_args(argv)
        self.assertEqual(args.groups, ["P1"])
        self.assertEqual(args.folds, [1, 2, 3, 4, 5])
        self.assertEqual(args.seeds, [0, 1, 2, 3, 4])
        args = run_all.parse_args([*argv, "--folds", "2", "--groups", "B0", "--seeds", "9"])
        self.assertEqual((args.groups, args.folds, args.seeds), (["B0"], [2], [9]))

    def test_malformed_grids_cannot_silently_run_the_default_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.yaml"
            for content in ("{}", "groups: P1", "groups: [P1]\nfold: [1]",
                            "groups: [P1]\nfolds: [0]", "groups: [P1]\nseeds: [true]"):
                path.write_text(content, encoding="utf-8")
                with self.subTest(content=content), redirect_stderr(StringIO()):
                    with self.assertRaises(SystemExit):
                        run_all.parse_args(["--config", str(path)])

    def test_failed_launch_preserves_the_error_and_prior_manifest(self):
        args = run_all.parse_args(["--groups", "B0", "--seeds", "0"])
        plan = run_all.make_plan(args)
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            with patch.object(provenance, "RUNS_DIR", Path(tmp)):
                with provenance.record_run(plan, [], args):
                    pass
                with self.assertRaisesRegex(RuntimeError, "test failure"):
                    with provenance.record_run(plan, [], args):
                        raise RuntimeError("test failure")
            paths = (Path(tmp) / "causal/manifests").glob("*.json")
            records = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
            self.assertCountEqual([r["status"] for r in records], ["completed", "failed"])
            for record in records:
                self.assertEqual(record["experiment_keys"], ["B0_H7_dmin900"])
                self.assertIn("python", record["versions"])

    def test_small_forced_embedding_cannot_satisfy_p7(self):
        with self.assertRaisesRegex(SystemExit, "at least 32"):
            plan_for("--groups", "P7", "--k-max-force", "--k-max", "16")
