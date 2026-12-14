"""Check the first-run commands without the study dataset or a GPU."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from epidemic_contact.causal.results import read_result


class OnboardingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.data = Path(temp.name) / "raw data"
        self.data.mkdir()
        self.output = Path(temp.name) / "results"
        self.env = dict(os.environ, SAMOVAR_DATA_DIR=str(self.data),
                        SAMOVAR_OUTPUT_DIR=str(self.output), SAMOVAR_DATA_VERSION="synthetic-v1",
                        PYTHONUTF8="1")

    def cli(self, script, *args, stdlib=False):
        cmd = [sys.executable]
        if stdlib:
            cmd.append("-S")
        cmd.extend([f"src/causal/{script}.py", *args])
        proc = subprocess.run(cmd, cwd=ROOT, env=self.env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, encoding="utf-8")
        self.assertEqual(proc.returncode, 0, proc.stdout)
        return proc.stdout

    def test_plan_needs_no_dependencies_or_data(self):
        plan = self.cli("run_all", "--groups", "P1", "--plan", stdlib=True)
        self.assertIn("required snapshots: 7  (missing: 7)", plan)
        self.assertIn("dmin900s_obs15d_sig7200s_cut3s_deg500_full", plan)
        self.assertIn("11 specs × 5 folds × 5 seeds = 275", plan)
        self.assertFalse(self.output.exists())

    def test_first_training_example_limits_the_grid(self):
        plan = self.cli("run_all", "--groups", "B0", "G2_H7_dmin900",
                        "--folds", "1", "--seeds", "0", "--plan", stdlib=True)
        self.assertIn("required snapshots: 3", plan)
        self.assertIn("2 specs × 1 fold × 1 seed = 2", plan)
        self.assertIn("TDLG configurations: 0", plan)

    def test_archived_metrics(self):
        path = self.data / "metrics.json"
        original = {"metrics_test": {"n_positifs": 2, "n_positives": 3},
                    "topk_test": [{"n_alertes": 4, "vrais_positifs": 1}]}
        path.write_text(json.dumps(original), encoding="utf-8")
        self.assertEqual(read_result(path), {
            "metrics_test": {"n_positives": 3},
            "topk_test": [{"n_alerts": 4, "true_positives": 1}],
        })
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), original)

    def test_exposure_pipeline(self):
        # The first fold validates on April 27 and tests on May 4.
        contacts = ["o_s,contact_duration_sec,src_device_id,dst_device_id"]
        for date in ("2020-04-19", "2020-04-25", "2020-05-01"):
            for user in ("alice", "bob", "carol"):
                contacts.append(f"{date}T12:00:00Z,1200,known,{user}")
        with ZipFile(self.data / "part-0_contact_h3_10.zip", "w") as archive:
            archive.writestr("contacts.csv", "\n".join(contacts) + "\n")
        with ZipFile(self.data / "covid_infected_date_anonymized_h3_10.zip", "w") as archive:
            archive.writestr("diagnoses.csv", "anonymous_id,date\nknown,2020-04-10\n"
                             "alice,2020-05-04\nbob,2020-05-11\n")

        self.cli("prepare_data")
        self.assertTrue((self.output / "cache/contacts_2020-04-05_2020-06-05.parquet").is_file())
        self.cli("run_all", "--config", "configs/causal/exposure.yaml", "--bc-samples", "0")
        snapshots = self.output / "runs/causal/snapshots/dmin900s_obs15d"
        self.assertEqual(sorted(p.name for p in snapshots.iterdir()), ["T2020-04-27", "T2020-05-04"])
        key = "P2_exposure_H7_dmin900"
        output = self.output / "runs/causal"
        manifest, = (output / "manifests").glob("*.json")
        record = json.loads(manifest.read_text(encoding="utf-8"))
        self.assertEqual(record["status"], "completed")
        self.assertEqual(record["plan"]["folds"], [1])
        self.assertEqual(record["plan"]["exposure_horizons"], [7])
        self.assertEqual(record["options"]["config"], "exposure.yaml")
        self.assertEqual(record["data_version"], "synthetic-v1")
        self.assertNotIn(str(self.data), json.dumps(record))
        path = output / "experiments" / key / "fold1/metrics.json"
        result = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(result["best"]["metrics_val"]["n_positives"], 1)
        # A diagnosis at the cutoff excludes Alice. Bob is positive exactly at T + 7.
        test = result["best"]["metrics_test"]
        self.assertEqual((test["n_eligible"], test["n_positives"]), (2, 1))
        self.assertIn("selected_tau", result["tau_selection"])
        self.assertIn("true_positives", result["best"]["topk_test"][0])
        self.cli("report", "--topk", key)
        summary = read_result(output / "summary.json")
        self.assertEqual(summary["summary"][key]["by_fold"]["1"]["n_positives"], 1)


if __name__ == "__main__":
    unittest.main()
