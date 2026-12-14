"""Scientific invariants that can be checked with small synthetic arrays on CPU."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from epidemic_contact.causal.align import align_to_reference
from epidemic_contact.causal.protocol import to_ts
from epidemic_contact.causal.snapshot import FEATURE_NAMES_11, build_snapshot, labels_at


class ProtocolTests(unittest.TestCase):
    def test_contact_and_diagnosis_boundaries(self):
        day = 86400
        cutoff = to_ts("2020-05-04")
        start = cutoff - 15 * day
        contacts = pd.DataFrame({
            "src_device_id": ["known"] * 6,
            "dst_device_id": ["early", "on_cutoff", "end", "late", "short", "future"],
            "o_s": [start - 1, start, cutoff - 2, cutoff - 1, cutoff - 1, cutoff],
            "contact_duration_sec": [900, 900, 1200, 900, 899, 900],
        })
        diagnoses = {
            "known": start + 1,
            "on_cutoff": cutoff,
            "end": cutoff + 7 * day,
            "late": cutoff + 7 * day + 1,
        }
        snap = build_snapshot(contacts, cutoff, diagnoses, d_min=900, obs_days=15, bc_samples=0)
        index = {user: i for i, user in enumerate(snap["users"])}
        self.assertEqual(set(index), {"known", "on_cutoff", "end", "late"})
        self.assertFalse(snap["eligible"][index["on_cutoff"]])
        self.assertTrue(snap["eligible"][index["late"]])
        labels = labels_at(snap, horizon_days=7)
        self.assertEqual([u for u, i in index.items() if labels[i]], ["end"])
        # The first contact precedes the source's diagnosis by one second.
        exposure = snap["feats_raw"][:, FEATURE_NAMES_11.index("causal_exposure")]
        self.assertEqual(exposure[index["on_cutoff"]], 0)
        self.assertEqual(exposure[index["end"]], 1)

    def test_alignment_matches_people_across_row_orders(self):
        users = np.arange(24)
        reference = np.random.default_rng(42).normal(size=(len(users), 2))
        source = reference[::-1] @ np.array([[0, -1], [1, 0]])
        aligned, info = align_to_reference(source, users[::-1], reference, users)
        self.assertTrue(info["aligned"])
        np.testing.assert_allclose(aligned, reference[::-1], atol=1e-6)

    def test_alignment_skips_insufficient_overlap(self):
        users = np.arange(19)
        source = np.eye(19, 2)
        aligned, info = align_to_reference(source, users, -source, users)
        self.assertFalse(info["aligned"])
        np.testing.assert_array_equal(aligned, source)
