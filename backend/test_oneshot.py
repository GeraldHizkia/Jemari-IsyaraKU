"""Unit & API integration tests for One-Shot Custom Vocabulary Studio."""

import os
import sys
import tempfile
import unittest
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi import HTTPException
from oneshot import OneShotCustomStore, sanitize_profile_id
import app as fastapi_app


def make_synthetic_gesture(frames=24, freq=1.0, phase=0.0, two_hands=True):
    """Membuat trajektori tangan 126D terstruktur dan realistis untuk pengujian."""
    seq = np.zeros((frames, 126), dtype=np.float32)
    t = np.linspace(0.0, 1.0, frames)
    for i, ti in enumerate(t):
        for lm in range(1, 21):
            base = 63 + lm * 3
            seq[i, base] = 0.25 * np.sin(2.0 * np.pi * freq * ti + phase + lm * 0.08)
            seq[i, base + 1] = -0.35 * np.cos(1.5 * np.pi * freq * ti + lm * 0.04)
            seq[i, base + 2] = 0.05 * lm / 20.0
            if two_hands:
                lbase = lm * 3
                seq[i, lbase] = -0.22 * np.cos(2.0 * np.pi * freq * ti + phase + lm * 0.06)
                seq[i, lbase + 1] = -0.30 * np.sin(1.5 * np.pi * freq * ti + lm * 0.05)
                seq[i, lbase + 2] = 0.04 * lm / 20.0
    return seq


class TestOneShotEngine(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.store = OneShotCustomStore(data_dir=self.tmp_dir.name)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_sanitize_profile_id_rejects_traversal(self):
        self.assertEqual(sanitize_profile_id(None), "bawaan")
        self.assertEqual(sanitize_profile_id("diana_01"), "diana_01")
        with self.assertRaises(ValueError):
            sanitize_profile_id("../etc")
        with self.assertRaises(ValueError):
            sanitize_profile_id("profil dengan spasi")

    def test_train_trim_and_speed_invariant_dtw_match(self):
        core = make_synthetic_gesture(frames=26, freq=1.0, phase=0.2, two_hands=True)
        padded = np.vstack([np.zeros((6, 126)), core, np.zeros((6, 126))])

        res = self.store.train_one_shot(
            profile_id="tester",
            label="Puskesmas",
            category="Layanan Kesehatan",
            handedness="two_hands",
            raw_sequence=padded.tolist(),
            trim_start=0.1,
            trim_end=0.9,
            augment_count=20,
        )
        self.assertEqual(res["sign"]["label"], "Puskesmas")
        self.assertEqual(res["sign"]["augmented_samples"], 20)
        self.assertGreaterEqual(res["sign"]["active_frames"], 20)

        faster = make_synthetic_gesture(frames=18, freq=1.02, phase=0.25, two_hands=True)
        faster += np.random.default_rng(7).normal(0, 0.015, size=faster.shape)
        match_ok = self.store.match_sequence("tester", faster.tolist())
        self.assertTrue(match_ok["matched"])
        self.assertEqual(match_ok["label"], "Puskesmas")
        self.assertGreaterEqual(match_ok["confidence"], 0.78)

        unrelated = make_synthetic_gesture(frames=22, freq=2.7, phase=2.4, two_hands=True)
        match_bad = self.store.match_sequence("tester", unrelated.tolist())
        self.assertLess(match_bad["confidence"], match_ok["confidence"] - 0.2)

    def test_one_hand_handedness_tolerance(self):
        one_hand_seq = make_synthetic_gesture(frames=20, freq=1.1, phase=0.4, two_hands=False)
        self.store.train_one_shot(
            profile_id="solo",
            label="Kopi",
            category="Minuman",
            handedness="one_hand",
            raw_sequence=one_hand_seq.tolist(),
        )
        mirrored = np.zeros_like(one_hand_seq)
        mirrored[:, :63] = one_hand_seq[:, 63:]
        res = self.store.match_sequence("solo", mirrored.tolist())
        self.assertTrue(res["matched"])
        self.assertEqual(res["label"], "Kopi")

    def test_profile_isolation_and_delete(self):
        seq = make_synthetic_gesture(frames=20)
        trained = self.store.train_one_shot("profil_a", "Dialek A", "Dialek", "two_hands", seq.tolist())
        self.assertEqual(len(self.store.list_signs("profil_a")), 1)
        self.assertEqual(len(self.store.list_signs("profil_b")), 0)

        match_b = self.store.match_sequence("profil_b", seq.tolist())
        self.assertFalse(match_b["matched"])

        sign_id = trained["sign"]["id"]
        self.assertTrue(self.store.delete_sign("profil_a", sign_id))
        self.assertEqual(len(self.store.list_signs("profil_a")), 0)

    def test_community_contribution_requires_consent(self):
        seq = make_synthetic_gesture(frames=20)
        with self.assertRaises(ValueError):
            self.store.save_community_contribution("profil_a", "Sapa", "Sosial", "two_hands", seq.tolist(), consent=False)

        saved = self.store.save_community_contribution("profil_a", "Sapa", "Sosial", "two_hands", seq.tolist(), consent=True)
        self.assertTrue(saved["contribution_id"].startswith("contrib_"))
        self.assertEqual(saved["total_contributions"], 1)


class TestFastAPIRoutes(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.orig_store = fastapi_app.oneshot_store
        fastapi_app.oneshot_store = OneShotCustomStore(data_dir=self.tmp_dir.name)

    def tearDown(self):
        fastapi_app.oneshot_store = self.orig_store
        self.tmp_dir.cleanup()

    def test_end_to_end_api_routes(self):
        health = fastapi_app.health_check()
        self.assertEqual(health["status"], "online")
        self.assertTrue(health["oneshot_ready"])

        prof = fastapi_app.create_profile(
            fastapi_app.ProfileCreatePayload(profile_id="klinik_01", display_name="Klinik Pagi")
        )
        self.assertEqual(prof["profile"]["profile_id"], "klinik_01")

        seq = make_synthetic_gesture(frames=22, freq=1.0, phase=0.1, two_hands=True).tolist()
        train_resp = fastapi_app.train_custom_sign(
            fastapi_app.CustomTrainPayload(
                profile_id="klinik_01",
                label="Resep Obat",
                category="Medis",
                handedness="two_hands",
                sequence=seq,
                trim_start=0.0,
                trim_end=1.0,
                augment_count=16,
            )
        )
        sign_id = train_resp["sign"]["id"]
        self.assertEqual(train_resp["sign"]["label"], "Resep Obat")

        verify_resp = fastapi_app.verify_custom_sign(
            fastapi_app.CustomVerifyPayload(
                profile_id="klinik_01", sign_id=sign_id, verified_count=2
            )
        )
        self.assertEqual(verify_resp["verified_count"], 2)

        pred_resp = fastapi_app.predict_word_sequence(
            fastapi_app.SequencePayload(sequence=seq, top_k=3, profile_id="klinik_01")
        )
        self.assertEqual(pred_resp["label"], "Resep Obat")
        self.assertEqual(pred_resp["source"], "custom")

        global_resp = fastapi_app.predict_word_sequence(
            fastapi_app.SequencePayload(sequence=seq, top_k=3)
        )
        self.assertEqual(global_resp["source"], "wl-bisindo")

        with self.assertRaises(HTTPException):
            fastapi_app.contribute_custom_dataset(
                fastapi_app.CommunityContributePayload(
                    profile_id="klinik_01",
                    label="Resep Obat",
                    category="Medis",
                    handedness="two_hands",
                    sequence=seq,
                    consent=False,
                )
            )

        contrib_resp = fastapi_app.contribute_custom_dataset(
            fastapi_app.CommunityContributePayload(
                profile_id="klinik_01",
                label="Resep Obat",
                category="Medis",
                handedness="two_hands",
                sequence=seq,
                consent=True,
            )
        )
        self.assertEqual(contrib_resp["total_contributions"], 1)
        self.assertEqual(fastapi_app.contributions_count()["total_contributions"], 1)

        del_resp = fastapi_app.delete_custom_sign(sign_id=sign_id, profile_id="klinik_01")
        self.assertTrue(del_resp["deleted"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
