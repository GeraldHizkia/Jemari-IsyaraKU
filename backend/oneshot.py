"""
Mesin One-Shot Learning Berbasis Vektor Spatio-Temporal & Dynamic Time Warping (DTW)
untuk Studio Kosakata Kustom Jemari IsyaraKu.

Menangani:
1. Validasi & pemotongan segmen koordinat landmark 126D (kiri 63 + kanan 63).
2. Augmentasi sintetis terarah (skala, rotasi 2D, time-warping kecepatan, noise halus).
3. Ekstraksi embedding L2-ternormalisasi & template DTW berbanda Sakoe-Chiba.
4. Isolasi penyimpanan per profil pengguna dengan penulisan atomik.
5. Penyimpanan kontribusi dataset komunitas secara terpisah (tanpa video mentah).
"""

from __future__ import annotations

import json
import math
import os
import re
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

TARGET_SEQ_LEN = 30
FEATURE_DIM = 126
HAND_DIM = 63
PROFILE_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,32}$")
DEFAULT_PROFILE_ID = "bawaan"


def sanitize_profile_id(profile_id: Optional[str]) -> str:
    if not profile_id:
        return DEFAULT_PROFILE_ID
    cleaned = profile_id.strip()
    if not PROFILE_ID_RE.fullmatch(cleaned):
        raise ValueError(
            "ID profil hanya boleh berisi huruf, angka, '-' atau '_' (1-32 karakter)."
        )
    return cleaned


def _atomic_write_json(path: str, payload: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = f"{path}.{uuid.uuid4().hex}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


def validate_sequence(raw_sequence: List[List[float]]) -> np.ndarray:
    if not raw_sequence or len(raw_sequence) < 5:
        raise ValueError("Sekuens gerakan terlalu pendek (minimal 5 frame tangan aktif).")

    arr = np.asarray(raw_sequence, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != FEATURE_DIM:
        raise ValueError(f"Dimensi frame harus (T, {FEATURE_DIM}), diterima {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Sekuens mengandung nilai tidak valid (NaN/Inf).")
    return arr


def trim_and_clean_sequence(
    seq: np.ndarray,
    trim_start: float = 0.0,
    trim_end: float = 1.0,
    handedness: str = "two_hands",
) -> Tuple[np.ndarray, str]:
    """
    Memangkas segmen [trim_start, trim_end], membersihkan frame kosong di tepi,
    dan menormalkan kanal tangan sesuai mode satu/dua tangan.
    """
    n = seq.shape[0]
    s_ratio = max(0.0, min(0.95, float(trim_start)))
    e_ratio = max(s_ratio + 0.05, min(1.0, float(trim_end)))

    i_start = int(math.floor(s_ratio * n))
    i_end = max(i_start + 1, int(math.ceil(e_ratio * n)))
    sliced = seq[i_start:i_end].copy()

    frame_energy = np.linalg.norm(sliced, axis=1)
    active_idx = np.where(frame_energy > 1e-4)[0]
    if len(active_idx) < 5:
        raise ValueError(
            "Terlalu sedikit frame dengan tangan terdeteksi pada segmen yang dipilih (minimal 5 frame)."
        )

    sliced = sliced[active_idx[0] : active_idx[-1] + 1]

    left_energy = float(np.mean(np.linalg.norm(sliced[:, :HAND_DIM], axis=1)))
    right_energy = float(np.mean(np.linalg.norm(sliced[:, HAND_DIM:], axis=1)))
    dominant_hand = "left" if left_energy > right_energy else "right"

    if handedness == "one_hand":
        # Nolkan kanal tangan sekunder agar gerakan isyarat satu tangan konsisten.
        if dominant_hand == "left":
            sliced[:, HAND_DIM:] = 0.0
        else:
            sliced[:, :HAND_DIM] = 0.0

    return sliced, dominant_hand


def resample_sequence(seq: np.ndarray, target_len: int = TARGET_SEQ_LEN) -> np.ndarray:
    t_orig = seq.shape[0]
    if t_orig == target_len:
        return seq.astype(np.float32, copy=True)

    indices = np.linspace(0.0, t_orig - 1.0, num=target_len)
    base_idx = np.arange(t_orig, dtype=np.float32)
    out = np.zeros((target_len, seq.shape[1]), dtype=np.float32)
    for d in range(seq.shape[1]):
        out[:, d] = np.interp(indices, base_idx, seq[:, d])
    return out


def canonical_hand_view(seq: np.ndarray, handedness: str = "two_hands") -> np.ndarray:
    """
    Untuk isyarat satu tangan, tempatkan tangan dominan aktif ke kanal 63D
    supaya tahan terhadap perbedaan tangan kiri/kanan (mirroring webcam).
    Untuk dua tangan, kembalikan sekuens penuh 126D.
    """
    if handedness != "one_hand":
        return seq
    left_e = float(np.mean(np.linalg.norm(seq[:, :HAND_DIM], axis=1)))
    right_e = float(np.mean(np.linalg.norm(seq[:, HAND_DIM:], axis=1)))
    return seq[:, :HAND_DIM].copy() if left_e >= right_e else seq[:, HAND_DIM:].copy()


def _rotate_and_scale_hand_block(
    block: np.ndarray, angle_rad: float, scale: float
) -> np.ndarray:
    if float(np.max(np.abs(block))) < 1e-6:
        return block
    reshaped = block.reshape(block.shape[0], 21, 3).copy()
    cos_a = math.cos(angle_rad)
    sin_a = math.sin(angle_rad)
    x = reshaped[:, :, 0]
    y = reshaped[:, :, 1]
    rx = (x * cos_a - y * sin_a) * scale
    ry = (x * sin_a + y * cos_a) * scale
    rz = reshaped[:, :, 2] * scale
    reshaped[:, :, 0] = rx
    reshaped[:, :, 1] = ry
    reshaped[:, :, 2] = rz
    return reshaped.reshape(block.shape[0], HAND_DIM)


def _time_warp_sequence(seq: np.ndarray, alpha: float) -> np.ndarray:
    t_len = seq.shape[0]
    u = np.linspace(0.0, 1.0, num=t_len)
    warped_idx = (u ** alpha) * (t_len - 1.0)
    base_idx = np.arange(t_len, dtype=np.float32)
    out = np.zeros_like(seq)
    for d in range(seq.shape[1]):
        out[:, d] = np.interp(warped_idx, base_idx, seq[:, d])
    return out


def augment_sequence(
    canonical_seq: np.ndarray,
    num_augments: int = 24,
    seed: int = 42,
) -> List[np.ndarray]:
    """
    Menghasilkan variasi sintetis dari 1 rekaman referensi:
    skala (0.92-1.08), rotasi bidang (-10..+10 deg), time-warp (0.78-1.28), dan noise halus.
    """
    rng = np.random.default_rng(seed)
    base_30 = resample_sequence(canonical_seq, TARGET_SEQ_LEN)
    augmented: List[np.ndarray] = [base_30]

    for _ in range(max(1, num_augments - 1)):
        scale = float(rng.uniform(0.92, 1.08))
        angle = float(rng.uniform(-0.175, 0.175))  # +/- 10 derajat
        alpha = float(rng.uniform(0.78, 1.28))     # variasi tempo gerak
        noise_std = float(rng.uniform(0.005, 0.015))

        warped = _time_warp_sequence(base_30, alpha)
        if warped.shape[1] == FEATURE_DIM:
            left = _rotate_and_scale_hand_block(warped[:, :HAND_DIM], angle, scale)
            right = _rotate_and_scale_hand_block(warped[:, HAND_DIM:], angle, scale)
            combined = np.concatenate([left, right], axis=1)
        else:
            combined = _rotate_and_scale_hand_block(warped, angle, scale)

        active_mask = (np.abs(combined) > 1e-6).astype(np.float32)
        jitter = rng.normal(0.0, noise_std, size=combined.shape).astype(np.float32)
        combined = combined + jitter * active_mask
        augmented.append(combined.astype(np.float32))

    return augmented


def compute_embedding(seq_30: np.ndarray) -> np.ndarray:
    """
    Meringkas sekuens 30xD menjadi vektor embedding L2-ternormalisasi:
    [mean_pose, std_pose, frame_awal, frame_tengah, frame_akhir, mean_vel, std_vel].
    """
    vel = np.diff(seq_30, axis=0, prepend=seq_30[:1])
    mean_pose = np.mean(seq_30, axis=0)
    std_pose = np.std(seq_30, axis=0)
    f_start = seq_30[0]
    f_mid = seq_30[seq_30.shape[0] // 2]
    f_end = seq_30[-1]
    mean_vel = np.mean(vel, axis=0) * 2.0
    std_vel = np.std(vel, axis=0) * 2.0

    vec = np.concatenate(
        [mean_pose, std_pose, f_start, f_mid, f_end, mean_vel, std_vel]
    ).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    if norm < 1e-8:
        return vec
    return vec / norm


def _trajectory_with_velocity(seq_30: np.ndarray) -> np.ndarray:
    vel = np.diff(seq_30, axis=0, prepend=seq_30[:1]) * 1.5
    return np.concatenate([seq_30, vel], axis=1)


def banded_dtw_distance(seq_a: np.ndarray, seq_b: np.ndarray, band: int = 6) -> float:
    """
    Dynamic Time Warping dengan Sakoe-Chiba band pada fitur [posisi, 1.5*kecepatan],
    dinormalisasi per jumlah langkah dan akar dimensi agar skala konsisten 63D vs 126D.
    """
    fa = _trajectory_with_velocity(seq_a)
    fb = _trajectory_with_velocity(seq_b)
    n, m = fa.shape[0], fb.shape[0]
    dim_scale = math.sqrt(seq_a.shape[1] / float(HAND_DIM))

    # Matriks jarak Euclidean per frame: O(n*m*d) kecil karena n=m=30.
    diff = fa[:, None, :] - fb[None, :, :]
    cost = np.linalg.norm(diff, axis=2) / max(1.0, dim_scale)

    inf = 1e9
    dp = np.full((n + 1, m + 1), inf, dtype=np.float32)
    dp[0, 0] = 0.0

    w = max(band, abs(n - m))
    for i in range(1, n + 1):
        j_lo = max(1, i - w)
        j_hi = min(m, i + w)
        for j in range(j_lo, j_hi + 1):
            dp[i, j] = cost[i - 1, j - 1] + min(
                dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1]
            )

    return float(dp[n, m] / float(n + m))


class OneShotCustomStore:
    """
    Manajer pelatihan cepat one-shot dan penyimpanan terisolasi per profil pengguna.
    """

    def __init__(self, data_dir: Optional[str] = None):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.data_dir = data_dir or os.path.join(base_dir, "data")
        self.profiles_dir = os.path.join(self.data_dir, "profiles")
        self.contributions_dir = os.path.join(self.data_dir, "community_contributions")
        os.makedirs(self.profiles_dir, exist_ok=True)
        os.makedirs(self.contributions_dir, exist_ok=True)

    def _profile_path(self, profile_id: str) -> str:
        safe_id = sanitize_profile_id(profile_id)
        return os.path.join(self.profiles_dir, f"{safe_id}.json")

    def _load_profile(self, profile_id: str) -> Dict[str, Any]:
        safe_id = sanitize_profile_id(profile_id)
        path = self._profile_path(safe_id)
        if not os.path.exists(path):
            return {
                "profile_id": safe_id,
                "display_name": "Bawaan" if safe_id == DEFAULT_PROFILE_ID else safe_id,
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "signs": [],
            }
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _save_profile(self, profile_data: Dict[str, Any]) -> None:
        safe_id = sanitize_profile_id(profile_data["profile_id"])
        profile_data["updated_at"] = datetime.now(timezone.utc).isoformat()
        _atomic_write_json(self._profile_path(safe_id), profile_data)

    def list_profiles(self) -> List[Dict[str, Any]]:
        profiles: Dict[str, Dict[str, Any]] = {}
        default_data = self._load_profile(DEFAULT_PROFILE_ID)
        profiles[DEFAULT_PROFILE_ID] = {
            "profile_id": DEFAULT_PROFILE_ID,
            "display_name": default_data.get("display_name", "Bawaan"),
            "signs_count": len(default_data.get("signs", [])),
        }

        if os.path.exists(self.profiles_dir):
            for fname in sorted(os.listdir(self.profiles_dir)):
                if not fname.endswith(".json"):
                    continue
                pid = fname[:-5]
                if not PROFILE_ID_RE.fullmatch(pid):
                    continue
                pdata = self._load_profile(pid)
                profiles[pid] = {
                    "profile_id": pid,
                    "display_name": pdata.get("display_name", pid),
                    "signs_count": len(pdata.get("signs", [])),
                }
        return list(profiles.values())

    def create_or_ensure_profile(
        self, profile_id: str, display_name: Optional[str] = None
    ) -> Dict[str, Any]:
        safe_id = sanitize_profile_id(profile_id)
        data = self._load_profile(safe_id)
        if display_name:
            data["display_name"] = display_name.strip()[:48]
        self._save_profile(data)
        return {
            "profile_id": data["profile_id"],
            "display_name": data.get("display_name", safe_id),
            "signs_count": len(data.get("signs", [])),
        }

    def list_signs(self, profile_id: Optional[str] = None) -> List[Dict[str, Any]]:
        pdata = self._load_profile(sanitize_profile_id(profile_id))
        out = []
        for s in pdata.get("signs", []):
            out.append(
                {
                    "id": s["id"],
                    "label": s["label"],
                    "category": s.get("category", "Kustom"),
                    "handedness": s.get("handedness", "two_hands"),
                    "dominant_hand": s.get("dominant_hand", "right"),
                    "active_frames": s.get("active_frames", TARGET_SEQ_LEN),
                    "augmented_samples": s.get("augmented_samples", 24),
                    "created_at": s.get("created_at"),
                    "verified_count": s.get("verified_count", 0),
                }
            )
        return out

    def train_one_shot(
        self,
        profile_id: Optional[str],
        label: str,
        category: str,
        handedness: str,
        raw_sequence: List[List[float]],
        trim_start: float = 0.0,
        trim_end: float = 1.0,
        augment_count: int = 24,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        safe_profile = sanitize_profile_id(profile_id)
        clean_label = (label or "").strip()
        if not clean_label:
            raise ValueError("Nama kata atau frasa wajib diisi.")
        if len(clean_label) > 60:
            raise ValueError("Nama kata maksimal 60 karakter.")

        hand_mode = handedness if handedness in ("one_hand", "two_hands") else "two_hands"
        arr = validate_sequence(raw_sequence)
        cleaned, dominant_hand = trim_and_clean_sequence(
            arr, trim_start=trim_start, trim_end=trim_end, handedness=hand_mode
        )
        canonical = canonical_hand_view(cleaned, handedness=hand_mode)

        seed = abs(hash(clean_label.lower())) % (2**31)
        augmented_seqs = augment_sequence(canonical, num_augments=augment_count, seed=seed)
        embeddings = np.stack([compute_embedding(s) for s in augmented_seqs], axis=0)

        proto_vec = np.mean(embeddings, axis=0)
        proto_norm = float(np.linalg.norm(proto_vec))
        if proto_norm > 1e-8:
            proto_vec = proto_vec / proto_norm

        base_30 = augmented_seqs[0]
        fast_30 = resample_sequence(_time_warp_sequence(base_30, 0.8), TARGET_SEQ_LEN)
        slow_30 = resample_sequence(_time_warp_sequence(base_30, 1.25), TARGET_SEQ_LEN)

        sign_id = f"cust_{uuid.uuid4().hex[:10]}"
        record = {
            "id": sign_id,
            "label": clean_label,
            "category": (category or "Dialek/Kustom").strip()[:40],
            "handedness": hand_mode,
            "dominant_hand": dominant_hand,
            "active_frames": int(cleaned.shape[0]),
            "augmented_samples": len(augmented_seqs),
            "embedding_dim": int(proto_vec.shape[0]),
            "prototype_vec": np.round(proto_vec, 5).tolist(),
            "templates": [
                np.round(base_30, 4).tolist(),
                np.round(fast_30, 4).tolist(),
                np.round(slow_30, 4).tolist(),
            ],
            "verified_count": 0,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }

        pdata = self._load_profile(safe_profile)
        # Ganti jika label yang persis sama (case-insensitive) sudah ada di profil ini
        existing = [
            s for s in pdata.get("signs", []) if s["label"].lower() != clean_label.lower()
        ]
        existing.append(record)
        pdata["signs"] = existing
        self._save_profile(pdata)

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "profile_id": safe_profile,
            "sign": {
                "id": sign_id,
                "label": record["label"],
                "category": record["category"],
                "handedness": hand_mode,
                "dominant_hand": dominant_hand,
                "active_frames": record["active_frames"],
                "augmented_samples": record["augmented_samples"],
                "embedding_dim": record["embedding_dim"],
                "training_time_ms": elapsed_ms,
                "created_at": record["created_at"],
                "verified_count": 0,
            },
        }

    def delete_sign(self, profile_id: Optional[str], sign_id: str) -> bool:
        safe_profile = sanitize_profile_id(profile_id)
        pdata = self._load_profile(safe_profile)
        before = len(pdata.get("signs", []))
        pdata["signs"] = [s for s in pdata.get("signs", []) if s["id"] != sign_id]
        if len(pdata["signs"]) == before:
            return False
        self._save_profile(pdata)
        return True

    def mark_verified(
        self, profile_id: Optional[str], sign_id: str, verified_count: int
    ) -> Optional[Dict[str, Any]]:
        safe_profile = sanitize_profile_id(profile_id)
        pdata = self._load_profile(safe_profile)
        for s in pdata.get("signs", []):
            if s["id"] == sign_id:
                s["verified_count"] = max(int(s.get("verified_count", 0)), int(verified_count))
                self._save_profile(pdata)
                return {"id": s["id"], "verified_count": s["verified_count"]}
        return None

    def match_sequence(
        self,
        profile_id: Optional[str],
        raw_sequence: List[List[float]],
        target_sign_id: Optional[str] = None,
        top_k: int = 3,
    ) -> Dict[str, Any]:
        safe_profile = sanitize_profile_id(profile_id)
        pdata = self._load_profile(safe_profile)
        signs = pdata.get("signs", [])
        if target_sign_id:
            signs = [s for s in signs if s["id"] == target_sign_id]

        if not signs:
            return {
                "profile_id": safe_profile,
                "matched": False,
                "label": None,
                "confidence": 0.0,
                "candidates": [],
            }

        arr = validate_sequence(raw_sequence)
        try:
            cleaned_two, _ = trim_and_clean_sequence(arr, 0.0, 1.0, handedness="two_hands")
        except ValueError:
            return {
                "profile_id": safe_profile,
                "matched": False,
                "label": None,
                "confidence": 0.0,
                "candidates": [],
            }

        live_two_30 = resample_sequence(cleaned_two, TARGET_SEQ_LEN)
        live_two_emb = compute_embedding(live_two_30)

        # Hitung kandidat representasi satu tangan (tangan terkuat pada live sequence)
        cleaned_one = canonical_hand_view(cleaned_two, handedness="one_hand")
        live_one_30 = resample_sequence(cleaned_one, TARGET_SEQ_LEN)
        live_one_emb = compute_embedding(live_one_30)

        scored: List[Dict[str, Any]] = []
        for s in signs:
            hand_mode = s.get("handedness", "two_hands")
            live_seq = live_one_30 if hand_mode == "one_hand" else live_two_30
            live_emb = live_one_emb if hand_mode == "one_hand" else live_two_emb

            proto_vec = np.asarray(s["prototype_vec"], dtype=np.float32)
            if proto_vec.shape[0] != live_emb.shape[0]:
                continue

            cos_raw = float(np.dot(live_emb, proto_vec))
            cos_sim = max(0.0, min(1.0, cos_raw))

            best_dtw = min(
                banded_dtw_distance(live_seq, np.asarray(tpl, dtype=np.float32))
                for tpl in s.get("templates", [])
            )
            dtw_sim = math.exp(-best_dtw / 1.15)

            confidence = 0.45 * cos_sim + 0.55 * dtw_sim
            scored.append(
                {
                    "id": s["id"],
                    "label": s["label"],
                    "category": s.get("category", "Kustom"),
                    "handedness": hand_mode,
                    "confidence": round(confidence, 4),
                    "cosine_similarity": round(cos_sim, 4),
                    "dtw_distance": round(best_dtw, 4),
                    "source": "custom",
                }
            )

        scored.sort(key=lambda item: item["confidence"], reverse=True)
        top_candidates = scored[: max(1, top_k)]
        best = top_candidates[0] if top_candidates else None
        is_match = bool(best and best["confidence"] >= 0.72)

        return {
            "profile_id": safe_profile,
            "matched": is_match,
            "label": best["label"] if best else None,
            "confidence": best["confidence"] if best else 0.0,
            "best": best,
            "candidates": top_candidates,
        }

    def save_community_contribution(
        self,
        profile_id: Optional[str],
        label: str,
        category: str,
        handedness: str,
        raw_sequence: List[List[float]],
        consent: bool,
    ) -> Dict[str, Any]:
        if not consent:
            raise ValueError("Persetujuan kontribusi dataset wajib dicentang terlebih dahulu.")

        safe_profile = sanitize_profile_id(profile_id)
        clean_label = (label or "").strip()
        if not clean_label:
            raise ValueError("Label kata tidak boleh kosong.")

        arr = validate_sequence(raw_sequence)
        hand_mode = handedness if handedness in ("one_hand", "two_hands") else "two_hands"
        cleaned, dominant_hand = trim_and_clean_sequence(arr, 0.0, 1.0, handedness=hand_mode)
        canonical_30 = resample_sequence(cleaned, TARGET_SEQ_LEN)

        contrib_id = f"contrib_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
        payload = {
            "contribution_id": contrib_id,
            "submitted_at": datetime.now(timezone.utc).isoformat(),
            "source_profile": safe_profile,
            "label": clean_label,
            "category": (category or "Dialek/Kustom").strip()[:40],
            "handedness": hand_mode,
            "dominant_hand": dominant_hand,
            "active_frames": int(cleaned.shape[0]),
            "sequence_30x126": np.round(canonical_30, 5).tolist(),
        }
        out_path = os.path.join(self.contributions_dir, f"{contrib_id}.json")
        _atomic_write_json(out_path, payload)

        return {
            "contribution_id": contrib_id,
            "label": clean_label,
            "total_contributions": self.count_contributions(),
        }

    def count_contributions(self) -> int:
        if not os.path.exists(self.contributions_dir):
            return 0
        return sum(1 for f in os.listdir(self.contributions_dir) if f.endswith(".json"))
