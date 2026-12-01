"""
Backend FastAPI Server untuk Jemari IsyaraKu
Menyediakan REST API untuk:
1. Inferensi pengenalan kata utama WL-BISINDO 32 kelas (Bi-LSTM)
2. Studio Kosakata Kustom One-Shot Learning (Ekstraksi 126D, Augmentasi Sintetis, Vektor & DTW)
3. Isolasi Profil Pengguna & Kontribusi Dataset Komunitas
4. Serving static files antarmuka web
"""

import os
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from inference import get_engine
from oneshot import DEFAULT_PROFILE_ID, OneShotCustomStore

app = FastAPI(
    title="Jemari IsyaraKu API",
    description="Sistem Komunikasi BISINDO Dua Arah & Studio Kosakata Kustom One-Shot Learning",
    version="3.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = get_engine()
oneshot_store = OneShotCustomStore()


class SequencePayload(BaseModel):
    sequence: List[List[float]]
    top_k: Optional[int] = 3
    profile_id: Optional[str] = None


class ProfileCreatePayload(BaseModel):
    profile_id: str = Field(..., min_length=1, max_length=32)
    display_name: Optional[str] = Field(default=None, max_length=48)


class CustomTrainPayload(BaseModel):
    profile_id: Optional[str] = DEFAULT_PROFILE_ID
    label: str = Field(..., min_length=1, max_length=60)
    category: Optional[str] = "Dialek/Kustom"
    handedness: Optional[str] = "two_hands"
    sequence: List[List[float]]
    trim_start: float = Field(default=0.0, ge=0.0, le=0.95)
    trim_end: float = Field(default=1.0, ge=0.05, le=1.0)
    augment_count: int = Field(default=24, ge=4, le=64)


class CustomMatchPayload(BaseModel):
    profile_id: Optional[str] = DEFAULT_PROFILE_ID
    sequence: List[List[float]]
    target_sign_id: Optional[str] = None
    top_k: int = Field(default=3, ge=1, le=10)


class CustomVerifyPayload(BaseModel):
    profile_id: Optional[str] = DEFAULT_PROFILE_ID
    sign_id: str
    verified_count: int = Field(default=1, ge=1, le=10)


class CommunityContributePayload(BaseModel):
    profile_id: Optional[str] = DEFAULT_PROFILE_ID
    label: str = Field(..., min_length=1, max_length=60)
    category: Optional[str] = "Dialek/Kustom"
    handedness: Optional[str] = "two_hands"
    sequence: List[List[float]]
    consent: bool = False


@app.get("/api/health")
def health_check():
    return {
        "status": "online",
        "service": "Jemari IsyaraKu",
        "version": "3.0.0",
        "word_classes_count": len(engine.labels),
        "oneshot_ready": True,
        "contributions_count": oneshot_store.count_contributions(),
        "device": str(engine.device),
    }


@app.get("/api/vocab")
def get_vocabulary():
    """Mengembalikan daftar 32 kosakata dasar WL-BISINDO beserta kategori."""
    return {
        "count": len(engine.labels),
        "words": engine.labels,
    }


@app.post("/api/predict/word")
def predict_word_sequence(payload: SequencePayload):
    """
    Menerima urutan landmark temporal (T x 126) dan menggabungkan
    inferensi model global 32 kelas dengan kosakata kustom profil pengguna (jika ada).
    """
    if not payload.sequence:
        raise HTTPException(status_code=400, detail="Data sequence kosong.")

    base_res = engine.predict(payload.sequence, top_k=payload.top_k or 3)
    if "error" in base_res:
        raise HTTPException(status_code=422, detail=base_res["error"])

    base_res["source"] = "wl-bisindo"
    for alt in base_res.get("top_k", []):
        alt["source"] = "wl-bisindo"

    if payload.profile_id:
        try:
            custom_res = oneshot_store.match_sequence(
                profile_id=payload.profile_id,
                raw_sequence=payload.sequence,
                top_k=payload.top_k or 3,
            )
            best_custom = custom_res.get("best")
            if best_custom and custom_res.get("matched"):
                # Jika kecocokan one-shot kuat dan lebih tinggi (atau sangat meyakinkan), prioritaskan
                if best_custom["confidence"] >= max(0.76, float(base_res.get("confidence", 0.0)) * 0.92):
                    merged_top = [
                        {
                            "id": best_custom["id"],
                            "gloss": best_custom["label"].lower(),
                            "display": best_custom["label"],
                            "category": best_custom.get("category", "Kustom"),
                            "confidence": best_custom["confidence"],
                            "source": "custom",
                        }
                    ] + base_res.get("top_k", [])[: max(1, (payload.top_k or 3) - 1)]

                    return {
                        "class_id": best_custom["id"],
                        "gloss": best_custom["label"].lower(),
                        "label": best_custom["label"],
                        "category": best_custom.get("category", "Kustom"),
                        "confidence": best_custom["confidence"],
                        "source": "custom",
                        "dtw_distance": best_custom.get("dtw_distance"),
                        "cosine_similarity": best_custom.get("cosine_similarity"),
                        "top_k": merged_top,
                    }
        except ValueError:
            pass

    return base_res


@app.get("/api/profiles")
def list_profiles():
    return {"profiles": oneshot_store.list_profiles()}


@app.post("/api/profiles")
def create_profile(payload: ProfileCreatePayload):
    try:
        profile = oneshot_store.create_or_ensure_profile(
            payload.profile_id, payload.display_name
        )
        return {"profile": profile}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/custom/signs")
def list_custom_signs(profile_id: str = Query(default=DEFAULT_PROFILE_ID)):
    try:
        signs = oneshot_store.list_signs(profile_id)
        return {"profile_id": profile_id, "count": len(signs), "signs": signs}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/custom/train")
def train_custom_sign(payload: CustomTrainPayload):
    try:
        return oneshot_store.train_one_shot(
            profile_id=payload.profile_id,
            label=payload.label,
            category=payload.category or "Dialek/Kustom",
            handedness=payload.handedness or "two_hands",
            raw_sequence=payload.sequence,
            trim_start=payload.trim_start,
            trim_end=payload.trim_end,
            augment_count=payload.augment_count,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.delete("/api/custom/signs/{sign_id}")
def delete_custom_sign(
    sign_id: str, profile_id: str = Query(default=DEFAULT_PROFILE_ID)
):
    try:
        deleted = oneshot_store.delete_sign(profile_id, sign_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Kosakata kustom tidak ditemukan.")
        return {"deleted": True, "sign_id": sign_id, "profile_id": profile_id}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/custom/verify")
def verify_custom_sign(payload: CustomVerifyPayload):
    try:
        res = oneshot_store.mark_verified(
            payload.profile_id, payload.sign_id, payload.verified_count
        )
        if not res:
            raise HTTPException(status_code=404, detail="Kosakata kustom tidak ditemukan.")
        return res
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/custom/match")
def match_custom_sign(payload: CustomMatchPayload):
    try:
        return oneshot_store.match_sequence(
            profile_id=payload.profile_id,
            raw_sequence=payload.sequence,
            target_sign_id=payload.target_sign_id,
            top_k=payload.top_k,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.post("/api/custom/contribute")
def contribute_custom_dataset(payload: CommunityContributePayload):
    try:
        return oneshot_store.save_community_contribution(
            profile_id=payload.profile_id,
            label=payload.label,
            category=payload.category or "Dialek/Kustom",
            handedness=payload.handedness or "two_hands",
            raw_sequence=payload.sequence,
            consent=payload.consent,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.get("/api/custom/contributions/count")
def contributions_count():
    return {"total_contributions": oneshot_store.count_contributions()}


# Mount direktori web untuk antarmuka pengguna pada root '/'
web_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "web"))
if os.path.exists(web_dir):
    app.mount("/", StaticFiles(directory=web_dir, html=True), name="web")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
