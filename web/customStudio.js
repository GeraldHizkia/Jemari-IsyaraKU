/**
 * Studio Kosakata Kustom (One-Shot Learning) untuk Jemari IsyaraKu.
 * Menangani:
 * 1. Input video fleksibel (rekam kamera dengan hitung mundur 3-2-1 atau unggah video 2-5 detik)
 * 2. Ekstraksi koordinat 126D + pratinjau kerangka MediaPipe di atas video
 * 3. Pemotong segmen awal-akhir + pemutaran ulang segmen
 * 4. Pelatihan cepat one-shot ke backend (/api/custom/train) + isolasi profil pengguna
 * 5. Verifikasi praktik langsung 2-3x pasca-latih (/api/custom/match & /api/custom/verify)
 * 6. Kontribusi dataset komunitas (/api/custom/contribute)
 */

import { createHandLandmarker, startCamera, stopCamera, drawMultiHands } from "./hands.js";
import { normalizeSingleHandLandmarks } from "./alphabet.js";

const LOCAL_PROFILE_KEY = "isyaraku_active_profile_v1";
const LOCAL_SEQ_CACHE_KEY = "isyaraku_custom_sequences_v1";

function toProfileId(displayName) {
  const slug = (displayName || "")
    .toLowerCase()
    .trim()
    .replace(/[^a-z0-9_-]+/g, "_")
    .replace(/^_+|_+$/g, "")
    .slice(0, 32);
  return slug || "profil_baru";
}

function extract126DFrame(multiLandmarks, handednesses) {
  let left = new Array(63).fill(0);
  let right = new Array(63).fill(0);
  if (multiLandmarks && multiLandmarks.length > 0) {
    for (let i = 0; i < multiLandmarks.length; i++) {
      const lm = multiLandmarks[i];
      const hand = handednesses?.[i]?.[0]?.categoryName || "Right";
      const norm = normalizeSingleHandLandmarks(lm);
      if (hand === "Left") left = norm;
      else right = norm;
    }
  }
  return left.concat(right);
}

function loadLocalSequenceCache() {
  try {
    return JSON.parse(localStorage.getItem(LOCAL_SEQ_CACHE_KEY) || "{}");
  } catch {
    return {};
  }
}

function saveLocalSequenceCache(profileId, signId, sequence) {
  try {
    const cache = loadLocalSequenceCache();
    cache[profileId] = cache[profileId] || {};
    cache[profileId][signId] = sequence;
    localStorage.setItem(LOCAL_SEQ_CACHE_KEY, JSON.stringify(cache));
  } catch {
    // Abaikan jika kuota localStorage penuh.
  }
}

export function initCustomStudio({ getSharedLandmarker, setSharedLandmarker, wordRecognizer, tts, onProfileChanged }) {
  const studioProfileSelect = document.getElementById("studioProfileSelect");
  const openProfileModalBtn = document.getElementById("openProfileModalBtn");
  const profileMenuBtn = document.getElementById("profileMenuBtn");
  const mobileProfileBtn = document.getElementById("mobileProfileBtn");
  const headerProfileLabel = document.getElementById("headerProfileLabel");

  const profileModal = document.getElementById("profileModal");
  const closeProfileBtn = document.getElementById("closeProfileBtn");
  const profileList = document.getElementById("profileList");
  const createProfileForm = document.getElementById("createProfileForm");
  const newProfileNameInput = document.getElementById("newProfileNameInput");
  const profileFormError = document.getElementById("profileFormError");

  const sourceTabRecord = document.getElementById("sourceTabRecord");
  const sourceTabUpload = document.getElementById("sourceTabUpload");
  const studioRecordControls = document.getElementById("studioRecordControls");
  const studioUploadControls = document.getElementById("studioUploadControls");
  const studioVideo = document.getElementById("studioVideo");
  const studioOverlay = document.getElementById("studioOverlay");
  const studioCtx = studioOverlay.getContext("2d");
  const videoStage = studioVideo.closest(".video-stage");

  const studioEmptyState = document.getElementById("studioEmptyState");
  const studioEmptyTitle = document.getElementById("studioEmptyTitle");
  const studioEmptyDesc = document.getElementById("studioEmptyDesc");
  const studioCountdownBadge = document.getElementById("studioCountdownBadge");
  const studioCountdownNumber = document.getElementById("studioCountdownNumber");
  const studioStatusText = document.getElementById("studioStatusText");
  const studioFrameStats = document.getElementById("studioFrameStats");

  const studioRecordBtn = document.getElementById("studioRecordBtn");
  const studioStopRecordBtn = document.getElementById("studioStopRecordBtn");
  const studioVideoUpload = document.getElementById("studioVideoUpload");
  const studioExtractStatus = document.getElementById("studioExtractStatus");

  const studioTrimmerBox = document.getElementById("studioTrimmerBox");
  const trimStartRange = document.getElementById("trimStartRange");
  const trimEndRange = document.getElementById("trimEndRange");
  const trimReadout = document.getElementById("trimReadout");
  const studioPreviewTrimBtn = document.getElementById("studioPreviewTrimBtn");
  const studioHandQualityInfo = document.getElementById("studioHandQualityInfo");

  const customTrainForm = document.getElementById("customTrainForm");
  const customLabelInput = document.getElementById("customLabelInput");
  const customCategorySelect = document.getElementById("customCategorySelect");
  const studioErrorBanner = document.getElementById("studioErrorBanner");
  const studioErrorTitle = document.getElementById("studioErrorTitle");
  const studioErrorDesc = document.getElementById("studioErrorDesc");
  const studioTrainSuccess = document.getElementById("studioTrainSuccess");
  const studioTrainSuccessTitle = document.getElementById("studioTrainSuccessTitle");
  const studioTrainSuccessDesc = document.getElementById("studioTrainSuccessDesc");
  const trainCustomBtn = document.getElementById("trainCustomBtn");

  const studioVerifyCard = document.getElementById("studioVerifyCard");
  const verifyTargetTitle = document.getElementById("verifyTargetTitle");
  const verifyScoreText = document.getElementById("verifyScoreText");
  const verifySlots = [
    document.getElementById("verifySlot1"),
    document.getElementById("verifySlot2"),
    document.getElementById("verifySlot3"),
  ];
  const verifyHintText = document.getElementById("verifyHintText");
  const startVerifyBtn = document.getElementById("startVerifyBtn");
  const stopVerifyBtn = document.getElementById("stopVerifyBtn");
  const verifyTriggerBtn = document.getElementById("verifyTriggerBtn");

  const customSignsCount = document.getElementById("customSignsCount");
  const customSignsEmpty = document.getElementById("customSignsEmpty");
  const customSignsList = document.getElementById("customSignsList");

  const contributeModal = document.getElementById("contributeModal");
  const closeContribBtn = document.getElementById("closeContribBtn");
  const cancelContribBtn = document.getElementById("cancelContribBtn");
  const confirmContribBtn = document.getElementById("confirmContribBtn");
  const contribConsentCheck = document.getElementById("contribConsentCheck");
  const contribSummaryText = document.getElementById("contribSummaryText");
  const contribErrorMsg = document.getElementById("contribErrorMsg");
  const communityContribCounter = document.getElementById("communityContribCounter");

  const studioState = {
    sourceMode: "record", // "record" | "upload"
    activeProfileId: localStorage.getItem(LOCAL_PROFILE_KEY) || "bawaan",
    profiles: [],
    signs: [],
    capturedFrames: [], // Array<{ t: number, features: number[], landmarks: any[], handednesses: any[] }>
    durationSec: 0,
    recordedUrl: null,
    isRecording: false,
    recordingRaf: null,
    recordTimer: null,
    mediaRecorder: null,
    recordedChunks: [],
    activeVerifySign: null,
    isVerifying: false,
    verifyPasses: 0,
    verifyBuffer: [],
    verifyRaf: null,
    verifyLastTime: -1,
    verifyCooldownUntil: 0,
    pendingContribution: null,
  };

  function showError(title, desc) {
    studioErrorTitle.textContent = title;
    studioErrorDesc.textContent = desc;
    studioErrorBanner.hidden = false;
  }

  function hideError() {
    studioErrorBanner.hidden = true;
  }

  async function ensureLandmarker(mode = "VIDEO") {
    let lm = getSharedLandmarker();
    if (!lm) {
      lm = await createHandLandmarker(2);
      setSharedLandmarker(lm);
    }
    return lm;
  }

  function syncOverlaySize() {
    studioOverlay.width = studioVideo.videoWidth || 640;
    studioOverlay.height = studioVideo.videoHeight || 480;
  }

  /* ----------------------- Profil Pengguna Terisolasi -------------------- */

  async function refreshProfiles() {
    try {
      const res = await fetch("/api/profiles");
      if (!res.ok) throw new Error("HTTP " + res.status);
      const data = await res.json();
      studioState.profiles = data.profiles || [];
    } catch {
      studioState.profiles = [{ profile_id: studioState.activeProfileId, display_name: "Bawaan", signs_count: 0 }];
    }

    if (!studioState.profiles.some((p) => p.profile_id === studioState.activeProfileId)) {
      studioState.activeProfileId = studioState.profiles[0]?.profile_id || "bawaan";
    }

    renderProfileControls();
    await refreshCustomSigns();
  }

  function renderProfileControls() {
    const active = studioState.profiles.find((p) => p.profile_id === studioState.activeProfileId) || {
      profile_id: studioState.activeProfileId,
      display_name: studioState.activeProfileId,
    };

    if (headerProfileLabel) {
      headerProfileLabel.textContent = `Profil: ${active.display_name}`;
    }

    studioProfileSelect.innerHTML = "";
    studioState.profiles.forEach((p) => {
      const opt = document.createElement("option");
      opt.value = p.profile_id;
      opt.textContent = `${p.display_name} (${p.signs_count || 0} kata)`;
      if (p.profile_id === studioState.activeProfileId) opt.selected = true;
      studioProfileSelect.appendChild(opt);
    });

    profileList.innerHTML = "";
    studioState.profiles.forEach((p) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `profile-item${p.profile_id === studioState.activeProfileId ? " is-active" : ""}`;
      btn.innerHTML = `<span><strong>${p.display_name}</strong></span><span class="mono-meta">${p.signs_count || 0} kata</span>`;
      btn.addEventListener("click", async () => {
        await switchProfile(p.profile_id);
        profileModal.close();
      });
      profileList.appendChild(btn);
    });
  }

  async function switchProfile(profileId) {
    studioState.activeProfileId = profileId || "bawaan";
    localStorage.setItem(LOCAL_PROFILE_KEY, studioState.activeProfileId);
    wordRecognizer.setProfileId(studioState.activeProfileId);
    if (onProfileChanged) onProfileChanged(studioState.activeProfileId);
    await refreshProfiles();
  }

  studioProfileSelect.addEventListener("change", (e) => switchProfile(e.target.value));

  [profileMenuBtn, openProfileModalBtn, mobileProfileBtn].forEach((btn) => {
    if (btn) {
      btn.addEventListener("click", () => {
        profileFormError.hidden = true;
        profileModal.showModal();
        newProfileNameInput.focus();
      });
    }
  });

  closeProfileBtn.addEventListener("click", () => profileModal.close());
  profileModal.addEventListener("click", (e) => {
    if (e.target === profileModal) profileModal.close();
  });

  createProfileForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    profileFormError.hidden = true;
    const displayName = newProfileNameInput.value.trim();
    if (!displayName) {
      profileFormError.textContent = "Masukkan nama profil terlebih dahulu.";
      profileFormError.hidden = false;
      return;
    }

    const profileId = toProfileId(displayName);
    try {
      const res = await fetch("/api/profiles", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ profile_id: profileId, display_name: displayName }),
      });
      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || "Gagal membuat profil.");
      }
      newProfileNameInput.value = "";
      await switchProfile(profileId);
      profileModal.close();
    } catch (err) {
      profileFormError.textContent = err.message;
      profileFormError.hidden = false;
    }
  });

  /* ----------------------- Switcher Sumber Video ------------------------- */

  function setSourceMode(mode) {
    studioState.sourceMode = mode;
    sourceTabRecord.classList.toggle("active", mode === "record");
    sourceTabUpload.classList.toggle("active", mode === "upload");
    sourceTabRecord.setAttribute("aria-selected", String(mode === "record"));
    sourceTabUpload.setAttribute("aria-selected", String(mode === "upload"));
    studioRecordControls.hidden = mode !== "record";
    studioUploadControls.hidden = mode !== "upload";
    videoStage.classList.toggle("is-mirrored", mode === "record");
  }

  sourceTabRecord.addEventListener("click", () => setSourceMode("record"));
  sourceTabUpload.addEventListener("click", () => setSourceMode("upload"));

  /* ----------------------- Rekam Kamera & Hitung Mundur ------------------ */

  function sleep(ms) {
    return new Promise((resolve) => setTimeout(resolve, ms));
  }

  function resetCapturedClip() {
    if (studioState.recordedUrl) {
      URL.revokeObjectURL(studioState.recordedUrl);
      studioState.recordedUrl = null;
    }
    studioState.capturedFrames = [];
    studioState.durationSec = 0;
    studioTrimmerBox.hidden = true;
  }

  async function startCameraRecording() {
    hideError();
    stopVerification();
    resetCapturedClip();
    studioTrainSuccess.hidden = true;

    studioRecordBtn.disabled = true;
    studioEmptyState.hidden = true;
    studioStatusText.textContent = "Menyiapkan kamera & pelacak tangan...";

    try {
      const landmarker = await ensureLandmarker("VIDEO");
      const stream = await startCamera(studioVideo);
      videoStage.classList.add("is-mirrored");
      syncOverlaySize();

      // Hitung mundur 3-2-1 agar pengguna sempat bersiap
      studioCountdownBadge.hidden = false;
      for (const n of [3, 2, 1]) {
        studioCountdownNumber.textContent = String(n);
        studioStatusText.textContent = `Mulai merekam dalam ${n} detik...`;
        await sleep(850);
      }
      studioCountdownBadge.hidden = true;

      studioState.isRecording = true;
      studioStopRecordBtn.disabled = false;
      studioStatusText.textContent = "Merekam isyarat (maks 4 detik)...";

      studioState.recordedChunks = [];
      if (typeof MediaRecorder !== "undefined") {
        try {
          const rec = new MediaRecorder(stream);
          rec.ondataavailable = (ev) => {
            if (ev.data && ev.data.size > 0) studioState.recordedChunks.push(ev.data);
          };
          rec.onstop = () => {
            if (studioState.recordedChunks.length > 0) {
              const blob = new Blob(studioState.recordedChunks, { type: rec.mimeType || "video/webm" });
              studioState.recordedUrl = URL.createObjectURL(blob);
              studioVideo.srcObject = null;
              studioVideo.src = studioState.recordedUrl;
              studioVideo.loop = false;
              studioVideo.load();
            }
          };
          studioState.mediaRecorder = rec;
          rec.start(100);
        } catch {
          studioState.mediaRecorder = null;
        }
      }

      const startMs = performance.now();
      let lastVideoTime = -1;

      const captureLoop = () => {
        if (!studioState.isRecording) return;
        const elapsed = (performance.now() - startMs) / 1000;
        if (studioVideo.currentTime !== lastVideoTime && studioVideo.readyState >= 2) {
          lastVideoTime = studioVideo.currentTime;
          const result = landmarker.detectForVideo(studioVideo, performance.now());
          const multi = result.landmarks || [];
          const handed = result.handednesses || [];
          drawMultiHands(studioCtx, multi, handed, studioOverlay.width, studioOverlay.height);

          studioState.capturedFrames.push({
            t: elapsed,
            features: extract126DFrame(multi, handed),
            landmarks: multi,
            handednesses: handed,
          });
          studioFrameStats.textContent = `${studioState.capturedFrames.length} frame`;
        }
        studioState.recordingRaf = requestAnimationFrame(captureLoop);
      };

      captureLoop();
      studioState.recordTimer = setTimeout(() => finishCameraRecording(), 4000);
    } catch (err) {
      studioCountdownBadge.hidden = true;
      studioEmptyState.hidden = false;
      studioRecordBtn.disabled = false;
      studioStopRecordBtn.disabled = true;
      showError("Gagal merekam kamera di Studio", err.message || "Pastikan izin kamera diaktifkan.");
    }
  }

  function finishCameraRecording() {
    if (!studioState.isRecording) return;
    studioState.isRecording = false;
    clearTimeout(studioState.recordTimer);
    if (studioState.recordingRaf) cancelAnimationFrame(studioState.recordingRaf);

    if (studioState.mediaRecorder && studioState.mediaRecorder.state !== "inactive") {
      studioState.mediaRecorder.stop();
    }
    stopCamera(studioVideo);

    studioRecordBtn.disabled = false;
    studioStopRecordBtn.disabled = true;

    const frames = studioState.capturedFrames;
    studioState.durationSec = frames.length > 0 ? frames[frames.length - 1].t : 0;
    finalizeLoadedClip();
  }

  studioRecordBtn.addEventListener("click", startCameraRecording);
  studioStopRecordBtn.addEventListener("click", finishCameraRecording);

  /* ----------------------- Unggah Berkas Video (2-5s) -------------------- */

  studioVideoUpload.addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;

    hideError();
    stopVerification();
    resetCapturedClip();
    studioTrainSuccess.hidden = true;
    studioEmptyState.hidden = true;
    videoStage.classList.remove("is-mirrored");

    const fileUrl = URL.createObjectURL(file);
    studioState.recordedUrl = fileUrl;
    studioVideo.srcObject = null;
    studioVideo.src = fileUrl;

    studioExtractStatus.textContent = "Memuat video & mengekstrak kerangka tangan...";
    studioStatusText.textContent = "Memindai video...";

    try {
      await new Promise((resolve, reject) => {
        studioVideo.onloadedmetadata = () => resolve();
        studioVideo.onerror = () => reject(new Error("Format video tidak dapat diputar oleh browser."));
      });

      const dur = studioVideo.duration;
      if (!Number.isFinite(dur) || dur < 0.4) {
        throw new Error("Durasi video terlalu pendek.");
      }
      if (dur > 12) {
        throw new Error("Video terlalu panjang. Gunakan potongan pendek 2 hingga 5 detik.");
      }

      syncOverlaySize();
      const landmarker = await ensureLandmarker("VIDEO");
      const targetSampleCount = Math.min(75, Math.max(18, Math.round(dur * 15)));
      const baseTs = performance.now();

      for (let i = 0; i < targetSampleCount; i++) {
        const tSec = (i / Math.max(1, targetSampleCount - 1)) * Math.max(0.1, dur - 0.05);
        studioVideo.currentTime = tSec;
        await new Promise((res) => {
          studioVideo.onseeked = () => res();
        });
        const result = landmarker.detectForVideo(studioVideo, baseTs + (i + 1) * 33);
        const multi = result.landmarks || [];
        const handed = result.handednesses || [];
        drawMultiHands(studioCtx, multi, handed, studioOverlay.width, studioOverlay.height);

        studioState.capturedFrames.push({
          t: tSec,
          features: extract126DFrame(multi, handed),
          landmarks: multi,
          handednesses: handed,
        });
        studioFrameStats.textContent = `${studioState.capturedFrames.length} frame`;
      }

      studioState.durationSec = dur;
      studioExtractStatus.textContent = `Selesai memindai ${studioState.capturedFrames.length} frame dari berkas "${file.name}".`;
      finalizeLoadedClip();
    } catch (err) {
      studioEmptyState.hidden = false;
      studioExtractStatus.textContent = "Gagal memindai video.";
      showError("Video unggahan tidak dapat diproses", err.message);
    }
  });

  /* ----------------------- Pemotong Segmen & Pratinjau ------------------- */

  function getActiveFrameCountInWindow() {
    const n = studioState.capturedFrames.length;
    if (n === 0) return { total: 0, active: 0, startIdx: 0, endIdx: 0 };
    const sRatio = Number(trimStartRange.value) / 100;
    const eRatio = Number(trimEndRange.value) / 100;
    const startIdx = Math.floor(sRatio * n);
    const endIdx = Math.max(startIdx + 1, Math.ceil(eRatio * n));
    const slice = studioState.capturedFrames.slice(startIdx, endIdx);
    const active = slice.filter((f) => f.landmarks && f.landmarks.length > 0).length;
    return { total: slice.length, active, startIdx, endIdx };
  }

  function updateTrimmerReadout() {
    const dur = studioState.durationSec || 0;
    const sRatio = Number(trimStartRange.value) / 100;
    const eRatio = Number(trimEndRange.value) / 100;
    const sSec = (sRatio * dur).toFixed(1);
    const eSec = (eRatio * dur).toFixed(1);
    const stats = getActiveFrameCountInWindow();
    trimReadout.textContent = `${sSec}d - ${eSec}d (${stats.active} frame tangan)`;
    studioHandQualityInfo.textContent =
      stats.active >= 5
        ? "Kerangka tangan jelas & siap dilatih"
        : "Tangan terdeteksi kurang dari 5 frame pada segmen ini";
  }

  function finalizeLoadedClip() {
    const frames = studioState.capturedFrames;
    if (frames.length === 0) {
      studioEmptyState.hidden = false;
      studioStatusText.textContent = "Tidak ada frame terekam";
      return;
    }

    trimStartRange.value = "0";
    trimEndRange.value = "100";
    studioTrimmerBox.hidden = false;
    updateTrimmerReadout();

    // Tampilkan frame pertama yang memiliki tangan
    const firstActive = frames.find((f) => f.landmarks && f.landmarks.length > 0) || frames[0];
    drawMultiHands(studioCtx, firstActive.landmarks, firstActive.handednesses, studioOverlay.width, studioOverlay.height);
    studioStatusText.textContent = "Pratinjau kerangka siap dipangkas & dilatih";
  }

  trimStartRange.addEventListener("input", () => {
    if (Number(trimStartRange.value) >= Number(trimEndRange.value) - 8) {
      trimStartRange.value = String(Math.max(0, Number(trimEndRange.value) - 8));
    }
    updateTrimmerReadout();
  });

  trimEndRange.addEventListener("input", () => {
    if (Number(trimEndRange.value) <= Number(trimStartRange.value) + 8) {
      trimEndRange.value = String(Math.min(100, Number(trimStartRange.value) + 8));
    }
    updateTrimmerReadout();
  });

  studioPreviewTrimBtn.addEventListener("click", async () => {
    const { startIdx, endIdx } = getActiveFrameCountInWindow();
    const slice = studioState.capturedFrames.slice(startIdx, endIdx);
    if (slice.length === 0) return;

    if (studioState.recordedUrl && studioVideo.src) {
      const startSec = slice[0].t || 0;
      const endSec = slice[slice.length - 1].t || studioState.durationSec;
      studioVideo.currentTime = startSec;
      try {
        await studioVideo.play();
      } catch {}

      const stepCheck = () => {
        if (studioVideo.paused || studioVideo.ended || studioVideo.currentTime >= endSec) {
          studioVideo.pause();
          return;
        }
        const cur = studioVideo.currentTime;
        const nearest = slice.reduce((best, f) =>
          Math.abs(f.t - cur) < Math.abs(best.t - cur) ? f : best
        );
        drawMultiHands(studioCtx, nearest.landmarks, nearest.handednesses, studioOverlay.width, studioOverlay.height);
        requestAnimationFrame(stepCheck);
      };
      requestAnimationFrame(stepCheck);
    } else {
      for (const f of slice) {
        drawMultiHands(studioCtx, f.landmarks, f.handednesses, studioOverlay.width, studioOverlay.height);
        await sleep(45);
      }
    }
  });

  /* ----------------------- Pelatihan Cepat One-Shot ---------------------- */

  customTrainForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    hideError();
    studioTrainSuccess.hidden = true;

    const label = customLabelInput.value.trim();
    if (!label) {
      showError("Nama kata wajib diisi", "Masukkan nama kata, dialek lokal, atau frasa yang ingin diajarkan.");
      customLabelInput.focus();
      return;
    }

    const stats = getActiveFrameCountInWindow();
    if (stats.active < 5) {
      showError(
        "Sampel tangan belum cukup",
        "Rekam atau unggah video dengan minimal 5 frame tangan terdeteksi pada segmen terpilih."
      );
      return;
    }

    const category = customCategorySelect.value;
    const handedness = customTrainForm.querySelector('input[name="customHandedness"]:checked')?.value || "two_hands";
    const sequence = studioState.capturedFrames.map((f) => f.features);

    trainCustomBtn.disabled = true;
    trainCustomBtn.textContent = "Mengekstrak & Melatih...";

    try {
      const res = await fetch("/api/custom/train", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          profile_id: studioState.activeProfileId,
          label,
          category,
          handedness,
          sequence,
          trim_start: Number(trimStartRange.value) / 100,
          trim_end: Number(trimEndRange.value) / 100,
          augment_count: 24,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Gagal melatih kosakata baru.");

      const sign = data.sign;
      // Simpan potongan frame terbersih ke cache profil lokal untuk kontribusi opsional
      const { startIdx, endIdx } = getActiveFrameCountInWindow();
      saveLocalSequenceCache(
        studioState.activeProfileId,
        sign.id,
        studioState.capturedFrames.slice(startIdx, endIdx).map((f) => f.features)
      );

      studioTrainSuccessTitle.textContent = `"${sign.label}" berhasil dilatih ke profil ${studioState.activeProfileId}`;
      studioTrainSuccessDesc.textContent =
        `${sign.active_frames} frame aktif -> ${sign.augmented_samples} variasi augmentasi sintetis ` +
        `(dimensi vektor ${sign.embedding_dim}) selesai dalam ${sign.training_time_ms} ms.`;
      studioTrainSuccess.hidden = false;

      await refreshProfiles();
      openVerificationFlow(sign);
    } catch (err) {
      showError("Pelatihan one-shot gagal", err.message);
    } finally {
      trainCustomBtn.disabled = false;
      trainCustomBtn.textContent = "Latih & Simpan Kata (1 Sampel)";
    }
  });

  /* ----------------------- Verifikasi Langsung 2-3x ---------------------- */

  function renderVerifySlots(count) {
    verifySlots.forEach((el, idx) => {
      const passed = idx < count;
      el.classList.toggle("is-pass", passed);
      el.textContent = passed ? `Uji ${idx + 1}: Cocok` : `Uji ${idx + 1}: Menunggu`;
    });
  }

  function openVerificationFlow(sign) {
    studioState.activeVerifySign = sign;
    studioState.verifyPasses = sign.verified_count || 0;
    verifyTargetTitle.textContent = `Praktikkan gerakan: ${sign.label}`;
    verifyScoreText.textContent = "Kemiripan: 0%";
    renderVerifySlots(studioState.verifyPasses);
    verifyHintText.textContent =
      studioState.verifyPasses >= 2
        ? "Gerakan sudah terverifikasi! Anda bisa langsung memakainya di Ruang Percakapan."
        : "Tekan Mulai Uji Praktik lalu lakukan gerakan 2 hingga 3 kali di depan kamera.";
    studioVerifyCard.hidden = false;
  }

  async function evaluateVerifyBuffer() {
    if (!studioState.activeVerifySign || studioState.verifyBuffer.length < 10) return;
    const seq = [...studioState.verifyBuffer];
    studioState.verifyBuffer = [];

    try {
      const res = await fetch("/api/custom/match", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          profile_id: studioState.activeProfileId,
          sequence: seq,
          target_sign_id: studioState.activeVerifySign.id,
          top_k: 1,
        }),
      });
      if (!res.ok) return;
      const data = await res.json();
      const confPct = Math.round((data.confidence || 0) * 100);
      verifyScoreText.textContent = `Kemiripan: ${confPct}%`;

      if (data.matched) {
        studioState.verifyPasses = Math.min(3, studioState.verifyPasses + 1);
        renderVerifySlots(studioState.verifyPasses);
        tts.speak(studioState.activeVerifySign.label);
        verifyHintText.textContent =
          studioState.verifyPasses >= 2
            ? `Bagus! Gerakan "${studioState.activeVerifySign.label}" cocok (${confPct}%) dan siap dipakai di Ruang Percakapan.`
            : `Cocok (${confPct}%). Ulangi sekali lagi untuk memastikan konsistensi.`;

        await fetch("/api/custom/verify", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            profile_id: studioState.activeProfileId,
            sign_id: studioState.activeVerifySign.id,
            verified_count: studioState.verifyPasses,
          }),
        });
        await refreshCustomSigns();
      } else {
        verifyHintText.textContent = `Kemiripan masih ${confPct}% (butuh >=72%). Ulangi gerakan lebih jelas di dalam bingkai.`;
      }
    } catch {
      // Abaikan gangguan jaringan sementara saat verifikasi.
    }
  }

  async function startVerification() {
    if (!studioState.activeVerifySign) return;
    hideError();
    stopVerification();

    try {
      const landmarker = await ensureLandmarker("VIDEO");
      await startCamera(studioVideo);
      videoStage.classList.add("is-mirrored");
      studioEmptyState.hidden = true;
      syncOverlaySize();

      studioState.isVerifying = true;
      studioState.verifyBuffer = [];
      studioState.verifyLastTime = -1;
      startVerifyBtn.hidden = true;
      stopVerifyBtn.hidden = false;
      verifyTriggerBtn.disabled = false;
      studioStatusText.textContent = `Mode uji langsung: "${studioState.activeVerifySign.label}"`;

      const verifyLoop = () => {
        if (!studioState.isVerifying) return;
        if (studioVideo.currentTime !== studioState.verifyLastTime && studioVideo.readyState >= 2) {
          studioState.verifyLastTime = studioVideo.currentTime;
          const result = landmarker.detectForVideo(studioVideo, performance.now());
          const multi = result.landmarks || [];
          const handed = result.handednesses || [];
          drawMultiHands(studioCtx, multi, handed, studioOverlay.width, studioOverlay.height);

          if (multi.length > 0) {
            studioState.verifyBuffer.push(extract126DFrame(multi, handed));
            if (studioState.verifyBuffer.length > 38) studioState.verifyBuffer.shift();
            studioFrameStats.textContent = `Uji: ${studioState.verifyBuffer.length} frame`;
          } else if (
            studioState.verifyBuffer.length >= 12 &&
            performance.now() > studioState.verifyCooldownUntil
          ) {
            studioState.verifyCooldownUntil = performance.now() + 1200;
            evaluateVerifyBuffer();
          }
        }
        studioState.verifyRaf = requestAnimationFrame(verifyLoop);
      };

      verifyLoop();
    } catch (err) {
      showError("Kamera verifikasi gagal dibuka", err.message);
    }
  }

  function stopVerification() {
    if (!studioState.isVerifying) return;
    studioState.isVerifying = false;
    if (studioState.verifyRaf) cancelAnimationFrame(studioState.verifyRaf);
    stopCamera(studioVideo);
    drawMultiHands(studioCtx, null, null, studioOverlay.width, studioOverlay.height);
    startVerifyBtn.hidden = false;
    stopVerifyBtn.hidden = true;
    verifyTriggerBtn.disabled = true;
    studioStatusText.textContent = "Uji langsung dihentikan";
  }

  startVerifyBtn.addEventListener("click", startVerification);
  stopVerifyBtn.addEventListener("click", stopVerification);
  verifyTriggerBtn.addEventListener("click", evaluateVerifyBuffer);

  /* ----------------------- Manajemen Kosakata & Kontribusi --------------- */

  async function refreshCustomSigns() {
    try {
      const res = await fetch(`/api/custom/signs?profile_id=${encodeURIComponent(studioState.activeProfileId)}`);
      if (!res.ok) throw new Error("HTTP " + res.status);
      const data = await res.json();
      studioState.signs = data.signs || [];
    } catch {
      studioState.signs = [];
    }

    customSignsCount.textContent = `${studioState.signs.length} kata kustom`;
    customSignsList.innerHTML = "";

    if (studioState.signs.length === 0) {
      customSignsEmpty.hidden = false;
      customSignsList.hidden = true;
      return;
    }

    customSignsEmpty.hidden = true;
    customSignsList.hidden = false;

    studioState.signs.forEach((sign) => {
      const card = document.createElement("article");
      card.className = "custom-sign-card";

      const handLabel = sign.handedness === "one_hand" ? "Satu tangan" : "Dua tangan";
      const verifyLabel = sign.verified_count >= 2 ? `Terverifikasi (${sign.verified_count}/3)` : `Belum diuji (${sign.verified_count}/3)`;

      card.innerHTML = `
        <div class="custom-sign-top">
          <div>
            <h4 class="custom-sign-title">${sign.label}</h4>
            <p class="custom-sign-meta">${sign.category} · ${handLabel}</p>
          </div>
          <span class="status-pill-quiet">${verifyLabel}</span>
        </div>
        <div class="custom-sign-actions">
          <button type="button" class="btn btn-quiet btn-sm" data-action="verify">Uji</button>
          <button type="button" class="btn btn-quiet btn-sm" data-action="speak">Lafalkan</button>
          <button type="button" class="btn btn-quiet btn-sm" data-action="contribute">Kirim Komunitas</button>
          <button type="button" class="btn btn-danger-text btn-sm" data-action="delete">Hapus</button>
        </div>
      `;

      card.querySelector('[data-action="verify"]').addEventListener("click", () => {
        openVerificationFlow(sign);
        studioVerifyCard.scrollIntoView({ behavior: "smooth", block: "nearest" });
      });

      card.querySelector('[data-action="speak"]').addEventListener("click", () => tts.speak(sign.label));

      card.querySelector('[data-action="contribute"]').addEventListener("click", () => {
        const cache = loadLocalSequenceCache();
        const cachedSeq = cache[studioState.activeProfileId]?.[sign.id];
        if (!cachedSeq || cachedSeq.length < 5) {
          showError(
            "Rekaman koordinat lokal tidak ditemukan",
            "Rekam atau unggah ulang kata ini pada sesi ini jika ingin menyumbangkannya ke dataset komunitas."
          );
          return;
        }
        studioState.pendingContribution = { sign, sequence: cachedSeq };
        contribSummaryText.textContent =
          `Anda akan mengirimkan koordinat sendi untuk kata "${sign.label}" (${sign.category}, ${cachedSeq.length} frame) dari profil "${studioState.activeProfileId}". Video tidak diunggah.`;
        contribConsentCheck.checked = false;
        contribErrorMsg.hidden = true;
        contributeModal.showModal();
      });

      card.querySelector('[data-action="delete"]').addEventListener("click", async () => {
        await fetch(
          `/api/custom/signs/${encodeURIComponent(sign.id)}?profile_id=${encodeURIComponent(studioState.activeProfileId)}`,
          { method: "DELETE" }
        );
        await refreshProfiles();
      });

      customSignsList.appendChild(card);
    });
  }

  async function refreshContribCount() {
    if (!communityContribCounter) return;
    try {
      const res = await fetch("/api/custom/contributions/count");
      if (!res.ok) return;
      const data = await res.json();
      communityContribCounter.textContent = `Sistem Komunikasi Inklusif BISINDO · Kontribusi komunitas tersimpan: ${data.total_contributions || 0} sampel`;
    } catch {}
  }

  closeContribBtn.addEventListener("click", () => contributeModal.close());
  cancelContribBtn.addEventListener("click", () => contributeModal.close());
  contributeModal.addEventListener("click", (e) => {
    if (e.target === contributeModal) contributeModal.close();
  });

  confirmContribBtn.addEventListener("click", async () => {
    contribErrorMsg.hidden = true;
    if (!contribConsentCheck.checked) {
      contribErrorMsg.textContent = "Centang kotak persetujuan terlebih dahulu.";
      contribErrorMsg.hidden = false;
      return;
    }
    if (!studioState.pendingContribution) return;

    const { sign, sequence } = studioState.pendingContribution;
    confirmContribBtn.disabled = true;
    try {
      const res = await fetch("/api/custom/contribute", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          profile_id: studioState.activeProfileId,
          label: sign.label,
          category: sign.category,
          handedness: sign.handedness,
          sequence,
          consent: true,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Gagal mengirim kontribusi.");

      contributeModal.close();
      studioTrainSuccessTitle.textContent = `Terima kasih atas kontribusi "${sign.label}"`;
      studioTrainSuccessDesc.textContent = `Tersimpan dengan ID ${data.contribution_id}. Total kontribusi komunitas: ${data.total_contributions} sampel.`;
      studioTrainSuccess.hidden = false;
      await refreshContribCount();
    } catch (err) {
      contribErrorMsg.textContent = err.message;
      contribErrorMsg.hidden = false;
    } finally {
      confirmContribBtn.disabled = false;
    }
  });

  // Inisialisasi awal Studio
  wordRecognizer.setProfileId(studioState.activeProfileId);
  refreshProfiles();
  refreshContribCount();

  return {
    getActiveProfileId: () => studioState.activeProfileId,
  };
}
