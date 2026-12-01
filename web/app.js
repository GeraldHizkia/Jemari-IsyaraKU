/**
 * Jemari-IsyaraKU: Orkestrator Komunikasi Dua Arah Inklusif
 * Mengintegrasikan:
 * 1. Mode Kosakata WL-BISINDO (32 Kata, Model Bi-LSTM)
 * 2. Mode Alfabet (26 Huruf A-Z Jemari)
 * 3. Mode Suara Teman Dengar (Speech-to-Text via Web Speech Recognition)
 * 4. Sintesis Suara Text-to-Speech (TTS) Bahasa Indonesia
 */

import { createHandLandmarker, startCamera, stopCamera, drawMultiHands } from "./hands.js";
import { AlphabetRecognizer } from "./alphabet.js";
import { WordRecognizerClient } from "./wordRecognition.js";
import { TextToSpeechManager } from "./tts.js";
import { initSolarFlare } from "./solarFlare.js";
import { initCustomStudio } from "./customStudio.js";

// Header & Navigasi
const siteHeader = document.getElementById("siteHeader");
const mobileMenuBtn = document.getElementById("mobileMenuBtn");
const mobileNavDrawer = document.getElementById("mobileNavDrawer");
const mobileGuideBtn = document.getElementById("mobileGuideBtn");

// Solar flare backdrop
const solarFlareCanvas = document.getElementById("solarFlareCanvas");
const motionToggleBtn = document.getElementById("motionToggleBtn");

// Kamera & Overlay
const video = document.getElementById("video");
const overlay = document.getElementById("overlay");
const ctx = overlay.getContext("2d");

const cameraEmptyState = document.getElementById("cameraEmptyState");
const cameraLoadingState = document.getElementById("cameraLoadingState");
const cameraLoadingTitle = document.getElementById("cameraLoadingTitle");
const cameraErrorBanner = document.getElementById("cameraErrorBanner");
const cameraErrorTitle = document.getElementById("cameraErrorTitle");
const cameraErrorDesc = document.getElementById("cameraErrorDesc");
const retryCameraBtn = document.getElementById("retryCameraBtn");

const startBtn = document.getElementById("startBtn");
const stopBtn = document.getElementById("stopBtn");
const captureWordBtn = document.getElementById("captureWordBtn");

// Tabs
const tabWord = document.getElementById("tabWord");
const tabAlphabet = document.getElementById("tabAlphabet");
const tabHearing = document.getElementById("tabHearing");
const modeTabs = [tabWord, tabAlphabet, tabHearing];

// Panels
const cameraCard = document.getElementById("cameraCard");
const hearingCard = document.getElementById("hearingCard");
const inputPanelTitle = document.getElementById("inputPanelTitle");
const inputPanelSub = document.getElementById("inputPanelSub");

// Mikrofon & STT
const micToggleBtn = document.getElementById("micToggleBtn");
const micBtnText = document.getElementById("micBtnText");
const sttStatus = document.getElementById("sttStatus");
const sttInterimText = document.getElementById("sttInterimText");
const sttErrorBanner = document.getElementById("sttErrorBanner");
const sttErrorTitle = document.getElementById("sttErrorTitle");
const sttErrorDesc = document.getElementById("sttErrorDesc");
const micLevelBar = document.getElementById("micLevelBar");

// Prediksi & Status
const detectionChip = document.getElementById("detectionChip");
const bufferChip = document.getElementById("bufferChip");
const predModeTitle = document.getElementById("predModeTitle");
const predSourceBadge = document.getElementById("predSourceBadge");
const currentPrediction = document.getElementById("currentPrediction");
const confidenceFill = document.getElementById("confidenceFill");
const confidenceText = document.getElementById("confidenceText");
const statusHint = document.getElementById("statusHint");

const topAlternatives = document.getElementById("topAlternatives");
const altChips = document.getElementById("altChips");

// Papan Percakapan
const outputBoardBody = document.getElementById("outputBoardBody");
const flipBoardBtn = document.getElementById("flipBoardBtn");
const fontScaleBtn = document.getElementById("fontScaleBtn");
const transcriptBox = document.getElementById("transcriptBox");
const undoClearBanner = document.getElementById("undoClearBanner");
const undoClearBtn = document.getElementById("undoClearBtn");
const speakBtn = document.getElementById("speakBtn");
const copyBtn = document.getElementById("copyBtn");
const spaceBtn = document.getElementById("spaceBtn");
const backspaceBtn = document.getElementById("backspaceBtn");
const clearBtn = document.getElementById("clearBtn");

// Status Backend & Dialog Panduan
const backendDot = document.getElementById("backendDot");
const backendStatus = document.getElementById("backendStatus");
const guideBtn = document.getElementById("guideBtn");
const heroGuideBtn = document.getElementById("heroGuideBtn");
const deepGuideBtn = document.getElementById("deepGuideBtn");
const footerGuideBtn = document.getElementById("footerGuideBtn");
const vocabModal = document.getElementById("vocabModal");
const closeVocabBtn = document.getElementById("closeVocabBtn");
const vocabSearchInput = document.getElementById("vocabSearchInput");
const vocabLoadingState = document.getElementById("vocabLoadingState");
const vocabEmptyState = document.getElementById("vocabEmptyState");
const vocabGrid = document.getElementById("vocabGrid");

const state = {
  mode: "word",
  running: false,
  landmarker: null,
  rafId: null,
  lastVideoTime: -1,
  transcript: "",
  lastClearedTranscript: "",
  vocabulary: [],
  alphabetRecognizer: new AlphabetRecognizer(),
  wordRecognizer: new WordRecognizerClient(""),
  tts: new TextToSpeechManager(),
  recognition: null,
  isListening: false,
  micAudioCtx: null,
  micStream: null,
  micMeterRaf: null,
};

/* ----------------------- Header & Mobile Drawer ----------------------- */

function updateHeaderScroll() {
  if (!siteHeader) return;
  siteHeader.classList.toggle("is-scrolled", window.scrollY > 12);
}

function setMobileDrawer(open) {
  if (!mobileMenuBtn || !mobileNavDrawer) return;
  mobileMenuBtn.setAttribute("aria-expanded", String(open));
  mobileNavDrawer.hidden = !open;
  if (!open && document.activeElement && mobileNavDrawer.contains(document.activeElement)) {
    mobileMenuBtn.focus();
  }
}

window.addEventListener("scroll", updateHeaderScroll, { passive: true });
updateHeaderScroll();

if (mobileMenuBtn) {
  mobileMenuBtn.addEventListener("click", () => {
    const isOpen = mobileMenuBtn.getAttribute("aria-expanded") === "true";
    setMobileDrawer(!isOpen);
  });
}

if (mobileNavDrawer) {
  mobileNavDrawer.querySelectorAll("a").forEach((link) => {
    link.addEventListener("click", () => setMobileDrawer(false));
  });
}

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && mobileNavDrawer && !mobileNavDrawer.hidden) {
    setMobileDrawer(false);
    mobileMenuBtn.focus();
  }
});

/* ----------------------- Error & State Helpers ------------------------ */

function showCameraError(title, desc) {
  cameraErrorTitle.textContent = title;
  cameraErrorDesc.textContent = desc;
  cameraErrorBanner.hidden = false;
}

function hideCameraError() {
  cameraErrorBanner.hidden = true;
}

function showSttError(title, desc) {
  sttErrorTitle.textContent = title;
  sttErrorDesc.textContent = desc;
  sttErrorBanner.hidden = false;
}

function hideSttError() {
  sttErrorBanner.hidden = true;
}

/* ----------------------- Inisialisasi Speech STT ---------------------- */

async function startMicLevelMeter() {
  if (!navigator.mediaDevices?.getUserMedia || !micLevelBar) return;
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true, video: false });
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return;

    const audioCtx = new AudioCtx();
    const analyser = audioCtx.createAnalyser();
    analyser.fftSize = 64;
    const source = audioCtx.createMediaStreamSource(stream);
    source.connect(analyser);

    state.micStream = stream;
    state.micAudioCtx = audioCtx;
    const data = new Uint8Array(analyser.frequencyBinCount);

    const updateMeter = () => {
      if (!state.isListening) return;
      analyser.getByteFrequencyData(data);
      let sum = 0;
      for (let i = 0; i < data.length; i++) sum += data[i];
      const avg = sum / data.length;
      const pct = Math.min(100, Math.round((avg / 140) * 100));
      micLevelBar.style.width = `${pct}%`;
      state.micMeterRaf = requestAnimationFrame(updateMeter);
    };
    updateMeter();
  } catch (err) {
    // Tetap lanjutkan Web Speech API walau visualisasi level gagal.
  }
}

function stopMicLevelMeter() {
  if (state.micMeterRaf) cancelAnimationFrame(state.micMeterRaf);
  state.micMeterRaf = null;
  if (state.micStream) {
    state.micStream.getTracks().forEach((t) => t.stop());
    state.micStream = null;
  }
  if (state.micAudioCtx) {
    state.micAudioCtx.close().catch(() => {});
    state.micAudioCtx = null;
  }
  if (micLevelBar) micLevelBar.style.width = "0%";
}

function initSpeechRecognition() {
  const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SpeechRecognition) {
    return;
  }

  const rec = new SpeechRecognition();
  rec.continuous = true;
  rec.interimResults = true;
  rec.lang = "id-ID";

  rec.onstart = () => {
    state.isListening = true;
    hideSttError();
    sttStatus.textContent = "Sedang mendengarkan";
    sttStatus.classList.add("is-recording");
    micBtnText.textContent = "Hentikan Mikrofon";
    micToggleBtn.classList.remove("btn-primary");
    micToggleBtn.classList.add("btn-danger-active");
    startMicLevelMeter();
  };

  rec.onresult = (event) => {
    let interim = "";
    let final = "";

    for (let i = event.resultIndex; i < event.results.length; ++i) {
      if (event.results[i].isFinal) {
        final += event.results[i][0].transcript;
      } else {
        interim += event.results[i][0].transcript;
      }
    }

    if (interim) {
      sttInterimText.textContent = interim;
    }

    if (final) {
      appendTranscript(`[Suara]: "${final.trim()}"`, true);
      sttInterimText.textContent = "Menunggu ucapan masuk...";
    }
  };

  rec.onerror = (e) => {
    console.warn("STT Error:", e.error);
    if (e.error === "not-allowed" || e.error === "service-not-allowed") {
      showSttError(
        "Akses mikrofon ditolak",
        "Izinkan mikrofon pada bilah alamat browser agar ucapan dapat diubah menjadi teks."
      );
    } else if (e.error !== "no-speech" && e.error !== "aborted") {
      showSttError(
        "Mikrofon mengalami gangguan",
        `Browser melaporkan kendala (${e.error}). Periksa perangkat mikrofon Anda lalu coba lagi.`
      );
    }
    stopListening();
  };

  rec.onend = () => {
    if (state.isListening && state.mode === "hearing") {
      try {
        rec.start();
      } catch (err) {
        stopListening();
      }
    } else {
      stopListening();
    }
  };

  state.recognition = rec;
}

function startListening() {
  if (!state.recognition) {
    showSttError(
      "Browser belum mendukung Speech Recognition",
      "Gunakan Google Chrome atau Microsoft Edge untuk mengubah suara ke teks secara langsung."
    );
    return;
  }
  hideSttError();
  try {
    state.recognition.start();
  } catch (err) {
    showSttError("Gagal memulai mikrofon", err.message || "Coba muat ulang halaman.");
  }
}

function stopListening() {
  state.isListening = false;
  if (state.recognition) {
    try {
      state.recognition.stop();
    } catch (err) {}
  }
  stopMicLevelMeter();
  sttStatus.textContent = "Siap merekam";
  sttStatus.classList.remove("is-recording");
  micBtnText.textContent = "Mulai Mendengarkan";
  micToggleBtn.classList.remove("btn-danger-active");
  micToggleBtn.classList.add("btn-primary");
}

micToggleBtn.addEventListener("click", () => {
  if (state.isListening) {
    stopListening();
  } else {
    startListening();
  }
});

/* ---------------------------- Inisialisasi ---------------------------- */

async function checkBackendHealth() {
  try {
    const res = await fetch("/api/health");
    if (res.ok) {
      const data = await res.json();
      const count = data.word_classes_count || 32;
      backendDot.classList.remove("offline");
      backendDot.classList.add("online");
      backendStatus.textContent = `Layanan siap · ${count} kata`;
    } else {
      throw new Error("HTTP " + res.status);
    }
  } catch (e) {
    backendDot.classList.remove("online");
    backendDot.classList.add("offline");
    backendStatus.textContent = "Mode lokal (A-Z & Suara)";
  }
}

function renderVocabularyGrid(filterText = "") {
  const q = filterText.trim().toLowerCase();
  const filtered = state.vocabulary.filter((w) => {
    const label = (w.display || w.gloss || "").toLowerCase();
    const cat = (w.category || "").toLowerCase();
    return label.includes(q) || cat.includes(q);
  });

  vocabGrid.innerHTML = "";
  vocabLoadingState.hidden = true;

  if (filtered.length === 0) {
    vocabGrid.hidden = true;
    vocabEmptyState.hidden = false;
    return;
  }

  vocabEmptyState.hidden = true;
  vocabGrid.hidden = false;

  filtered.forEach((w) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "vocab-tag";
    const wordText = w.display || w.gloss;
    const catText = w.category || "Kosakata";
    btn.setAttribute("aria-label", `Dengarkan pelafalan ${wordText}, kategori ${catText}`);

    const nameSpan = document.createElement("span");
    nameSpan.className = "vocab-tag-name";
    nameSpan.textContent = wordText;

    const catSpan = document.createElement("span");
    catSpan.className = "vocab-tag-cat";
    catSpan.textContent = catText;

    btn.appendChild(nameSpan);
    btn.appendChild(catSpan);
    btn.addEventListener("click", () => state.tts.speak(wordText));
    vocabGrid.appendChild(btn);
  });
}

async function initVocabularyModal() {
  vocabLoadingState.hidden = false;
  vocabEmptyState.hidden = true;
  vocabGrid.hidden = true;

  const words = await state.wordRecognizer.loadVocabulary();
  state.vocabulary = words || [];

  if (state.vocabulary.length === 0) {
    vocabLoadingState.textContent = "Daftar kosakata tidak dapat dimuat dari server maupun berkas lokal.";
    return;
  }

  renderVocabularyGrid(vocabSearchInput ? vocabSearchInput.value : "");
}

/* -------------------------- Pergantian Mode --------------------------- */

function setMode(newMode) {
  state.mode = newMode;
  modeTabs.forEach((tab) => {
    tab.classList.remove("active");
    tab.setAttribute("aria-selected", "false");
    tab.setAttribute("tabindex", "-1");
  });

  if (newMode === "word") {
    tabWord.classList.add("active");
    tabWord.setAttribute("aria-selected", "true");
    tabWord.setAttribute("tabindex", "0");
    cameraCard.hidden = false;
    cameraCard.setAttribute("aria-labelledby", "tabWord");
    hearingCard.hidden = true;

    inputPanelTitle.textContent = "Kamera Kosakata BISINDO";
    inputPanelSub.textContent = "Pelacakan MediaPipe lokal, inferensi 32 kata & kosakata profil";
    predModeTitle.textContent = "Kosakata terdeteksi";
    if (predSourceBadge) predSourceBadge.hidden = true;
    bufferChip.hidden = false;
    captureWordBtn.hidden = false;
    statusHint.textContent = `Mode Kosakata · 32 Kata + Profil (${state.wordRecognizer.profileId})`;

    state.alphabetRecognizer.reset();
    stopListening();
  } else if (newMode === "alphabet") {
    tabAlphabet.classList.add("active");
    tabAlphabet.setAttribute("aria-selected", "true");
    tabAlphabet.setAttribute("tabindex", "0");
    cameraCard.hidden = false;
    cameraCard.setAttribute("aria-labelledby", "tabAlphabet");
    hearingCard.hidden = true;

    inputPanelTitle.textContent = "Kamera Eja Alfabet (A–Z)";
    inputPanelSub.textContent = "Bentuk huruf dengan satu tangan secara jelas";
    predModeTitle.textContent = "Huruf terdeteksi";
    bufferChip.hidden = true;
    captureWordBtn.hidden = true;
    statusHint.textContent = "Mode Alfabet · 26 Abjad A–Z";

    state.wordRecognizer.resetBuffer();
    topAlternatives.hidden = true;
    stopListening();
  } else if (newMode === "hearing") {
    tabHearing.classList.add("active");
    tabHearing.setAttribute("aria-selected", "true");
    tabHearing.setAttribute("tabindex", "0");
    cameraCard.hidden = true;
    hearingCard.hidden = false;
    statusHint.textContent = "Mode Teman Dengar · Suara ke Teks";
    if (state.running) stop();
  }

  currentPrediction.textContent = "-";
  confidenceFill.style.width = "0%";
  confidenceText.textContent = "Keyakinan: 0%";
}

modeTabs.forEach((tab, index) => {
  tab.addEventListener("click", () => {
    if (tab === tabWord) setMode("word");
    else if (tab === tabAlphabet) setMode("alphabet");
    else setMode("hearing");
  });

  tab.addEventListener("keydown", (e) => {
    let targetIndex = null;
    if (e.key === "ArrowRight") targetIndex = (index + 1) % modeTabs.length;
    else if (e.key === "ArrowLeft") targetIndex = (index - 1 + modeTabs.length) % modeTabs.length;
    else if (e.key === "Home") targetIndex = 0;
    else if (e.key === "End") targetIndex = modeTabs.length - 1;

    if (targetIndex !== null) {
      e.preventDefault();
      modeTabs[targetIndex].focus();
      modeTabs[targetIndex].click();
    }
  });
});

/* ------------------------- Alur Kamera & Loop ------------------------- */

function resizeOverlay() {
  overlay.width = video.videoWidth || 640;
  overlay.height = video.videoHeight || 480;
}

async function start() {
  hideCameraError();
  startBtn.disabled = true;
  cameraEmptyState.hidden = true;
  cameraLoadingTitle.textContent = "Menyiapkan pelacak tangan MediaPipe...";
  cameraLoadingState.hidden = false;
  detectionChip.textContent = "Menyiapkan model...";
  statusHint.textContent = "Memuat model pengenalan...";

  try {
    if (!state.landmarker) {
      state.landmarker = await createHandLandmarker(2);
    }
    cameraLoadingTitle.textContent = "Memuat model alfabet & izin kamera...";
    await state.alphabetRecognizer.load();
    await startCamera(video);
    resizeOverlay();

    cameraLoadingState.hidden = true;
    state.running = true;
    stopBtn.disabled = false;
    detectionChip.textContent = "Kamera aktif";
    statusHint.textContent = "Siap mendeteksi isyarat";
    loop();
  } catch (err) {
    console.error("Gagal menyalakan kamera:", err);
    cameraLoadingState.hidden = true;
    cameraEmptyState.hidden = false;
    startBtn.disabled = false;
    detectionChip.textContent = "Gagal memulai kamera";
    showCameraError(
      "Kamera tidak dapat dijalankan",
      `${err.message}. Pastikan izin kamera diaktifkan pada browser.`
    );
  }
}

function stop() {
  state.running = false;
  if (state.rafId) cancelAnimationFrame(state.rafId);
  stopCamera(video);
  drawMultiHands(ctx, null, null, overlay.width, overlay.height);

  cameraLoadingState.hidden = true;
  cameraEmptyState.hidden = false;
  startBtn.disabled = false;
  stopBtn.disabled = true;
  detectionChip.textContent = "Kamera dihentikan";
  statusHint.textContent = "Siap";
  currentPrediction.textContent = "-";
  confidenceFill.style.width = "0%";
  confidenceText.textContent = "Keyakinan: 0%";
  topAlternatives.hidden = true;
}

function loop() {
  if (!state.running) return;

  if (video.currentTime !== state.lastVideoTime && video.readyState >= 2) {
    state.lastVideoTime = video.currentTime;
    const timestamp = performance.now();
    const result = state.landmarker.detectForVideo(video, timestamp);

    const multiLandmarks = result.landmarks || [];
    const handednesses = result.handednesses || [];

    drawMultiHands(ctx, multiLandmarks, handednesses, overlay.width, overlay.height);

    if (multiLandmarks.length > 0) {
      detectionChip.textContent = `Terdeteksi ${multiLandmarks.length} tangan`;
      handleFrame(multiLandmarks, handednesses);
    } else {
      detectionChip.textContent = "Arahkan tangan ke kamera";
      if (state.mode === "word") {
        checkAutoWordTrigger();
      }
    }
  }

  state.rafId = requestAnimationFrame(loop);
}

function handleFrame(multiLandmarks, handednesses) {
  if (state.mode === "alphabet") {
    const res = state.alphabetRecognizer.predict(multiLandmarks[0]);
    if (res && res.current) {
      currentPrediction.textContent = res.current.label;
      const confPct = Math.round(res.current.confidence * 100);
      confidenceFill.style.width = `${confPct}%`;
      confidenceText.textContent = `Keyakinan: ${confPct}%`;
    }
    if (res && res.stable) {
      appendTranscript(res.stable.label, false);
    }
  } else if (state.mode === "word") {
    state.wordRecognizer.pushFrame(multiLandmarks, handednesses);
    const bufLen = state.wordRecognizer.buffer.length;
    bufferChip.textContent = `${bufLen} frame`;
  }
}

async function checkAutoWordTrigger() {
  const predPromise = state.wordRecognizer.pushFrame([], []);
  if (predPromise) {
    statusHint.textContent = "Menganalisis gerakan kata...";
    const res = await predPromise;
    if (res && res.label) {
      onWordRecognized(res);
    }
  }
}

async function onWordRecognized(res) {
  currentPrediction.textContent = res.label;
  if (predSourceBadge) {
    if (res.source === "custom") {
      predSourceBadge.textContent = `Kustom: ${state.wordRecognizer.profileId}`;
      predSourceBadge.hidden = false;
    } else {
      predSourceBadge.hidden = true;
    }
  }
  const confPct = Math.round(res.confidence * 100);
  confidenceFill.style.width = `${confPct}%`;
  confidenceText.textContent = `Keyakinan: ${confPct}%`;
  statusHint.textContent = `Kata terdeteksi: ${res.label} (${confPct}%)`;

  if (res.top_k && res.top_k.length > 1) {
    altChips.innerHTML = "";
    res.top_k.forEach((alt) => {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "alt-chip";
      chip.textContent = `${alt.display} (${Math.round(alt.confidence * 100)}%)`;
      chip.addEventListener("click", () => {
        appendTranscript(alt.display, true);
        state.tts.speak(alt.display);
      });
      altChips.appendChild(chip);
    });
    topAlternatives.hidden = false;
  }

  appendTranscript(res.label, true);
  state.tts.speak(res.label);
}

captureWordBtn.addEventListener("click", async () => {
  if (state.mode !== "word") return;
  hideCameraError();
  statusHint.textContent = "Mengevaluasi buffer isyarat...";
  try {
    const res = await state.wordRecognizer.triggerManualPrediction();
    if (res && res.label) {
      onWordRecognized(res);
    } else {
      showCameraError(
        "Server kata belum merespons",
        "Pastikan backend FastAPI aktif jika memakai Mode Kosakata, atau gunakan Mode Alfabet A–Z."
      );
    }
  } catch (err) {
    showCameraError("Buffer gerakan belum cukup", err.message);
  }
});

retryCameraBtn.addEventListener("click", start);

/* ----------------------- Manajemen Transkrip -------------------------- */

function appendTranscript(text, isWord = true) {
  undoClearBanner.hidden = true;
  if (isWord) {
    if (state.transcript.length > 0 && !state.transcript.endsWith(" ")) {
      state.transcript += " ";
    }
    state.transcript += text + " ";
  } else {
    state.transcript += text;
  }
  renderTranscript();
}

function renderTranscript() {
  if (!state.transcript.trim()) {
    transcriptBox.innerHTML = `
      <span class="transcript-placeholder">
        Kata dari gerakan isyarat atau ucapan suara akan tampil di sini dalam ukuran yang mudah dibaca.
      </span>`;
  } else {
    transcriptBox.textContent = state.transcript;
    transcriptBox.scrollTop = transcriptBox.scrollHeight;
  }
}

spaceBtn.addEventListener("click", () => {
  state.transcript += " ";
  renderTranscript();
});

backspaceBtn.addEventListener("click", () => {
  if (state.transcript.length > 0) {
    state.transcript = state.transcript.trimEnd().slice(0, -1);
    renderTranscript();
  }
});

clearBtn.addEventListener("click", () => {
  if (!state.transcript.trim()) return;
  state.lastClearedTranscript = state.transcript;
  state.transcript = "";
  renderTranscript();
  undoClearBanner.hidden = false;
});

undoClearBtn.addEventListener("click", () => {
  if (state.lastClearedTranscript) {
    state.transcript = state.lastClearedTranscript;
    state.lastClearedTranscript = "";
    renderTranscript();
  }
  undoClearBanner.hidden = true;
});

copyBtn.addEventListener("click", () => {
  if (!state.transcript.trim()) return;
  navigator.clipboard.writeText(state.transcript.trim()).then(() => {
    const orig = copyBtn.textContent;
    copyBtn.textContent = "Tersalin";
    setTimeout(() => {
      copyBtn.textContent = orig;
    }, 1500);
  });
});

speakBtn.addEventListener("click", () => {
  state.tts.speak(state.transcript);
});

flipBoardBtn.addEventListener("click", () => {
  const flipped = outputBoardBody.classList.toggle("is-flipped");
  flipBoardBtn.setAttribute("aria-pressed", String(flipped));
});

fontScaleBtn.addEventListener("click", () => {
  const enlarged = transcriptBox.classList.toggle("is-large-text");
  fontScaleBtn.setAttribute("aria-pressed", String(enlarged));
  const label = fontScaleBtn.querySelector("[data-scale-label]");
  if (label) label.textContent = enlarged ? "Teks Normal" : "Teks Besar";
});

/* ----------------------- Dialog Panduan Kosakata ---------------------- */

function openVocabDialog() {
  setMobileDrawer(false);
  if (typeof vocabModal.showModal === "function") {
    vocabModal.showModal();
  } else {
    vocabModal.setAttribute("open", "");
  }
  if (vocabSearchInput) vocabSearchInput.focus();
}

function closeVocabDialog() {
  if (typeof vocabModal.close === "function") {
    vocabModal.close();
  } else {
    vocabModal.removeAttribute("open");
  }
}

[guideBtn, heroGuideBtn, deepGuideBtn, footerGuideBtn, mobileGuideBtn].forEach((btn) => {
  if (btn) btn.addEventListener("click", openVocabDialog);
});

if (closeVocabBtn) {
  closeVocabBtn.addEventListener("click", closeVocabDialog);
}

vocabModal.addEventListener("click", (e) => {
  if (e.target === vocabModal) closeVocabDialog();
});

if (vocabSearchInput) {
  vocabSearchInput.addEventListener("input", (e) => {
    renderVocabularyGrid(e.target.value);
  });
}

startBtn.addEventListener("click", start);
stopBtn.addEventListener("click", stop);

// Inisialisasi awal
initSolarFlare(solarFlareCanvas, motionToggleBtn);
initCustomStudio({
  getSharedLandmarker: () => state.landmarker,
  setSharedLandmarker: (lm) => {
    state.landmarker = lm;
  },
  wordRecognizer: state.wordRecognizer,
  tts: state.tts,
  onProfileChanged: (profileId) => {
    if (state.mode === "word") {
      statusHint.textContent = `Mode Kosakata · 32 Kata + Profil (${profileId})`;
    }
  },
});
checkBackendHealth();
initVocabularyModal();
initSpeechRecognition();
setMode("word");
