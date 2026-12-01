# Design System & Redesign Blueprint: Jemari IsyaraKu

> Dokumen arah desain (`design.md`) untuk merombak antarmuka **Jemari-IsyaraKU** dari tampilan dashboard gelap generik menjadi ruang komunikasi dua arah BISINDO yang hangat, bermartabat, dan berkarakter editorial.

**Design Read:**
`Reading this as: humanitarian two-way BISINDO sign-language communication workspace and landing experience for Teman Tuli and Teman Dengar in Indonesia, in a warm editorial-humanist style (withmestra.com structural craft + Solar flare sunrise palette), dial ENERGY 2 / RHYTHM 2 / MOTION 2.`

**Rujukan & Fakta Terverifikasi Proyek:**
1. **Audit Desain Lama:** Antarmuka `web/index.html` & `web/style.css` sebelumnya (`Mode Kosakata WL-BISINDO`, `Mode Eja Alfabet A-Z`, `Mode Suara Teman Dengar`).
2. **Referensi Gaya Visual:** `https://withmestra.com/` (kertas hangat `#f5f6f1`, garis pemisah tipis `1px`, tipografi serif-sans-mono editorial, pita kontras gelap berlapik hangat, dan keteraturan teknis yang tetap manusiawi).
3. **Palet & Latar Animasi:** Preset flow `Solar flare` (`#FFF6DE`, `#FFC24B`, `#F4664D`, `#8A2E5E`, tinta `#2A2622`, speed `28`, noise `6`).
4. **Data & Arsitektur Nyata (dari `docs/eval_summary.json`, `models/word/model_meta.json`, `backend/app.py`, `web/hands.js`, `web/alphabet.js`):**
   - Model kata WL-BISINDO: Bi-LSTM (`best_model.pt`, `32` kelas, input `30 x 126`), akurasi uji terukur `99.38%` pada `480` sampel uji (`best_val_accuracy: 99.375` pada dataset `WL-BISINDO Real (1600 samples)`).
   - Model abjad A-Z: MLP client-side (`models/alphabet/model.json`) dijalankan penuh di browser tanpa mengirim video ke server.
   - Pelacakan tangan: MediaPipe `HandLandmarker` (`numHands: 2`) berjalan lokal di browser; untuk mode kata hanya vektor landmark `126D` yang dikirim ke `/api/predict/word`, bukan rekaman video wajah.

---

## 1. Diagnosis Masalah Desain Lama (Audit AI Slop)

| Masalah pada Desain Lama | Mengapa Terasa Seperti AI Slop & Mengganggu Pengguna | Keputusan Perombakan |
|---|---|---|
| **Latar navy gelap generik (`#0f172a` / `#1e293b`)** | Dipakai tanpa alasan identitas merek (R-21). Nuansa "tech dashboard" terasa dingin untuk percakapan antarmanusia. | Ganti ke kanvas kertas hangat (`#FFFBF2`) agar terasa seperti ruang duduk yang ramah dan mudah dibaca di ruangan terang (klinik, loket, kelas). |
| **Tab aktif biru-ungu menyala + tombol warna-warni (`▶`, `■`, `⚡`, `🔊`)** | Mengumpulkan neon glow (R-13), gradient biru-ungu default (R-01), dan emoji dekoratif di setiap tombol dan judul (R-04). | Hapus semua emoji dari elemen UI. Pakai ikon garis SVG kustom berketebalan seragam `1.5px`. Batasi aksen utama hanya pada aksi inti. |
| **Badge mengambang & klaim `Model Akurasi 99.38%` di header** | Menumpuk pill badge (`Menunggu Kamera...`, `Buffer: 0 frame`) dan menaruh metrik uji di bar atas secara permanen (R-09). | Tampilkan hanya status operasional nyata di header (`Layanan siap · 32 kata`). Angka terverifikasi (`99,38% pada 480 sampel uji`) diletakkan pada pita informasi model beserta konteksnya (C-5). |
| **Kotak putus-putus ungu untuk mikrofon & kartu simetris 50/50** | Meminjam pola "dropzone unggah berkas" untuk tombol bicara, serta memberi bobot sama antara input teknis dan teks percakapan (R-05, R-14). | Terapkan komposisi asimetris `5fr / 7fr` (seperti `.s-split` di `withmestra.com`): panel input ringkas, sedangkan **Papan Percakapan** dominan dengan huruf besar. |
| **Pemakaian `alert()` & ketiadaan mode hadap-hadapan** | Kesalahan kamera atau STT memakai `alert()` browser dan tidak ada mode membaca dari seberang meja. | Ganti seluruh `alert()` dengan banner galat/status inline yang ramah (R-27) serta tambahkan **Putar 180° (Hadap Lawan)** dan **Teks Besar**. |

---

## 2. Identitas, Jiwa Produk & Prinsip dari `withmestra.com`

1. **Kertas Hangat sebagai Meja Bersama (`Paper-First Warmth`):** Dasar `#FFFBF2` (turunan terang `ROSE RICE #FFF6DE`) dengan tinta espresso hangat `#2A2622` agar kontras tinggi tanpa silau hitam pekat.
2. **Ketegasan Garis Tipis (`Hairlines Over Floating Shadows`):** Kartu memakai `1px solid #E5DCC7`. Bayangan lembut hanya muncul pada bilah navigasi melayang saat digulir dan Papan Percakapan utama (R-12).
3. **Kejujuran Teknis yang Tenang (`Quiet Telemetry`):** Mode, jumlah frame buffer, dan keyakinan model memakai `JetBrains Mono` tabular berukuran kecil dan tenang di dalam panel, tanpa pill mengilap.
4. **Motif Identitas (`Identity Motif`):** Garis bawah lengkung tipis `Sappan Rose #FFC24B` pada kata kunci tajuk utama (terinspirasi `.s-swash` Mestra) dan satu pita gelap **Deep Mulberry (`#2D1121`)** untuk konteks kemanusiaan & transparansi teknis.

---

## 3. Sistem Warna & Verifikasi Kontras WCAG AA (R-25, R-29)

Palet aktif dibatasi pada **3 warna inti** dari stop `Solar flare` + **1 aksen terarah**, ditambah netral kertas hangat dan indikator status semantik.

### A. Token Warna Inti

| Peran Token | Nama Warna | Kode Hex | Alasan Penggunaan (R-31) |
|---|---|---|---|
| `--bg-paper` | Warm Rice Paper | `#FFFBF2` | Kanvas utama menyerupai kertas hangat, mengurangi silau saat membaca cepat. |
| `--bg-card` | Pure Warm Card | `#FFFFFF` | Permukaan panel Papan Percakapan agar teks hasil terjemahan berkontras maksimal. |
| `--bg-sunk` | Muted Rose Rice | `#F4ECD8` | Permukaan sekunder (wadah tab non-aktif, area bantu) tanpa batas berat. |
| `--bg-tint` | **Solar Rose Rice** (Inti 1) | `#FFF6DE` | Stop pertama `Solar flare`, memberi kehangatan fajar pada header blok atau sorotan lembut. |
| `--brand-primary` | **Inked Violet** (Inti 2) | `#8A2E5E` | Stop keempat `Solar flare` (mulberry matang). Bermartabat, hangat, jauh dari biru-ungu AI generik. |
| `--brand-deep` | Deep Mulberry Band | `#2D1121` | Turunan gelap `#8A2E5E` untuk pita cerita kemanusiaan (padanan `.s-deep` Mestra). |
| `--signal-warm` | **Wild Plum / Dark Coral** (Inti 3) | `#F4664D` (grafis) / `#B93822` (teks & stop) | Stop ketiga `Solar flare` untuk status merekam/berhenti; `#B93822` menjaga kontras AA di atas kertas terang. |
| `--accent-key` | **Sappan Rose** (Aksen Tunggal) | `#FFC24B` | Stop kedua `Solar flare`. Dipakai hemat hanya untuk tombol aksi pada pita gelap dan aksen garis bawah editorial. |
| `--ink-primary` | Espresso Ink | `#2A2622` | Tinta utama dari JSON `Solar flare` untuk seluruh judul dan teks percakapan. |
| `--ink-secondary` | Warm Umber | `#4E463F` | Teks deskripsi dan panduan penggunaan. |
| `--ink-muted` | Clay Muted | `#635A52` | Label teknis, pintasan keyboard, dan metadata sekunder. |
| `--line-hairline` | Oat Hairline | `#E5DCC7` | Garis pemisah antarbagian dan batas kartu `1px`. |
| `--line-control` | Stone Edge | `#8C8275` | Garis tepi tombol sekunder agar memenuhi kontras non-teks `>= 3:1`. |
| `--status-ok` | Forest Ready | `#1F6B45` (tint `#E8F3EC`) | Penanda status backend/kamera aktif, selaras dengan standar kontras `withmestra.com`. |
| `--status-warn` | Ochre Caution | `#7A5200` (tint `#FFF4D6`) | Peringatan status memuat atau perhatian ringan. |

### B. Matriks Kontras Terukur (Diuji dengan `contrast-check.py`, R-25)

| Pasangan (Teks di atas Latar) | Rasio Terukur | Teks Normal (`4.5:1`) | Teks Besar (`3.0:1`) |
|---|---|---|---|
| `#2A2622` di atas `#FFFBF2` (Ink on Paper) | **14.54 : 1** | PASS | PASS |
| `#2A2622` di atas `#FFFFFF` (Ink on Card) | **15.01 : 1** | PASS | PASS |
| `#2A2622` di atas `#FFF6DE` (Ink on Rose Rice) | **13.93 : 1** | PASS | PASS |
| `#2A2622` di atas `#FFC24B` (Ink on Sappan Rose CTA) | **9.34 : 1** | PASS | PASS |
| `#4E463F` di atas `#FFFBF2` (Secondary on Paper) | **8.95 : 1** | PASS | PASS |
| `#635A52` di atas `#FFFBF2` (Muted on Paper) | **6.53 : 1** | PASS | PASS |
| `#8A2E5E` di atas `#FFFFFF` (Inked Violet on Card) | **7.98 : 1** | PASS | PASS |
| `#FFFFFF` di atas `#8A2E5E` (White on Inked Violet CTA) | **7.98 : 1** | PASS | PASS |
| `#FFF6DE` di atas `#2D1121` (Rose Rice on Deep Mulberry) | **16.06 : 1** | PASS | PASS |
| `#FFC24B` di atas `#2D1121` (Sappan Rose on Deep Mulberry) | **10.77 : 1** | PASS | PASS |
| `#F4664D` di atas `#2D1121` (Wild Plum on Deep Mulberry) | **5.65 : 1** | PASS | PASS |
| `#B93822` di atas `#FDECE8` (Dark Coral on Coral Tint) | **5.02 : 1** | PASS | PASS |
| `#FFFFFF` di atas `#B93822` (White on Stop/Rec Button) | **5.75 : 1** | PASS | PASS |
| `#1F6B45` di atas `#E8F3EC` (Forest Ready on Mint Tint) | **5.69 : 1** | PASS | PASS |
| `#7A5200` di atas `#FFF4D6` (Ochre Warn on Amber Tint) | **6.32 : 1** | PASS | PASS |
| `#8C8275` di atas `#FFFBF2` (Control Border non-text) | **3.65 : 1** | N/A | PASS (`>= 3.0`) |

---

## 4. Integrasi Animasi Latar `Solar flare` (R-19, R-25, R-39)

1. **Pelat Pembuka Editorial (`Opening Horizon Plate`):** Kanvas `<canvas id="solarFlareCanvas">` menjalankan shader/flow 4-stop (`#FFF6DE`, `#FFC24B`, `#F4664D`, `#8A2E5E`) dengan noise halus (`6`) dan gerak lambat (`speed: 28`) sebagai bingkai pembuka membulat (`border-radius: 22px`), bukan latar belakang seluruh papan baca.
2. **Zona Aman Kontras (R-25):** Teks pembuka dan tombol CTA duduk di atas kartu kertas padat `#FFFBF2` (`border: 1px solid #E5DCC7`) di dalam pelat tersebut sehingga rasio kontras tetap `14.54:1` pada setiap titik animasi.
3. **Kendali Gerak & `prefers-reduced-motion` (R-39):** Saat `prefers-reduced-motion: reduce` aktif, kanvas menggambar satu frame tenang tanpa loop. Karena gerak berlangsung >5 detik, tersedia tombol langsung **"Jeda latar"** / **"Putar latar"** (`aria-pressed`) pada pelat pembuka.

---

## 5. Sistem Tipografi

| Peran | Jenis Huruf | Pengaturan | Ukuran Fluida (`clamp`) | Alasan (R-06, R-31) |
|---|---|---|---|---|
| **Display & Tajuk** | `Instrument Serif` (fallback `Georgia`, serif) | Regular `400` & Italic `400`; `line-height: 1.06`; `letter-spacing: -0.02em` | H1: `clamp(2.125rem, 4.2vw, 3.6rem)` / H2: `clamp(1.625rem, 3vw, 2.3rem)` | Mengikuti JSON `Solar flare`, memberi nuansa editorial yang manusiawi dan hangat. |
| **UI & Salinan Baca** | `Plus Jakarta Sans` (fallback `Inter`, system sans) | `400`, `500`, `600`; `line-height: 1.55` | Body: `1rem`, Lede: `1.0625rem`, Nav: `0.875rem` | Huruf humanis rancangan desainer Indonesia, nyaman dibaca cepat pada layar ponsel maupun desktop. |
| **Papan Percakapan** | `Plus Jakarta Sans` `600` | `line-height: 1.35`, `#2A2622` di `#FFFFFF` | Normal: `clamp(1.375rem, 2.2vw, 2rem)`; Besar: `clamp(1.75rem, 3vw, 2.65rem)` | Memastikan Teman Tuli dan Teman Dengar bisa membaca dari seberang meja tanpa kesulitan. |
| **Metadata Teknis** | `JetBrains Mono` | `500`, `tabular-nums` | `0.75rem` | Hanya untuk penanda langkah, buffer frame, dan skor keyakinan; dilarang untuk judul. |

---

## 6. Arsitektur Halaman, State & Responsivitas

1. **Header (`<header>`):** Wordmark editorial `Jemari IsyaraKu` (aksen serif miring tipis pada `IsyaraKu`), 3 tautan nyata (`Ruang Percakapan`, `Panduan 32 Gerakan`, `Tentang Model`), indikator status backend nyata tanpa denyut hiasan, serta tombol `Menu` berlabel di layar sempit (`< 768px`).
2. **Pelat Pembuka (`Opening Plate`):** Judul *"Bahasa isyarat dan suara bertemu di satu meja yang sama."*, satu kalimat penjelasan, satu tombol CTA `Mulai Percakapan`, satu tautan `Lihat 32 Kosakata BISINDO ->`, dan tombol `Jeda latar`. Tanpa eyebrow badge (R-09).
3. **Ruang Percakapan (`5fr / 7fr`):**
   - Tab ARIA (`Kosakata BISINDO (32 Kata)`, `Eja Alfabet (A-Z)`, `Suara Teman Dengar`) dengan dukungan tombol panah keyboard.
   - Panel kiri (`5fr`): kamera `4:3` (`#221D1A`) dengan panduan posisi tangan saat idle, status loading spesifik, banner galat inline dengan tombol coba lagi (R-27), pembacaan sementara dengan dot-grid halus `14px` tunggal, dan alternatif kata top-3 sebagai tombol `<button>` asli. Pada mode suara, kartu kertas tenang dengan indikator amplitudo nyata.
   - Panel kanan (`7fr`): **Papan Percakapan** dominan dengan kontrol **`Putar 180°`** (`aria-pressed`), **`Teks Besar`** (`aria-pressed`), **`Bacakan Suara`**, `Salin`, `Spasi`, `Hapus`, dan `Bersihkan` (dengan opsi urungkan sementara agar tidak hilang tak sengaja).
4. **Pita Kemanusiaan & Transparansi (`#2D1121`):** Menjelaskan fungsi BISINDO dua arah, privasi pemrosesan lokal MediaPipe & MLP A-Z (hanya vektor landmark 126D yang dikirim pada mode kata), serta angka evaluasi nyata (`99,38%` akurasi uji pada `480` sampel uji WL-BISINDO).
5. **Dialog Panduan 32 Gerakan (`<dialog>`):** Dapat dicari berdasarkan kata/kategori (`<label>` eksplisit), ditutup dengan `Escape`, klik item melafalkan kata via TTS.
6. **Footer:** Wordmark, ringkasan misi 1 kalimat, tautan nyata (`Ruang Percakapan`, `Panduan 32 Gerakan`, `Privasi & Data`, `Tentang Model`), dan kendali gerak latar.
7. **3 Tahap Breakpoint (R-03):** Ponsel (`< 640px`, Papan Percakapan ditempatkan di atas/dekat jangkauan mata atau mode stack nyaman dengan tombol `>= 44px`), Tablet (`640px - 1023px`, 2 kolom adaptif atau stack proporsional), Desktop (`>= 1024px`, grid asimetris `5fr / 7fr`).
