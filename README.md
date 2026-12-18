# Project-05 — Studio Musik AI dan Video Karaoke (Arsitektur *Decoupled*)

*Decoupled AI music synthesis (MusicGen-Small on a free Colab T4 behind FastAPI) with a single-file, zero-dependency HTML5 karaoke studio that runs entirely in the browser.*

Repositori ini memuat kode dan data pendukung untuk artikel **"Arsitektur Decoupled untuk Sintesis Musik AI dan Video Karaoke"** (Malanthon, 2026; naskah sedang diajukan ke jurnal TEKNOSI).

## Gagasan utama

Model generatif seperti MusicGen berat dijalankan di GPU gratis, dan merender video di server menambah beban. Proyek ini memecahnya menjadi dua bagian yang terpisah:

- **Server (Google Colab, GPU Tesla T4):** hanya melakukan inferensi MusicGen-Small. Permintaan masuk ke antrean latar belakang dan klien memeriksa statusnya tiap 3 detik, sehingga audio 60–120 detik tidak terkena *HTTP timeout*.
- **Klien (satu berkas HTML5):** seluruh pekerjaan audio-visual dilakukan di peramban (analisis energi RMS, estimasi tempo, pembuatan lirik lewat Gemini API, penyelarasan lirik ke ketukan, render kanvas 1280×720, dan perekaman video lewat `MediaRecorder`).

```mermaid
flowchart LR
    subgraph Klien["Peramban (HTML5, tanpa dependensi)"]
        T1["Tab 1: Buat Musik"]
        T2["Tab 2: Tambah Database"]
        T3["Tab 3: Video Karaoke"]
    end
    CF["Cloudflared Tunnel (HTTPS)"]
    subgraph Server["Colab (Tesla T4)"]
        API["FastAPI + Uvicorn"]
        Q["Antrean tugas latar belakang"]
        M["MusicGen-Small (FP16)"]
    end
    G["Gemini API"]
    T1 -- "POST /generate, GET /status (polling 3 s)" --> CF --> API --> Q --> M
    T2 -- "POST /upload_song" --> CF
    T3 -- "lirik adaptif" --> G
```

Diagram lengkap: [`docs/figures/arsitektur.png`](docs/figures/arsitektur.png), alur pelatihan dan sisi klien: [`docs/figures/pipeline.png`](docs/figures/pipeline.png).

## Struktur repositori

```
.
├── client/      # music_studio-v2.html (antarmuka web mandiri)
├── server/      # skrip/notebook server Colab (FastAPI + Cloudflared)
├── scripts/
│   ├── latih_musicgen_v2.py          # sel pelatihan (Dora/Audiocraft) + mode audit bobot
│   └── evaluasi_musicgen_colab.py    # evaluasi: valid CE, CLAP, benchmark RTF/VRAM, galat BPM
├── results/     # CSV hasil evaluasi dan riwayat loss
├── docs/figures/
├── requirements.txt
└── LICENSE
```

## Persyaratan

- Akun Google Colab dengan runtime **GPU T4** (server, pelatihan, evaluasi).
- Peramban desktop modern (Chrome atau Edge) untuk klien.
- Kunci API Gemini milik Anda sendiri untuk fitur lirik otomatis (opsional; fitur lain tidak memerlukannya).
- Dataset audio milik Anda sendiri bila ingin melatih ulang (lihat bagian *Data dan hak cipta*).

## Menjalankan

### 1. Server (Colab)

1. Buka notebook atau skrip server di folder `server/` pada Google Colab, lalu aktifkan runtime **GPU T4** (`Runtime → Change runtime type → T4 GPU`).
2. Sesuaikan konstanta jalur Google Drive di bagian atas skrip bila perlu:
   - `XP_DRIVE`: folder eksperimen yang berisi `best_fp16.pt` atau `checkpoint.th` (default: `/content/drive/MyDrive/MusicGen_Checkpoints/xps/cbf0661b`).
   - `DATASET_DRIVE`: folder penyimpanan klip WAV 10 detik hasil unggahan (default: `/content/drive/MyDrive/dataset_ready_backup`).
   - *(Opsional)* Jika hanya ingin mencoba dengan bobot bawaan Meta (`facebook/musicgen-small`) tanpa *checkpoint* lokal, lewati blok pemuatan `load_state_dict`.
3. Jalankan sel server (otomatis melakukan *mount* Drive, menyalin bobot ke SSD lokal `/content/musicgen_xp/`, memasang jembatan `xformers` → PyTorch SDPA, memuat model FP16, lalu menjalankan FastAPI + Cloudflared Tunnel).
4. Tunggu hingga muncul pesan `✅ API SIAP!` dan salin URL publik `https://*.trycloudflare.com` yang tercetak.

### 2. Klien

1. Buka `client/music_studio-v2.html` langsung di peramban Chrome atau Edge (tidak perlu *build* atau server web lokal).
2. Tempel URL *tunnel* dari langkah 1 pada kolom **`URL Server Backend (dari Colab / Lokal)`** tanpa tanda garis miring (`/`) di akhir, lalu klik di luar kolom hingga lencana di pojok kanan atas berubah dari `Database: Server Offline` menjadi jumlah klip aktif.
3. Gunakan tab **`1. Buat Musik`** untuk sintesis audio (15–120 detik) atau **`2. Tambah Database`** untuk mengunggah lagu baru ke Drive.
4. Untuk membuat video karaoke, buka tab **`3. Video Karaoke`**. Jika ingin memakai fitur lirik otomatis, masukkan kunci API Gemini Anda pada kolom **`Gemini API Key`** di panel pembuatan lirik (Tab 3 ini juga dapat dipakai secara luring penuh dengan file audio lokal dan lirik manual tanpa menjalankan Colab). **Jangan pernah menyimpan atau meng-*commit* kunci API ke dalam berkas HTML.**

Titik akhir server: `POST /generate` (mengembalikan `job_id`), `GET /status/{job_id}`, `GET /dataset_stats`, `POST /upload_song`.

### 3. Pelatihan (opsional)

Salin isi `scripts/latih_musicgen_v2.py` ke satu sel Colab, atur `MODE = "train"`, lalu jalankan. Konfigurasi akhir yang dipakai pada artikel: AdamW, *learning rate* 1×10⁻⁶ dengan *warmup* 200 langkah, EMA mati, *batch size* 2, 500 pembaruan per *epoch*, 20 *epoch*, presisi campuran FP16. Dengan `MODE = "audit"`, skrip membandingkan bobot hasil latih dengan bobot dasar dan mencetak riwayat loss. **Lakukan audit setelah epoch pertama**: satu percobaan awal ternyata tidak mengubah bobot sama sekali.

### 4. Evaluasi

Unggah `scripts/evaluasi_musicgen_colab.py` ke Drive, sesuaikan konstanta jalur di bagian atasnya, dan jalankan `run_A()` (cross-entropy validasi), `run_B()` (CLAP), `run_C()` (waktu render dan VRAM), serta `run_D()` (galat estimasi BPM). Keluarannya berupa berkas CSV seperti pada folder `results/`.

## Hasil ringkas

Seluruh angka dapat ditelusuri ke berkas di `results/`.

**Performa inferensi** (Tesla T4, FP16, `extend_stride=15`, rerata 3 ulangan):

| Durasi audio | Waktu render | RTF | VRAM puncak |
|---|---|---|---|
| 15 s | 27,40 s | 1,83 | 5,31 GB |
| 30 s | 54,12 s | 1,80 | 5,60 GB |
| 60 s | 112,70 s | 1,88 | 6,18 GB |
| 120 s | 236,11 s | 1,97 | 7,33 GB |

VRAM mencakup bobot model, sehingga durasi 120 s tidak muat pada GPU 6 GB tanpa modifikasi.

**Fine-tuning (20 epoch) terhadap model dasar:**

| Metrik | Model dasar | Fine-tuned |
|---|---|---|
| Valid cross-entropy (771 klip, *solver*) | 3,6032 | 3,5586 |
| Valid cross-entropy (200 klip, evaluasi terpisah) | 3,9357 | 3,9019 |
| CLAP rerata (30 sampel) | 0,556 | 0,518 (*p* = 0,096) |

Estimasi BPM di klien menyimpang dari `librosa` dengan MAE 26,9 BPM (mentah) atau 13,7 BPM setelah koreksi oktaf (`results/D_bpm.csv`).

![Riwayat loss 20 epoch](docs/figures/loss_20epoch.png)

## Keterbatasan

- Perbaikan *cross-entropy* kecil (±1,2%) dan **tidak diikuti oleh kesesuaian prompt yang lebih baik**; kendali genre pada antarmuka tetap bergantung pada rekayasa *prompt*.
- Dua percobaan latih dengan *learning rate* lebih tinggi tidak stabil dan satu percobaan awal tidak mengubah bobot sama sekali; hanya satu pelatihan akhir (satu *seed*) yang dijalankan.
- Penyelarasan lirik bersifat aproksimatif (energi sinyal dan bobot suku kata), bukan pengenalan vokal.
- Pengukuran dilakukan pada satu GPU T4 dan satu konfigurasi peramban.

## Data dan hak cipta

- **Korpus audio dan bobot hasil latih tidak dibagikan** karena menyangkut hak cipta. Untuk mereplikasi, gunakan data berlisensi terbuka (misalnya FMA atau MTG-Jamendo) atau bobot terbuka `facebook/musicgen-small`.
- Bobot `facebook/musicgen-small` dirilis Meta dengan lisensi nonkomersial **CC-BY-NC 4.0**, sedangkan kode Audiocraft berlisensi **MIT**.
- Kode di repositori ini berlisensi **MIT** (lihat `LICENSE`).

## Sitasi

Naskah belum terbit. Sampai ada sitasi resmi, rujuk repositori ini:

```
Malanthon, M. (2026). Project-05: Studio musik AI dan video karaoke dengan arsitektur decoupled.
https://github.com/matt-mal-00/Project-05
```

## Catatan pengembangan

Asisten AI generatif dipakai untuk membantu *debugging* skrip dan menyusun antarmuka. Seluruh pengujian dan tanggung jawab isi berada pada penulis.
