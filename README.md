# Hand Effects — Real-Time Hand Tracking & Visual Effects

Aplikasi desktop webcam real-time berbasis **Python + OpenCV + MediaPipe Tasks (`HandLandmarker`)** yang melacak hingga **2 tangan (21 titik landmark per tangan)** dan memicu efek visual sinematik secara langsung di layar — ringan dan mulus di CPU laptop.

> **Tinggal Clone & Pakai:** Tidak perlu setting manual yang ribet. Jalankan `run.bat` (Windows) atau `./run.sh` (macOS/Linux) — virtual environment, library Python, dan model AI (~7.8 MB) akan disiapkan otomatis pada run pertama.

---

## Preview Efek

| `Jempol bawah` → **Hujan + Petir** | `Love` (1 & 2 Tangan) → **Spam Love** | `Metal` (🤘 / 🤟) → **Disko + Laser** |
| :---: | :---: | :---: |
| ![Hujan dan Petir](assets/preview_rain.png) | ![Spam Love](assets/preview_love.png) | ![Disko dan Laser](assets/preview_disco.png) |

---

## Cara Pakai Super Gampang (Clone & Jalan)

### Prasyarat
- **Python 3.10 – 3.12** ([python.org/downloads](https://www.python.org/downloads/)) — saat install di Windows, centang **"Add Python to PATH"**.
- **Webcam** (bawaan laptop atau eksternal) dan koneksi internet saat run pertama (untuk mengunduh dependensi + model `hand_landmarker.task`).

### 1. Clone Repository
```bash
git clone https://github.com/DevisRoomi/handtracking-kaugoreskan.git
cd handtracking-kaugoreskan
```

### 2. Langsung Jalankan

- **Windows (paling mudah — bisa klik dua kali file `run.bat`):**
  ```powershell
  .\run.bat
  ```
- **macOS / Linux:**
  ```bash
  chmod +x run.sh
  ./run.sh
  ```

> Pada pemakaian pertama, skrip akan otomatis membuat `.venv`, menginstal `mediapipe`, `opencv-python`, `numpy`, serta mengunduh `models/hand_landmarker.task`. Pemakaian kedua dan seterusnya langsung terbuka instan!

---

## Cara Manual (Opsional / Untuk Developer)

Jika ingin setup secara manual di PowerShell / VS Code:

```powershell
# 1. Buat & aktifkan virtual environment
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependensi
pip install -r requirements.txt

# 3. Jalankan aplikasi (model AI otomatis terunduh jika belum ada)
python hand_effects.py
```

### Opsi Tambahan (CLI Flags)
Kamu bisa menambahkan argumen di belakang `run.bat` atau `python hand_effects.py`:
- `--camera 1` : Pilih index kamera lain (default: `0`)
- `--width 1280 --height 720` : Atur resolusi kamera (default: `1280x720`)
- `--no-mirror` : Matikan efek cermin horizontal
- `--no-hud` : Mulai dengan HUD & skeleton disembunyikan

Contoh: `.\run.bat --camera 1 --width 1280 --height 720`

---

## Daftar Gestur & Efek

| Gestur Tangan | Label HUD | Efek Visual |
| :--- | :--- | :--- |
| **Netral (0–5 jari)** | `Kiri/Kanan: N jari` + nama jari aktif | Skeleton tangan (garis putih + titik sendi merah) |
| **Jempol Bawah** (👎) | `Jempol bawah` | **Hujan + Petir**: rintik hujan 3 lapis (*parallax*), nuansa mendung, petir bercabang glowing, & flash layar |
| **Love 1 Tangan** (🫰 *finger heart*) | `Love` | **Spam Love**: partikel hati *glossy* + kilau `✦` melayang dari ujung jempol & telunjuk |
| **Love 2 Tangan** (🫶 *big heart*) | `Love 2 tangan` | **Spam Love (Burst Besar)**: semburan hati padat + aura pink lembut di tengah kedua tangan |
| **Metal / Rock** (🤘 atau 🤟) | `Metal` | **Disko + Laser**: 9 sinar laser neon volumetrik menyapu dinamis + bokeh orbs + pulse disko |

---

## Kontrol Keyboard

Tekan tombol berikut saat jendela **`Hand Effects`** aktif:

| Tombol | Fungsi |
| :---: | :--- |
| `f` | Toggle layar penuh (*fullscreen*) |
| `+` / `-` | Perbesar / perkecil ukuran jendela (`60%` – `160%`) |
| `c` | Ganti kamera (bila ada lebih dari 1 webcam) |
| `h` | Sembunyikan / tampilkan HUD & skeleton (cocok untuk rekam video bersih) |
| `q` atau `ESC` | Keluar dari aplikasi |

---

## Struktur Proyek

```text
handtracking-kaugoreskan/
├── hand_effects.py     # Entry point utama & loop webcam
├── tracker.py          # MediaPipe Tasks HandLandmarker + skeleton renderer
├── gestures.py         # Klasifikasi gestur scale-invariant + anti-flicker debounce
├── effects.py          # Engine VFX (Hujan+Petir, Spam Love, Disko+Laser)
├── hud.py              # Label jari/gestur anti-terpotong, legend, & FPS pill
├── run.bat             # Launcher otomatis Windows (clone & pakai)
├── run.sh              # Launcher otomatis macOS/Linux
├── requirements.txt    # Daftar paket Python
├── assets/             # Preview gambar efek untuk dokumentasi
└── tests/              # Unit & performance tests (pytest)
```

---

## Menjalankan Tes Otomatis

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## Troubleshooting

- **Kamera tidak terbuka / layar hitam**: Tutup aplikasi lain yang sedang memakai webcam (Zoom, Google Meet, OBS, browser), lalu jalankan ulang atau coba `.\run.bat --camera 1`.
- **Error `ExecutionPolicy` saat menjalankan PowerShell**: Gunakan `.\run.bat` (Command Prompt batch, tidak diblokir policy PowerShell).
- **Gestur kurang terbaca**: Pastikan pencahayaan cukup dan seluruh tangan sampai ujung jari masuk dalam frame kamera.
- **Catatan MediaPipe**: Proyek ini menggunakan **MediaPipe Tasks API (`HandLandmarker`)** sehingga kompatibel penuh dengan **MediaPipe `1.3.0+`** dan **Python 3.12** (tidak memakai `mp.solutions` yang sudah dihapus di versi baru).
