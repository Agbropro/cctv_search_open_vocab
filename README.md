# CCTV Chat Search

Dashboard Gradio untuk mencari kandidat objek di beberapa kamera CCTV dengan
kalimat dalam bahasa Indonesia atau Inggris. Satu layanan bersama membaca
stream RTSP, menjalankan YOLO dan ByteTrack, memilih crop, lalu memeriksa
atribut visual dengan model Ollama. Semua browser berbagi satu
`SearchService`, termasuk status kamera, hasil verifikasi, dan riwayat.

> Hasil sistem adalah kandidat untuk ditinjau manusia.

## Fitur v1

- Query bahasa Indonesia atau Inggris, termasuk beberapa ciri dalam satu kalimat.
- Grid kamera dengan snapshot sekitar sekali per detik. Kamera yang cocok
  ditampilkan lebih dulu.
- Dua threshold terpisah untuk keyakinan detektor dan rasio atribut yang benar.
- Satu verdict `false` menggagalkan match. Verdict `unknown` tetap dihitung
  dalam jumlah atribut yang menjadi pembagi skor.
- Bbox, spotlight, alert otomatis di chat, galeri riwayat, dan tabel kesehatan
  kamera.
- Query baru menggantikan query aktif. Gunakan `status` untuk melihat status
  pencarian atau `stop`/`berhenti` untuk menghentikannya.
- Mode demo sintetis dapat dijalankan tanpa kamera RTSP, YOLO, atau Ollama.

## Menjalankan dengan kamera RTSP

Jalankan perintah dari direktori utama repo. Gunakan virtual environment
yang sudah memiliki dependensi atau buat `.venv` baru:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

1. Jika belum ada, buat file kredensial dengan `install -m 600 .env.example credentials.env`.
   Isi `CCTV_USER`, `CCTV_PASS_A`, dan `CCTV_PASS_B` sesuai kamera.
   Jika login dashboard belum diatur di YAML, isi juga `DASHBOARD_USER` dan
   `DASHBOARD_PASSWORD`.
   Gunakan kredensial baru jika password sebelumnya pernah disimpan di Git.
   Percent-encode karakter khusus pada kredensial RTSP, misalnya `@` menjadi
   `%40` dan `$` menjadi `%24`. Password dashboard diisi apa adanya.
2. Periksa URL, channel, dan status `enabled` di `cameras.json`. Setiap
   placeholder `${VAR}` pada URL kamera aktif harus memiliki nilai. Gunakan
   substream yang cukup jelas untuk atribut pencarian. Pada kamera Hikvision,
   cek channel mana yang mengarah ke main stream atau substream. Host aplikasi
   harus bisa menjangkau alamat kamera.
3. Jalankan Ollama di alamat yang sesuai dengan `vlm.host`. Untuk port default,
   jalankan `ollama serve` di terminal terpisah dan gunakan
   `http://127.0.0.1:11434` di YAML. Untuk port kustom seperti `11500`, jalankan
   `OLLAMA_HOST=127.0.0.1:11500 ollama serve` dan gunakan
   `http://127.0.0.1:11500` di YAML. Dari terminal aplikasi, unduh model yang
   sesuai dengan `vlm.model` lalu jalankan dashboard:

   ```bash
   ollama pull qwen2.5vl:3b  # untuk port default
   .venv/bin/python app.py
   ```

   Jika memakai port `11500`, gunakan
   `OLLAMA_HOST=127.0.0.1:11500 ollama pull qwen2.5vl:3b`.
   Query pertama dari dashboard akan memuat model secara otomatis.

Buka `http://127.0.0.1:7860`, masuk dengan kredensial dashboard, dan periksa
status serta gambar aktual kamera sebelum mencoba query seperti
`orang berbaju hijau tua`.

## Pengaturan runtime

Pengaturan disimpan di `config/config.yaml`, termasuk pilihan kamera nyata
(`app.demo: false`). Lokasi file relatif terhadap direktori kerja. Variabel
lingkungan proses mengalahkan isi `credentials.env`. Keduanya mengambil
prioritas di atas `auth.username` dan `auth.password` jika pengaturan YAML itu
diisi.

| Pengaturan | Kegunaan |
| --- | --- |
| `files.cameras` | Lokasi daftar kamera, biasanya `cameras.json`. |
| `detector.model`, `detector.device` | Model YOLO dan perangkat yang dipakai untuk inferensi. |
| `detector.det_conf` | Ambang confidence deteksi YOLO. |
| `search.attr_threshold` | Rasio minimum atribut yang dinilai benar. |
| `search.fps` | Target siklus inferensi server. Grid dashboard mengambil snapshot sekitar sekali per detik. |
| `vlm.host`, `vlm.model` | Alamat server Ollama dan tag model. |
| `app.output`, `search.retention_days` | Lokasi hasil dan lama penyimpanan. |
| `server.name`, `server.port` | Alamat dan port dashboard Gradio. |

Untuk akses dari komputer yang menjalankan app, gunakan
`server.name: 127.0.0.1`. Jika memakai `0.0.0.0`, batasi akses pada jaringan
yang diperlukan. Gradio memakai `share=False` dan membutuhkan login dashboard.

## Menjalankan demo

Set `app.demo: true` di YAML dan jalankan `app.py` dengan kredensial dashboard.
Secara default demo membuat tujuh kamera sintetis dengan deteksi palsu dan
verdict deterministik untuk menguji UI dari query sampai alert dan riwayat.

## Struktur

```text
app.py                       konfigurasi, autentikasi, dan lifecycle aplikasi
config/config.yaml           pengaturan runtime
cameras.json                 daftar kamera dan placeholder kredensial RTSP
src/domain/                  model query, deteksi, kamera, dan aturan match
src/ports/                   antarmuka kamera, detektor, parser, dan verifier
src/adapter/                 implementasi OpenCV, YOLO, dan Ollama
src/service/search.py        worker, tracking, overlay, alert, dan riwayat
src/delivery/gradio/         dashboard Gradio
tests/                       unit test dan integration test
```

Lihat [arsitektur aplikasi](docs/PROJECTS.md) untuk alur query serta lokasi
kode runtime.

## Verifikasi lokal

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m compileall -q app.py src tests
```

Suite lokal tidak membutuhkan kamera aktif, model YOLO, GPU, atau Ollama.

## Kalibrasi threshold (M6)

Untuk pengujian lapangan, labeli 300–500 crop representatif dan ukur
precision serta recall untuk kombinasi `detector.det_conf`,
`search.attr_threshold`, dan model VLM. Gunakan `results.jsonl` dan gambar
hasil tangkapan sebagai salah satu sumber sampel. Sertakan juga objek yang
seharusnya cocok tetapi terlewat, supaya recall bisa diukur.

## Batas operasional

- Satu query aktif berlaku untuk semua pengguna dashboard.
- Terapkan kebijakan retensi organisasi pada `results.jsonl` dan gambar alert.
- Ukur FPS dan kebutuhan GPU/VRAM pada stream nyata. State ByteTrack terpisah
  per kamera menjaga ID track tetap terpisah dan dapat menambah pemakaian
  memori model.
- Untuk deployment, pertimbangkan TLS, reverse proxy, segmentasi jaringan,
  dan audit log sesuai lingkungan. Contoh systemd dan penjelasannya tersedia
  di [panduan deployment](deploy/README.md). Menjalankan `app.py` langsung
  dari repo tidak memerlukan konfigurasi systemd.
