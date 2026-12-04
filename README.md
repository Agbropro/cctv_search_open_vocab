# CCTV Chat Search

Dashboard Gradio untuk mencari kandidat objek di beberapa CCTV menggunakan
kalimat bebas. Satu `SearchService` berjalan di latar belakang untuk semua
browser: kamera, YOLO + ByteTrack, pemilihan crop, verifikasi VLM melalui
Ollama, overlay bbox, event, dan riwayat tidak dijalankan ulang per pengguna.

> Hasil sistem adalah kandidat untuk ditinjau manusia, bukan bukti final.

## Fitur v1

- Query bahasa Indonesia/Inggris, termasuk beberapa ciri dalam satu kalimat.
- Grid kamera real-time; kamera yang match naik ke urutan teratas.
- Dua threshold terpisah: keyakinan detektor dan rasio atribut benar.
- Satu verdict `false` menggagalkan match; `unknown` dihitung dalam denominator.
- Bbox, spotlight, event proaktif di chat, galeri riwayat, dan health table.
- Query baru menggantikan query aktif; perintah `status` dan `stop`/`berhenti`.
- Mode demo penuh tanpa RTSP, model YOLO, atau Ollama.
- Video `.mp4` dapat dipakai sebagai URL kamera dan akan di-loop saat selesai.

## Menjalankan demo

```bash
.env/bin/pip install -r requirements.txt
.env/bin/python app.py --demo \
  --auth-user operator \
  --auth-password 'ganti-dengan-password-kuat'
```

Buka `http://127.0.0.1:7860`. Mode demo menghasilkan tujuh stream sintetis,
deteksi palsu, dan verdict deterministik untuk menguji UI end-to-end.

## Menjalankan dengan CCTV dan Ollama

1. Rotasi seluruh password kamera yang pernah tertulis langsung di repository
   atau chat. Jangan gunakan kembali password lama.
2. Salin `.env.example` menjadi `credentials.env`, isi nilai sebenarnya, lalu
   batasi hak aksesnya:

   ```bash
   cp .env.example credentials.env
   chmod 600 credentials.env
   ```

   Repository ini sudah memakai direktori `.env/` sebagai virtual environment,
   sehingga file rahasia sengaja dinamai `credentials.env`.
3. Percent-encode karakter khusus pada user/password URL, misalnya `@` menjadi
   `%40` dan `$` menjadi `%24`.
4. Periksa `cameras.json`, termasuk apakah Hikvision memakai channel main stream
   atau sub-stream. Untuk beban ringan, gunakan sub-stream yang tetap cukup jelas
   untuk atribut target.
5. Siapkan model dan aplikasi:

   ```bash
   ollama pull qwen2.5vl:3b
   .env/bin/pip install -r requirements.txt
   .env/bin/python app.py --env-file credentials.env
   ```

Secara default dashboard hanya bind ke `127.0.0.1`. Gunakan
`--server-name 0.0.0.0` hanya pada jaringan internal yang sudah dibatasi
firewall/reverse proxy. Aplikasi selalu menjalankan Gradio dengan `share=False`
dan menolak start tanpa username/password dashboard.

Opsi penting:

```text
--cameras cameras.json
--detector yolo26s.pt
--vlm qwen2.5vl:3b
--ollama http://127.0.0.1:11434
--device auto
--output captures_vlm
--retention-days 14
```

## Kalibrasi threshold (M6)

Ekspor template dari `captures_vlm/results.jsonl`, isi `"label": true/false` pada 300–500 crop, lalu jalankan sweep threshold:

```bash
.env/bin/python scripts/evaluate_thresholds.py export-template --results captures_vlm/results.jsonl --out eval_dataset.jsonl
.env/bin/python scripts/evaluate_thresholds.py eval --dataset eval_dataset.jsonl
```

## Struktur

```text
app.py                 UI Gradio dan lifecycle proses
cctv_search.py         konfigurasi aman + CameraStream latest-frame
core/query.py          parser query Ollama/fake
core/verifier.py       verifier visual Ollama/fake + keputusan threshold
core/service.py        thread, tracker, queue, state, overlay, event, history
cameras.json           konfigurasi aman dengan placeholder environment
legacy/                skrip CLI lama yang tidak lagi menjadi runtime utama
tests/                 unit dan integration test tanpa perangkat eksternal
```

## Verifikasi lokal

```bash
.env/bin/python -m unittest discover -s tests -v
.env/bin/python -m compileall -q app.py cctv_search.py core tests
```

Test tidak mengakses RTSP, GPU, model YOLO, atau Ollama. Pengujian lapangan tetap
dibutuhkan untuk kalibrasi M6: labeli 300–500 crop representatif, lalu ukur
precision/recall untuk kombinasi `det_conf`, `attr_threshold`, dan model VLM.

## Batas operasional

- Satu query aktif berlaku global untuk semua pengguna dashboard.
- `results.jsonl` dan gambar alert perlu diberi kebijakan retensi organisasi.
- Password Gradio adalah kontrol minimum; produksi sebaiknya menambah TLS,
  reverse proxy, segmentasi jaringan, audit log, dan supervisor seperti systemd.
- Kebutuhan GPU/VRAM dan fps realistis harus diukur pada tujuh stream nyata.
- Setiap kamera memakai state ByteTrack terpisah. Ini menjaga ID antarkamera,
  tetapi juga dapat menambah pemakaian memori model; ukur dan optimalkan sebelum
  deployment jangka panjang.

Contoh unit systemd dengan restart otomatis tersedia di
`deploy/cctv-chat-search.service.example`; sesuaikan user, path, dan hak akses
sebelum memasangnya.
