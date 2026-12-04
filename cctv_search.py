#!/usr/bin/env python3
"""
cctv_search.py - Cari objek dengan prompt teks di banyak kamera RTSP (YOLOE-26).

Contoh:
    # query tunggal, jalan terus sampai Ctrl+C
    python cctv_search.py --cameras cameras.json --query "orang berbaju biru muda"

    # mode interaktif: ketik query baru kapan saja tanpa restart (model tidak di-load ulang)
    python cctv_search.py --cameras cameras.json --interactive

    # sapu sekali saja: ambil 1 frame per kamera, cari, simpan, selesai
    python cctv_search.py --cameras cameras.json --query "orang berbaju biru muda" --once

Alur:
    [thread per kamera: RTSP -> frame terbaru] -> [batch inference YOLOE] -> [verifikasi atribut warna]
        -> [gambar bbox + simpan JPG + tulis results.jsonl]

Dua mode pencarian (--mode):
    direct  : seluruh deskripsi ("person wearing light blue shirt") jadi prompt YOLOE. Open-vocab murni.
    hybrid  : YOLOE cari kata bendanya saja ("person"), lalu warna pakaian dicek dengan HSV pada area
              torso/celana (pakai mask segmentasi bila ada). Jauh lebih tahan terhadap salah-warna.
    auto    : hybrid bila query punya warna + bagian pakaian yang bisa diverifikasi, selain itu direct.
"""
from __future__ import annotations

# Harus diset SEBELUM import cv2 agar backend FFmpeg memakai TCP (UDP sering putus-putus di jaringan CCTV).
import os

os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

import argparse
import json
import queue
import re
import signal
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

# --------------------------------------------------------------------------------------
# 1. Konfigurasi kamera
# --------------------------------------------------------------------------------------


@dataclass
class CameraCfg:
    id: str
    name: str
    url: str
    process_fps: float


def load_cameras(path: str, default_fps: float) -> list[CameraCfg]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    fps_default = float(data.get("defaults", {}).get("process_fps", default_fps))
    cams, seen = [], set()
    for i, c in enumerate(data.get("cameras", [])):
        if not c.get("enabled", True):
            continue
        cid = str(c.get("id") or f"cam{i + 1}")
        if cid in seen:
            raise ValueError(f"ID kamera duplikat: {cid}")
        if not c.get("url"):
            raise ValueError(f"Kamera {cid} tidak punya 'url'")
        seen.add(cid)
        url = os.path.expandvars(c["url"])  # ${CCTV_USER} -> nilai environment variable
        if "${" in url or re.search(r"\$[A-Za-z_]", url):
            print(f"[warn] {cid}: ada variabel environment yang belum terisi di URL", file=sys.stderr)
        cams.append(CameraCfg(cid, c.get("name", cid), url, float(c.get("process_fps", fps_default))))
    if not cams:
        raise ValueError("Tidak ada kamera aktif di file JSON")
    return cams


def mask_url(url: str) -> str:
    """Sembunyikan password saat log."""
    return re.sub(r"://([^:/@]+):([^@]+)@", r"://\1:***@", url)


# --------------------------------------------------------------------------------------
# 2. Parser query Indonesia -> prompt Inggris (text encoder YOLOE-26 = MobileCLIP2, paling bagus di Inggris)
# --------------------------------------------------------------------------------------

COLORS = {
    "biru muda": "light blue", "biru langit": "light blue", "light blue": "light blue", "sky blue": "light blue",
    "biru tua": "dark blue", "biru dongker": "dark blue", "biru navy": "dark blue", "navy": "dark blue",
    "dark blue": "dark blue", "biru": "blue", "blue": "blue",
    "merah muda": "pink", "pink": "pink", "merah": "red", "red": "red",
    "hijau": "green", "green": "green", "kuning": "yellow", "yellow": "yellow",
    "oranye": "orange", "jingga": "orange", "orange": "orange",
    "hitam": "black", "black": "black", "putih": "white", "white": "white",
    "abu-abu": "gray", "abu abu": "gray", "abu": "gray", "gray": "gray", "grey": "gray",
    "ungu": "purple", "purple": "purple", "coklat": "brown", "cokelat": "brown", "brown": "brown",
}

NOUNS = {  # kata -> kelas YOLOE (Inggris)
    "orang": "person", "pria": "person", "laki-laki": "person", "lelaki": "person", "wanita": "person",
    "perempuan": "person", "cewek": "person", "cowok": "person", "anak": "person", "manusia": "person",
    "person": "person", "man": "person", "woman": "person", "people": "person",
    "sepeda motor": "motorcycle", "motor": "motorcycle", "motorcycle": "motorcycle",
    "mobil": "car", "car": "car", "truk": "truck", "truck": "truck", "bus": "bus",
    "sepeda": "bicycle", "bicycle": "bicycle", "anjing": "dog", "dog": "dog", "kucing": "cat", "cat": "cat",
}

GARMENTS = {  # kata -> (Inggris, area tubuh)
    "baju": ("shirt", "upper"), "kaos": ("t-shirt", "upper"), "kemeja": ("shirt", "upper"),
    "jaket": ("jacket", "upper"), "sweater": ("sweater", "upper"), "hoodie": ("hoodie", "upper"),
    "rompi": ("vest", "upper"), "seragam": ("uniform", "upper"),
    "shirt": ("shirt", "upper"), "t-shirt": ("t-shirt", "upper"), "jacket": ("jacket", "upper"),
    "vest": ("vest", "upper"), "uniform": ("uniform", "upper"),
    "celana pendek": ("shorts", "lower"), "celana": ("pants", "lower"), "jeans": ("jeans", "lower"),
    "rok": ("skirt", "lower"), "pants": ("pants", "lower"), "shorts": ("shorts", "lower"), "skirt": ("skirt", "lower"),
}

ACCESSORIES = {  # kata -> (Inggris, kata kerja)  -- tidak bisa diverifikasi warna, jadi jatuh ke mode direct
    "topi": ("hat", "wearing"), "helm": ("helmet", "wearing"), "masker": ("mask", "wearing"),
    "kacamata": ("glasses", "wearing"), "tas ransel": ("backpack", "carrying"), "ransel": ("backpack", "carrying"),
    "tas": ("bag", "carrying"), "payung": ("umbrella", "carrying"),
    "hat": ("hat", "wearing"), "helmet": ("helmet", "wearing"), "mask": ("mask", "wearing"),
    "glasses": ("glasses", "wearing"), "backpack": ("backpack", "carrying"), "bag": ("bag", "carrying"),
    "umbrella": ("umbrella", "carrying"),
}


def _find(table: dict, text: str) -> str | None:
    """Cari kunci terpanjang yang muncul sebagai kata utuh (boleh berawalan ber-/se-: berbaju, seorang)."""
    for key in sorted(table, key=len, reverse=True):
        if re.search(rf"(?<![a-z])(?:ber|se)?{re.escape(key)}(?![a-z])", text):
            return key
    return None


@dataclass
class ParsedQuery:
    raw: str
    phrase_en: str          # deskripsi lengkap, dipakai di mode direct
    noun_en: str | None     # kata benda utama, dipakai di mode hybrid
    color: str | None       # kunci di COLOR_RULES
    region: str | None      # upper / lower / whole / None (tidak bisa diverifikasi)

    @property
    def can_hybrid(self) -> bool:
        return bool(self.noun_en and self.color and self.region)


def parse_query(raw: str) -> ParsedQuery:
    text = re.sub(r"\s+", " ", raw.lower().strip())

    color = None
    ckey = _find(COLORS, text)
    if ckey:
        color = COLORS[ckey]
        text = re.sub(rf"(?<![a-z]){re.escape(ckey)}(?![a-z])", " ", text, count=1)  # buang agar tak terbaca ganda

    nkey, gkey, akey = _find(NOUNS, text), _find(GARMENTS, text), _find(ACCESSORIES, text)
    noun = NOUNS[nkey] if nkey else None
    garment = GARMENTS[gkey] if gkey else None
    acc = ACCESSORIES[akey] if akey else None
    if noun is None and (garment or acc):
        noun = "person"  # "baju biru muda" tanpa kata "orang" -> pasti manusia

    if noun is None and not (color or garment or acc):
        # Tidak ada kata yang dikenali: anggap user mengetik prompt Inggris apa adanya.
        return ParsedQuery(raw, raw.strip(), None, None, None)
    if not (color or garment or acc):
        # Hanya kata benda. Kalau query cuma satu kata ("mobil") terjemahkan; kalau kalimat bebas
        # ("a dog on a skateboard") biarkan apa adanya agar konteks tidak hilang.
        phrase = noun if len(text.split()) == 1 or _find(NOUNS, text) and text.strip() in NOUNS else raw.strip()
        return ParsedQuery(raw, phrase, noun, None, None)

    col = f"{color} " if color else ""
    if noun == "person":
        if garment:
            phrase, region = f"person wearing {col}{garment[0]}", garment[1]
        elif acc:
            phrase, region = f"person {acc[1]} {col}{acc[0]}", None
        elif color:
            phrase, region = f"person wearing {col}clothes", "upper"
        else:
            phrase, region = "person", None
    elif noun:
        phrase, region = f"{col}{noun}", ("whole" if color else None)
    else:
        return ParsedQuery(raw, raw.strip(), None, color, None)
    return ParsedQuery(raw, phrase, noun, color, region)


# --------------------------------------------------------------------------------------
# 3. Verifikasi warna (HSV OpenCV: H 0-179, S/V 0-255). Angka ini heuristik -> tuning per lokasi kamera.
#    Tiap entri: (h_min, h_max, s_min, s_max, v_min, v_max)
# --------------------------------------------------------------------------------------

COLOR_RULES: dict[str, list[tuple[int, int, int, int, int, int]]] = {
    "black": [(0, 179, 0, 255, 0, 55)],
    "white": [(0, 179, 0, 40, 185, 255)],
    "gray": [(0, 179, 0, 45, 56, 184)],
    "red": [(0, 8, 100, 255, 60, 255), (172, 179, 100, 255, 60, 255)],
    "orange": [(9, 20, 120, 255, 110, 255)],
    "yellow": [(21, 34, 90, 255, 110, 255)],
    "green": [(35, 85, 50, 255, 40, 255)],
    "light blue": [(90, 112, 30, 150, 140, 255)],
    "blue": [(95, 130, 60, 255, 45, 255)],
    "dark blue": [(100, 130, 70, 255, 25, 120)],
    "purple": [(131, 160, 45, 255, 45, 255)],
    "pink": [(160, 179, 35, 150, 160, 255), (0, 6, 35, 120, 170, 255)],
    "brown": [(8, 20, 90, 230, 30, 140)],
}

REGION_BOX = {  # (x0, x1, y0, y1) sebagai fraksi bbox
    "upper": (0.20, 0.80, 0.18, 0.55),
    "lower": (0.20, 0.80, 0.55, 0.95),
    "whole": (0.15, 0.85, 0.15, 0.85),
}


def color_ratio(frame: np.ndarray, bbox, region: str, color: str, polygon=None) -> float:
    """Fraksi piksel di area `region` yang berwarna `color`. polygon = kontur mask objek (koordinat frame)."""
    H, W = frame.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox]
    bw, bh = x2 - x1, y2 - y1
    fx0, fx1, fy0, fy1 = REGION_BOX[region]
    rx1, rx2 = int(max(0, x1 + fx0 * bw)), int(min(W, x1 + fx1 * bw))
    ry1, ry2 = int(max(0, y1 + fy0 * bh)), int(min(H, y1 + fy1 * bh))
    if rx2 - rx1 < 4 or ry2 - ry1 < 4:
        return 0.0
    roi = frame[ry1:ry2, rx1:rx2]

    valid = np.full(roi.shape[:2], 255, np.uint8)
    if polygon is not None and len(polygon) >= 3:  # batasi ke piksel milik objek, bukan latar di dalam bbox
        valid = np.zeros(roi.shape[:2], np.uint8)
        pts = (np.asarray(polygon) - np.array([rx1, ry1])).astype(np.int32)
        cv2.fillPoly(valid, [pts], 255)
    total = int(np.count_nonzero(valid))
    if total < 30:
        return 0.0

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hit = np.zeros(roi.shape[:2], np.uint8)
    for h0, h1, s0, s1, v0, v1 in COLOR_RULES[color]:
        hit |= cv2.inRange(hsv, (h0, s0, v0), (h1, s1, v1))
    return int(np.count_nonzero(cv2.bitwise_and(hit, valid))) / total


# --------------------------------------------------------------------------------------
# 4. Pembaca RTSP: satu thread per kamera, selalu simpan frame TERBARU (bukan antrean -> tidak ada lag menumpuk)
# --------------------------------------------------------------------------------------


@dataclass
class Snapshot:
    seq: int
    ts: float
    frame: np.ndarray


class CameraStream(threading.Thread):
    def __init__(self, cfg: CameraCfg, stop: threading.Event):
        super().__init__(daemon=True, name=f"cam-{cfg.id}")
        self.cfg, self.stop_evt = cfg, stop
        self.interval = 1.0 / max(cfg.process_fps, 0.1)
        self._lock = threading.Lock()
        self._snap: Snapshot | None = None
        self.online = False
        self.reconnects = 0

    def snapshot(self, max_age: float = 5.0) -> Snapshot | None:
        with self._lock:
            s = self._snap
        return s if s and (time.time() - s.ts) <= max_age else None

    def _open(self):
        params = [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 8000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 8000]
        cap = cv2.VideoCapture(self.cfg.url, cv2.CAP_FFMPEG, params)
        if not cap.isOpened():
            cap.release()
            return None
        return cap

    def run(self):
        backoff = 1.0
        while not self.stop_evt.is_set():
            cap = self._open()
            if cap is None:
                self.online = False
                self.stop_evt.wait(backoff)
                backoff = min(backoff * 2, 30.0)  # 1,2,4,8,16,30 detik
                continue
            backoff, self.online, last_keep = 1.0, True, 0.0
            while not self.stop_evt.is_set():
                if not cap.grab():  # grab terus agar buffer RTSP terkuras; decode penuh tetap terjadi
                    break
                now = time.monotonic()
                if now - last_keep >= self.interval:  # retrieve (konversi warna + copy) hanya sesuai process_fps
                    ok, frame = cap.retrieve()
                    if ok and frame is not None:
                        last_keep = now
                        with self._lock:
                            seq = (self._snap.seq if self._snap else 0) + 1
                            self._snap = Snapshot(seq, time.time(), frame)
            cap.release()
            self.online = False
            self.reconnects += 1


# --------------------------------------------------------------------------------------
# 5. Mesin pencarian
# --------------------------------------------------------------------------------------


def pick_device(arg: str) -> str:
    if arg != "auto":
        return arg
    try:
        import torch

        return "0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


class SearchEngine:
    def __init__(self, args, cams: list[CameraCfg]):
        from ultralytics import YOLOE  # import lambat -> tunda sampai dibutuhkan

        self.args, self.cams = args, cams
        self.device = pick_device(args.device)
        self.quantize = 16 if self.device not in ("cpu", "mps") else None
        print(f"[init] load {args.model} (device={self.device}, quantize={self.quantize})")
        self.model = YOLOE(args.model)
        self.pq: ParsedQuery | None = None
        self.mode = "direct"
        self.target_idx = 0
        self.names: list[str] = []
        self.conf = args.conf
        self.captures = 0
        self.last_save: dict[str, float] = {}
        self.out = Path(args.out)
        self.query_q: queue.Queue[str] = queue.Queue()
        self.stop = threading.Event()

    # ---- query ----
    def set_query(self, raw: str):
        pq = parse_query(raw)
        self.target_idx = 0
        if self.args.closed_set:
            self._set_query_closed(raw, pq)
            return
        mode = self.args.mode
        if mode == "auto":
            mode = "hybrid" if pq.can_hybrid else "direct"
        if mode == "hybrid" and not pq.can_hybrid:
            print("[warn] query tidak punya warna+pakaian yang bisa diverifikasi -> pakai mode direct")
            mode = "direct"
        main_prompt = pq.noun_en if mode == "hybrid" else pq.phrase_en
        names = [main_prompt]
        if mode == "direct" and self.args.negatives:
            names += [n.strip() for n in self.args.negatives.split(",") if n.strip()]
        self.model.set_classes(names)  # panggil HANYA saat query berubah; instance model dipakai ulang
        self._commit(raw, pq, mode, names)

    def _set_query_closed(self, raw: str, pq: ParsedQuery):
        """Model hasil fine-tune: kelasnya tetap (tanpa set_classes). Query dipetakan ke nama kelas model."""
        names = {int(k): str(v) for k, v in self.model.names.items()}
        norm = lambda t: re.sub(r"[\s_\-]+", " ", t.lower()).strip()
        by_name = {norm(v): k for k, v in names.items()}
        if norm(pq.phrase_en) in by_name or norm(raw) in by_name:  # kelas model sudah memuat atributnya
            idx, mode = by_name.get(norm(pq.phrase_en), by_name.get(norm(raw))), "direct"
        elif pq.noun_en and pq.can_hybrid and self.args.mode != "direct" and norm(pq.noun_en) in by_name:
            idx, mode = by_name[norm(pq.noun_en)], "hybrid"  # detektor 'person' hasil fine-tune + cek warna HSV
        else:
            raise ValueError(f"query '{raw}' tidak cocok dengan kelas model. Kelas tersedia: {sorted(names.values())}")
        self.target_idx = idx
        self._commit(raw, pq, mode, [names[idx]])

    def _commit(self, raw: str, pq: ParsedQuery, mode: str, names: list[str]):
        self.pq, self.mode, self.names = pq, mode, names
        self.conf = self.args.conf if self.args.conf is not None else (0.30 if mode == "hybrid" else 0.15)
        slug = re.sub(r"[^a-z0-9]+", "-", raw.lower()).strip("-")[:40] or "query"
        self.query_dir = self.out / slug
        print(f"[query] '{raw}'\n        mode={mode} prompt={names} conf={self.conf}"
              + (f" warna={pq.color}@{pq.region} (min rasio {self.args.color_ratio})" if mode == "hybrid" else "")
              + (" [closed-set]" if self.args.closed_set else ""))

    # ---- inferensi + filter ----
    def _filter(self, res, frame):
        out = []
        if res.boxes is None or len(res.boxes) == 0:
            return out
        xyxy = res.boxes.xyxy.cpu().numpy()
        conf = res.boxes.conf.cpu().numpy()
        cls = res.boxes.cls.cpu().numpy().astype(int)
        polys = res.masks.xy if getattr(res, "masks", None) is not None else None
        for i in range(len(xyxy)):
            if cls[i] != self.target_idx:  # open-vocab: indeks 0 = target, >0 = negatif pembanding
                continue
            x1, y1, x2, y2 = xyxy[i]
            if (y2 - y1) < self.args.min_box:
                continue
            attr = None
            if self.mode == "hybrid":
                poly = polys[i] if polys is not None and i < len(polys) else None
                attr = color_ratio(frame, xyxy[i], self.pq.region, self.pq.color, poly)
                if attr < self.args.color_ratio:
                    continue
            out.append({"bbox": [round(float(v), 1) for v in xyxy[i]], "conf": round(float(conf[i]), 3),
                        "attr": None if attr is None else round(attr, 3),
                        "poly": polys[i] if polys is not None and i < len(polys) else None})
        return out

    def _annotate(self, cam: CameraCfg, frame, matches):
        img = frame.copy()
        for m in matches:
            x1, y1, x2, y2 = [int(v) for v in m["bbox"]]
            if m["poly"] is not None and len(m["poly"]) >= 3:
                cv2.polylines(img, [m["poly"].astype(np.int32)], True, (0, 200, 255), 2)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"{self.names[0]} {m['conf']:.2f}" + (f" | warna {m['attr']:.0%}" if m["attr"] is not None else "")
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            ty = max(th + 6, y1)
            cv2.rectangle(img, (x1, ty - th - 6), (x1 + tw + 6, ty), (0, 255, 0), -1)
            cv2.putText(img, label, (x1 + 3, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
        banner = f"{cam.name} [{cam.id}]  {datetime.now():%Y-%m-%d %H:%M:%S}  query: {self.pq.raw}"
        cv2.rectangle(img, (0, 0), (img.shape[1], 24), (0, 0, 0), -1)
        cv2.putText(img, banner, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        return img

    def _save(self, cam: CameraCfg, snap: Snapshot, matches):
        now = datetime.now()
        folder = self.query_dir / now.strftime("%Y%m%d") / cam.id
        folder.mkdir(parents=True, exist_ok=True)
        stem = now.strftime("%H%M%S_%f")[:-3]
        path = folder / f"{stem}.jpg"
        cv2.imwrite(str(path), self._annotate(cam, snap.frame, matches), [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        if self.args.save_raw:
            cv2.imwrite(str(folder / f"{stem}_raw.jpg"), snap.frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        rec = {"time": now.isoformat(timespec="milliseconds"), "camera_id": cam.id, "camera_name": cam.name,
               "query": self.pq.raw, "mode": self.mode, "prompt": self.names[0], "image": str(path),
               "detections": [{k: v for k, v in m.items() if k != "poly"} for m in matches]}
        self.out.mkdir(parents=True, exist_ok=True)
        with open(self.out / "results.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.captures += 1
        best = max(m["conf"] for m in matches)
        print(f"[MATCH] {now:%H:%M:%S} {cam.name:<18} n={len(matches)} best_conf={best:.2f} -> {path}")

    def process_batch(self, items):
        """items: list[(CameraCfg, Snapshot)] -> jumlah capture baru."""
        frames = [s.frame for _, s in items]
        results = self.model.predict(frames, conf=self.conf, imgsz=self.args.imgsz, device=self.device,
                                     quantize=self.quantize, verbose=False)
        saved = 0
        for (cam, snap), res in zip(items, results):
            matches = self._filter(res, snap.frame)
            if not matches:
                continue
            if time.monotonic() - self.last_save.get(cam.id, -1e9) < self.args.cooldown:
                continue  # anti-banjir: orang yang sama berdiri 10 detik tidak jadi 20 foto
            self.last_save[cam.id] = time.monotonic()
            self._save(cam, snap, matches)
            saved += 1
        return saved

    # ---- loop utama ----
    def run(self, initial_query: str | None):
        signal.signal(signal.SIGINT, lambda *_: self.stop.set())
        signal.signal(signal.SIGTERM, lambda *_: self.stop.set())
        if initial_query:
            try:
                self.set_query(initial_query)
            except ValueError as e:
                sys.exit(f"[error] {e}")
        if self.args.interactive or not initial_query:
            threading.Thread(target=self._stdin_loop, daemon=True).start()

        streams = [CameraStream(c, self.stop) for c in self.cams]
        for s in streams:
            print(f"[cam] start {s.cfg.id} {mask_url(s.cfg.url)} @ {s.cfg.process_fps} fps")
            s.start()

        tick = 1.0 / max(self.args.fps, 0.1)
        last_seq: dict[str, int] = {}
        deadline = time.monotonic() + self.args.duration if self.args.duration else None
        next_status, infer_ms = time.monotonic() + 30, []
        t_start = time.monotonic()

        while not self.stop.is_set():
            t0 = time.monotonic()
            if deadline and t0 > deadline:
                break
            try:  # query baru dari stdin
                self.set_query(self.query_q.get_nowait())
                last_seq.clear()
            except queue.Empty:
                pass
            except ValueError as e:
                print(f"[error] {e}")

            if self.pq is not None:
                if self.args.once:  # tunggu semua kamera punya frame (atau timeout) agar sapuannya lengkap
                    ready = sum(1 for s in streams if s.snapshot())
                    if ready < len(streams) and time.monotonic() - t_start < self.args.warmup:
                        self.stop.wait(0.2)
                        continue
                items = []
                for s in streams:
                    snap = s.snapshot()
                    if snap and snap.seq != last_seq.get(s.cfg.id):
                        last_seq[s.cfg.id] = snap.seq
                        items.append((s.cfg, snap))
                for i in range(0, len(items), self.args.batch):
                    t1 = time.monotonic()
                    self.process_batch(items[i:i + self.args.batch])
                    infer_ms.append((time.monotonic() - t1) * 1000)
                if self.args.once:
                    if not items:
                        print("[warn] --once: tidak ada kamera yang mengirim frame dalam batas warmup")
                    break
                if self.args.max_captures and self.captures >= self.args.max_captures:
                    break

            if time.monotonic() >= next_status:
                online = [s.cfg.id for s in streams if s.online]
                avg = sum(infer_ms) / len(infer_ms) if infer_ms else 0
                print(f"[status] online {len(online)}/{len(streams)} | capture={self.captures} | "
                      f"infer rata-rata {avg:.0f} ms/batch | offline: "
                      f"{[s.cfg.id for s in streams if not s.online] or '-'}")
                infer_ms.clear()
                next_status += 30
            self.stop.wait(max(0.0, tick - (time.monotonic() - t0)))

        self.stop.set()
        # Tunggu thread kamera selesai (maks ~open-timeout). Tanpa ini, thread yang sedang membuka koneksi
        # FFmpeg saat interpreter shutdown menyebabkan "terminate called ... Aborted".
        print("[done] menutup koneksi kamera ...")
        for s in streams:
            s.join(timeout=12)
        print(f"[done] total capture: {self.captures} | hasil: {self.out / 'results.jsonl'}")

    def _stdin_loop(self):
        print("Ketik query lalu Enter, mis. 'orang berbaju biru muda'. 'quit' untuk keluar.")
        for line in sys.stdin:
            line = line.strip()
            if line.lower() in {"q", "quit", "exit"}:
                self.stop.set()
                return
            if line:
                self.query_q.put(line)


def main():
    p = argparse.ArgumentParser(description="Pencarian open-vocabulary di banyak CCTV RTSP dengan YOLOE-26")
    p.add_argument("--cameras", default="cameras.json")
    p.add_argument("--query", help="mis. 'orang berbaju biru muda' (Indonesia atau Inggris)")
    p.add_argument("--interactive", action="store_true", help="boleh ganti query lewat stdin saat berjalan")
    p.add_argument("--model", default="yoloe-26m-seg.pt", help="*-seg.pt (text/visual prompt); jangan pakai *-pf.pt")
    p.add_argument("--mode", choices=["auto", "direct", "hybrid"], default="auto")
    p.add_argument("--closed-set", action="store_true",
                   help="model hasil fine-tune (best.pt): tanpa set_classes, query dipetakan ke nama kelas model")
    p.add_argument("--conf", type=float, default=None, help="default: 0.30 (hybrid) / 0.15 (direct)")
    p.add_argument("--color-ratio", type=float, default=0.25, help="min fraksi piksel berwarna target (hybrid)")
    p.add_argument("--negatives", default="", help="direct mode: prompt pembanding, pisah koma "
                   "(mis. 'person wearing black shirt,person wearing white shirt')")
    p.add_argument("--imgsz", type=int, default=640, help="naikkan ke 960/1280 jika objek kecil/jauh")
    p.add_argument("--device", default="auto", help="auto | cpu | 0 | 0,1")
    p.add_argument("--fps", type=float, default=2.0, help="frekuensi siklus inferensi (Hz)")
    p.add_argument("--batch", type=int, default=8, help="maks frame per panggilan predict")
    p.add_argument("--min-box", type=int, default=48, help="tinggi bbox minimum (px); lebih kecil = abaikan")
    p.add_argument("--cooldown", type=float, default=5.0, help="jeda minimum antar-capture per kamera (detik)")
    p.add_argument("--save-raw", action="store_true", help="simpan juga frame asli tanpa anotasi")
    p.add_argument("--out", default="captures")
    p.add_argument("--duration", type=float, default=0, help="detik; 0 = sampai Ctrl+C")
    p.add_argument("--max-captures", type=int, default=0)
    p.add_argument("--once", action="store_true", help="satu sapuan semua kamera lalu keluar")
    p.add_argument("--warmup", type=float, default=20, help="--once: tunggu maks N detik untuk frame pertama")
    args = p.parse_args()

    cams = load_cameras(args.cameras, default_fps=args.fps)
    SearchEngine(args, cams).run(args.query)


if __name__ == "__main__":
    main()