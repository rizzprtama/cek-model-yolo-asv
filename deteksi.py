"""
deteksi.py  (gabungan: deteksi + evaluasi dataset + penjalan analisis)

Uji deteksi model .onnx (Ultralytics YOLO) lewat kamera memakai onnxruntime,
lalu otomatis menjalankan confidence.py untuk menganalisis hasilnya.
Hanya 2 file: deteksi.py (ini) dan confidence.py.

Cara pakai:
  python3 deteksi.py                  -> pakai best.onnx (kalau ada beberapa .onnx
                                         dan tanpa argumen, ditawarkan pilihan)
  python3 deteksi.py model_lain.onnx  -> pakai model .onnx apa saja
  python3 deteksi.py --eval-dataset folder_uji [classes.txt] [--model m.onnx] [--conf 0.25]
                                      -> hitung mAP/precision/recall/confusion pada gambar
                                         berlabel YANG TIDAK DIPAKAI TRAINING (tanpa kamera).
                                         Hasil di log/evaldata_*; gambar salah disimpan untuk dicek.

  Setelah jendela video ditutup (Q), analisis dijalankan otomatis
  (confidence.py) dan gambar hasilnya dibuka. Analisis bisa juga dijalankan
  sendiri:  python3 confidence.py [log/deteksi_<stamp>.csv]

  Class diambil OTOMATIS dari metadata model, tidak perlu ubah kode.
  (Model harus diekspor dari Ultralytics YOLOv8/v5u/11: output [1, 4+nc, N].)

Alur uji:
  1. Pilih dulu class yang mau diuji (ketik nomor di terminal).
  2. Tunjukkan HANYA objek itu ke kamera. Kumpulkan >= 30 frame per objek.
  3. Ganti objek kapan saja dengan tombol angka (di jendela video).

Tombol (jendela video otomatis difokuskan; kalau tidak merespons, klik sekali):
  1..9 = ganti objek yang ditunjukkan / difokuskan (urut sesuai class model)
  0    = KOSONG: tidak ada objek di kamera (cek false positive;
         di mode ini semua class dideteksi)
  P    = pause / lanjut (saat pause tidak ada log)
  Q    = keluar (Esc juga bisa)
  Huruf besar/kecil sama saja (Caps Lock aman).

Log (folder log/):
  log_<stamp>.csv     -> frame, waktu_detik, objek_ditunjukkan
  meta_<stamp>.csv    -> objek, frame_dicatat, frame_dilewati (dibaca confidence.py)
  (log_<stamp>.csv juga memuat latensi_ms tiap frame)
  deteksi_<stamp>.csv -> frame, waktu_detik, objek_ditunjukkan,
                         kelas_terdeteksi, confidence

Akurasi pengujian:
  - Setelah ganti objek / lanjut dari pause ada MASA SIAP (GRACE_FRAME frame)
    yang tidak dicatat, jadi saat tangan masih memindahkan objek tidak
    dihitung sebagai "gagal terdeteksi".
  - OTOMATIS BERHENTI kalau kamera kosong (tidak ada deteksi apa pun) lebih
    dari MAX_JEDA_FRAME frame, mis. saat tanganmu mengambil/mengganti bola.
    Frame saat itu tidak dicatat, dan pencatatan lanjut sendiri begitu ada
    objek lagi. Jeda singkat (lebih pendek dari MAX_JEDA_FRAME) tetap dicatat
    sebagai "tidak terdeteksi", supaya kegagalan model yang sesungguhnya tidak
    hilang. Tidak berlaku di mode 0 (kosong).
  - Model selalu mendeteksi SEMUA class untuk log (supaya salah-kenali
    kelihatan di analisis), tapi layar hanya menampilkan class fokus.

"""

import ast
import csv
import os
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

# ==========================================
# KONFIGURASI
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_DEFAULT = "best.onnx"
EKSTENSI_MODEL = "*.onnx"
FOLDER_LOG = BASE_DIR / "log"
JUDUL_JENDELA = "Uji Deteksi Interaktif"

# Daftar class (tombol 1, 2, 3, ...) diambil otomatis dari model.
LABEL_TIDAK_ADA = "tidak ada objek"   # harus sama dengan confidence.py

# --- Kamera ---
CAMERA_INDEX = 0
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
WARMUP_FRAMES = 15
MAX_GAGAL_BACA = 30

# --- Model ---
IMGSZ = 640                 # cadangan, hanya dipakai kalau input ONNX bersifat dinamis
CONF_MINIMAL = 0.25         # rendah, biar deteksi lemah & false positive kelihatan
IOU_NMS = 0.7               # sama dengan default Ultralytics
MAX_DET = 20
PROVIDER = ["CPUExecutionProvider"]   # tambahkan "CUDAExecutionProvider" di depan kalau pakai GPU

# --- Akurasi pengujian ---
GRACE_FRAME = 15            # frame "masa siap" setelah ganti objek / lanjut pause
AUTO_BERHENTI_TANPA_OBJEK = True   # berhenti mencatat saat kamera kosong
MAX_JEDA_FRAME = 15         # kosong lebih lama dari ini = dianggap objek diambil
SAMPEL_TARGET = 30          # sama dengan MIN_FRAME_SAMPEL di confidence.py

FLUSH_SETIAP = 15           # tulis log ke disk tiap N frame

# --- Log lama ---
HAPUS_LOG_LAMA = False      # True = hapus log sesi sebelumnya tiap program dijalankan.
                            # Default False supaya hasil model A tidak hilang saat menguji model B.
POLA_LOG_LAMA = ("log_*.csv", "deteksi_*.csv", "meta_*.csv", "ringkasan_*.csv",
                 "sapuan_*.csv", "analisis_*.png")
BUKA_GAMBAR = True   # buka gambar hasil analisis otomatis setelah selesai (Windows)
EKSTENSI_GAMBAR = {".jpg", ".jpeg", ".png", ".bmp"}   # untuk --eval-dataset

# --- Evaluasi dataset uji (--eval-dataset) ---
EVAL_CONF = 0.25            # threshold kerja untuk P/R/F1 + confusion matrix (bisa diganti --conf)
EVAL_IOU_COCOK = 0.5        # IoU minimal supaya kotak prediksi dihitung cocok dengan label
EVAL_AMBANG_YAKIN = 0.90    # precision DAN recall >= ini -> YAKIN
EVAL_AMBANG_KURANG = 0.75   # precision ATAU recall < ini -> KURANG YAKIN
EVAL_MIN_KOTAK = 30         # label per class di bawah ini = sampel sedikit
EVAL_MAKS_GAMBAR_ERROR = 100   # maks gambar salah (FN/FP) yang disimpan untuk dicek manual

# ==========================================
# FUNGSI BANTU
# ==========================================


def pilih_model():
    """Tentukan file model: argumen > pilihan dari daftar .onnx > best.onnx."""
    if len(sys.argv) > 1:
        arg = Path(sys.argv[1]).expanduser()
        for kandidat in (arg, Path.cwd() / arg, BASE_DIR / arg):
            if kandidat.is_file():
                return kandidat.resolve()
        return arg

    daftar = sorted(BASE_DIR.glob(EKSTENSI_MODEL))
    if len(daftar) <= 1:
        return daftar[0] if daftar else BASE_DIR / MODEL_DEFAULT

    default = next(
        (i for i, f in enumerate(daftar, 1) if f.name == MODEL_DEFAULT), 1
    )
    print("Model (.onnx) yang ditemukan:")
    for i, f in enumerate(daftar, 1):
        print(f"  {i}. {f.name}" + ("  [default]" if i == default else ""))
    while True:
        try:
            pilih = input(f"Pilih model (Enter = {default}): ").strip()
        except (EOFError, KeyboardInterrupt):
            raise SystemExit("\nDibatalkan.")
        if not pilih:
            return daftar[default - 1]
        if pilih.isdigit() and 1 <= int(pilih) <= len(daftar):
            return daftar[int(pilih) - 1]
        print("Nomor tidak valid, coba lagi.")


def buka_kamera():
    if sys.platform.startswith("win"):
        cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


class KameraThread:
    """Baca kamera di thread terpisah, selalu simpan frame TERBARU.
    Tanpa ini, saat inferensi lambat frame menumpuk di buffer kamera sehingga
    gambar di layar tertinggal (lag) dan tidak sesuai dengan kondisi nyata."""

    def __init__(self, cap):
        self.cap = cap
        self.lock = threading.Lock()
        self.frame = None
        self.id = 0
        self.berjalan = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        gagal = 0
        while self.berjalan:
            ok, f = self.cap.read()
            if not ok:
                gagal += 1
                if gagal >= MAX_GAGAL_BACA:
                    print("Gagal membaca frame kamera berulang kali, berhenti.")
                    self.berjalan = False
                    return
                time.sleep(0.01)
                continue
            gagal = 0
            with self.lock:
                self.frame = f
                self.id += 1

    def ambil(self):
        with self.lock:
            return self.id, self.frame

    def berhenti(self):
        self.berjalan = False
        self.thread.join(timeout=1.0)


def fokuskan_jendela():
    """Bawa jendela video ke depan & beri fokus keyboard (khusus Windows),
    supaya tombol tidak nyasar ke terminal."""
    try:
        cv2.setWindowProperty(JUDUL_JENDELA, cv2.WND_PROP_TOPMOST, 1)
    except cv2.error:
        pass
    if not sys.platform.startswith("win"):
        return
    try:
        import ctypes

        user32 = ctypes.windll.user32
        hwnd = user32.FindWindowW(None, JUDUL_JENDELA)
        if hwnd:
            user32.keybd_event(0x12, 0, 0, 0)       # tekan Alt (trik izin fokus)
            user32.ShowWindow(hwnd, 9)              # SW_RESTORE
            user32.SetForegroundWindow(hwnd)
            user32.keybd_event(0x12, 0, 0x0002, 0)  # lepas Alt
    except Exception:
        pass



class DetektorONNX:
    """Pengganti YOLO(...).predict(...) dari Ultralytics.
    Langkah sama: letterbox -> inferensi -> filter conf -> NMS per class -> max_det.
    Hasil deteksi: array (N, 6) = [x1, y1, x2, y2, conf, id_class] (piksel frame asli)."""

    def __init__(self, path):
        self.sesi = ort.InferenceSession(str(path), providers=PROVIDER)
        masuk = self.sesi.get_inputs()[0]
        self.nama_input = masuk.name
        h, w = masuk.shape[2], masuk.shape[3]
        self.h = h if isinstance(h, int) else IMGSZ
        self.w = w if isinstance(w, int) else IMGSZ
        self.names = self._baca_names()
        self.nc = len(self.names)
        keluar = self.sesi.get_outputs()[0].shape
        print(f"Input model : {self.w}x{self.h} | output: {keluar}")

    def _baca_names(self):
        meta = self.sesi.get_modelmeta().custom_metadata_map
        if "names" not in meta:
            raise SystemExit(
                "ERROR: metadata 'names' tidak ada di model ONNX. "
                "Ekspor ulang dari Ultralytics, atau isi nama class manual."
            )
        names = ast.literal_eval(meta["names"])
        return {int(k): v for k, v in names.items()}

    def _letterbox(self, img):
        h0, w0 = img.shape[:2]
        r = min(self.h / h0, self.w / w0)
        nw, nh = round(w0 * r), round(h0 * r)
        if (nw, nh) != (w0, h0):
            img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        dw, dh = (self.w - nw) / 2, (self.h - nh) / 2
        atas, bawah = round(dh - 0.1), round(dh + 0.1)
        kiri, kanan = round(dw - 0.1), round(dw + 0.1)
        img = cv2.copyMakeBorder(
            img, atas, bawah, kiri, kanan, cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )
        return img, r, kiri, atas

    @staticmethod
    def _nms(kotak, skor, iou_batas):
        x1, y1, x2, y2 = kotak.T
        luas = (x2 - x1) * (y2 - y1)
        urut = skor.argsort()[::-1]
        simpan = []
        while urut.size:
            i = urut[0]
            simpan.append(i)
            if urut.size == 1:
                break
            sisa = urut[1:]
            iw = np.clip(np.minimum(x2[i], x2[sisa]) - np.maximum(x1[i], x1[sisa]), 0, None)
            ih = np.clip(np.minimum(y2[i], y2[sisa]) - np.maximum(y1[i], y1[sisa]), 0, None)
            irisan = iw * ih
            iou = irisan / (luas[i] + luas[sisa] - irisan + 1e-9)
            urut = sisa[iou <= iou_batas]
        return np.array(simpan, dtype=int)

    def predict(self, frame, conf=CONF_MINIMAL, iou=IOU_NMS, max_det=MAX_DET):
        h0, w0 = frame.shape[:2]
        img, r, pad_x, pad_y = self._letterbox(frame)
        blob = img[:, :, ::-1].transpose(2, 0, 1)                     # BGR->RGB, HWC->CHW
        blob = np.ascontiguousarray(blob[None], dtype=np.float32) / 255.0

        out = self.sesi.run(None, {self.nama_input: blob})[0][0]       # (4+nc, N)
        if out.shape[0] == 4 + self.nc:
            out = out.T                                                # (N, 4+nc)

        skor_kelas = out[:, 4:]
        id_kelas = skor_kelas.argmax(axis=1)
        skor = skor_kelas[np.arange(len(out)), id_kelas]
        ok = skor > conf
        if not ok.any():
            return np.zeros((0, 6), dtype=np.float32)
        out, id_kelas, skor = out[ok], id_kelas[ok], skor[ok]

        # xywh (piksel input model) -> xyxy (piksel frame asli)
        cx, cy, bw, bh = out[:, 0], out[:, 1], out[:, 2], out[:, 3]
        kotak = np.stack(
            [cx - bw / 2 - pad_x, cy - bh / 2 - pad_y,
             cx + bw / 2 - pad_x, cy + bh / 2 - pad_y], axis=1,
        ) / r
        kotak[:, [0, 2]] = kotak[:, [0, 2]].clip(0, w0)
        kotak[:, [1, 3]] = kotak[:, [1, 3]].clip(0, h0)

        # NMS per class (geser kotak tiap class supaya tidak saling menekan)
        simpan = self._nms(kotak + id_kelas[:, None] * 7680.0, skor, iou)[:max_det]
        return np.concatenate(
            [kotak[simpan], skor[simpan, None], id_kelas[simpan, None]], axis=1
        ).astype(np.float32)


_WARNA = [(0, 0, 255), (255, 128, 0), (0, 200, 0), (200, 0, 200),
          (0, 200, 200), (255, 0, 0), (128, 128, 0), (0, 128, 255), (128, 0, 255)]


def gambar_deteksi(frame, dets, names):
    """Gambar kotak + label (pengganti hasil.plot())."""
    tampilan = frame.copy()
    for x1, y1, x2, y2, conf, cid in dets:
        cid = int(cid)
        warna = _WARNA[cid % len(_WARNA)]
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(tampilan, p1, p2, warna, 2)
        teks = f"{names[cid]} {conf:.2f}"
        (tw, th), dasar = cv2.getTextSize(teks, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        y_atas = max(p1[1] - th - dasar - 2, 0)
        cv2.rectangle(tampilan, (p1[0], y_atas), (p1[0] + tw + 2, y_atas + th + dasar + 2), warna, -1)
        cv2.putText(tampilan, teks, (p1[0] + 1, y_atas + th + 1),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return tampilan


# ==========================================
# BACA GAMBAR + LABEL (dipakai --eval-dataset)
# ==========================================

def baca_gambar(path):
    """Baca gambar, aman untuk path berspasi / non-ASCII."""
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def cari_label(gambar):
    sama = gambar.with_suffix(".txt")
    if sama.is_file():
        return sama
    bagian = list(gambar.parts)
    for i in range(len(bagian) - 1, -1, -1):
        if bagian[i].lower() == "images":
            bagian[i] = "labels"
            alt = Path(*bagian).with_suffix(".txt")
            if alt.is_file():
                return alt
    return None


# ==========================================
# EVALUASI DATASET UJI (mAP, precision, recall)
# ==========================================
# Pelengkap uji kamera: ukur model pada gambar berlabel yang TIDAK dipakai training.
# Murni numpy (tanpa ultralytics). Metodenya mengikuti COCO/Ultralytics: kotak prediksi
# dicocokkan ke label per class pada IoU 0.50..0.95, AP = luas kurva precision-recall.

IOU_AP = np.linspace(0.5, 0.95, 10)


def wilson_batas(k, n, z=1.96):
    """Interval kepercayaan 95% (Wilson) untuk proporsi k dari n. -> (bawah, atas)."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    pusat = (p + z * z / (2 * n)) / d
    sisi = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(float(pusat - sisi), 0.0), min(float(pusat + sisi), 1.0)


def iou_matriks(a, b):
    """a: (n,4), b: (m,4) format xyxy -> IoU (n,m)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    iw = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    irisan = iw * ih
    la = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    lb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return irisan / (la[:, None] + lb[None, :] - irisan + 1e-9)


def cocok_per_class(pred_box, gt_box):
    """Satu gambar, satu class. pred_box HARUS sudah urut skor menurun.
    Hasil tp (n_pred, 10) bool: prediksi cocok dengan label pada tiap IoU 0.50..0.95.
    Satu label hanya boleh dipakai satu prediksi."""
    tp = np.zeros((len(pred_box), len(IOU_AP)), dtype=bool)
    if len(pred_box) == 0 or len(gt_box) == 0:
        return tp
    iou = iou_matriks(pred_box, gt_box)
    for k, batas in enumerate(IOU_AP):
        terpakai = np.zeros(len(gt_box), dtype=bool)
        for i in range(len(pred_box)):
            kandidat = np.where(terpakai, -1.0, iou[i])
            j = int(kandidat.argmax())
            if kandidat[j] >= batas:
                tp[i, k] = True
                terpakai[j] = True
    return tp


def hitung_ap(tp, skor, n_gt):
    """tp (n,10) bool, skor (n,), n_gt = jumlah label. -> AP per IoU (10,).
    Interpolasi 101 titik gaya COCO. Beda kecil dengan angka mAP Ultralytics: di sini recall yang
    tidak tercapai dihitung precision 0 (Ultralytics menyambungnya dengan garis miring, jadi
    angkanya bisa sedikit lebih tinggi kalau recall tidak penuh)."""
    ap = np.zeros(tp.shape[1])
    if n_gt == 0 or len(skor) == 0:
        return ap
    tp = tp[np.argsort(-skor, kind="stable")]
    x = np.linspace(0, 1, 101)
    for k in range(tp.shape[1]):
        tpc = np.cumsum(tp[:, k])
        fpc = np.cumsum(~tp[:, k])
        rec = np.concatenate([[0.0], tpc / n_gt])
        pre = np.concatenate([[1.0], tpc / (tpc + fpc)])
        pre = np.flip(np.maximum.accumulate(np.flip(pre)))
        y = np.interp(x, rec, pre, right=0.0)   # recall di atas yang dicapai model: precision 0
        ap[k] = float(((y[1:] + y[:-1]) / 2 * np.diff(x)).sum())
    return ap


def cocok_semua_class(pred_box, pred_skor, pred_cls, gt_box, gt_cls, iou_batas):
    """Pencocokan TANPA memandang class (untuk confusion matrix dan gambar salah).
    -> (pasangan [(id_gt, id_pred)], fp [id_pred tanpa label], fn [id_gt tanpa prediksi])."""
    iou = iou_matriks(pred_box, gt_box)
    terpakai = np.zeros(len(gt_box), dtype=bool)
    pasangan, fp = [], []
    for i in np.argsort(-pred_skor, kind="stable"):
        if len(gt_box) == 0:
            fp.append(int(i))
            continue
        kandidat = np.where(terpakai, -1.0, iou[i])
        j = int(kandidat.argmax())
        if kandidat[j] >= iou_batas:
            terpakai[j] = True
            pasangan.append((j, int(i)))
        else:
            fp.append(int(i))
    fn = [j for j in range(len(gt_box)) if not terpakai[j]]
    return pasangan, fp, fn


def baca_label_yolo(path, w, h):
    """File label YOLO -> (id_class (n,), kotak xyxy piksel (n,4)). Baris selain 5 kolom dilewati."""
    ids, kotak = [], []
    for baris in path.read_text(encoding="utf-8").splitlines():
        b = baris.split()
        if len(b) != 5:
            continue
        try:
            cid = int(float(b[0]))
            cx, cy, bw, bh = (float(v) for v in b[1:5])
        except ValueError:
            continue
        ids.append(cid)
        kotak.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
    return np.array(ids, dtype=int), np.array(kotak, dtype=np.float32).reshape(-1, 4)


def vonis_eval(n_gt, presisi, recall, tp, n_pred):
    """YAKIN hanya kalau BATAS BAWAH interval 95% precision dan recall sudah >= ambang
    (jadi sampel sedikit tidak bisa langsung YAKIN). KURANG YAKIN kalau nilai titiknya sudah di bawah."""
    if n_gt == 0:
        return "TIDAK ADA LABEL"
    if recall < EVAL_AMBANG_KURANG or (n_pred > 0 and presisi < EVAL_AMBANG_KURANG):
        return "KURANG YAKIN"
    rec_bawah = wilson_batas(tp, n_gt)[0]
    pre_bawah = wilson_batas(tp, n_pred)[0] if n_pred else 0.0
    if rec_bawah >= EVAL_AMBANG_YAKIN and pre_bawah >= EVAL_AMBANG_YAKIN:
        return "YAKIN"
    return "CUKUP"


def evaluasi_dataset(args):
    import argparse

    pa = argparse.ArgumentParser(
        prog="deteksi.py --eval-dataset",
        description="Ukur mAP/precision/recall model .onnx pada gambar berlabel (format YOLO).",
    )
    pa.add_argument("folder", help="folder gambar + label .txt (sefolder, atau images/ <-> labels/)")
    pa.add_argument("classes", nargs="?", help="classes.txt (opsional; dicocokkan dengan class model)")
    pa.add_argument("--model", help=f"file .onnx (default: {MODEL_DEFAULT} di folder program)")
    pa.add_argument("--conf", type=float, default=EVAL_CONF, help=f"threshold kerja (default {EVAL_CONF})")
    a = pa.parse_args(args)

    folder = Path(a.folder).expanduser().resolve()
    if not folder.is_dir():
        raise SystemExit(f"Folder tidak ditemukan: {folder}")
    path_model = Path(a.model).expanduser() if a.model else BASE_DIR / MODEL_DEFAULT
    if not path_model.is_file():
        raise SystemExit(f"Model tidak ditemukan: {path_model}")
    model = DetektorONNX(path_model)
    nama_class = [model.names[i] for i in sorted(model.names)]
    nc = len(nama_class)

    # Urutan class di label HARUS sama dengan model, kalau tidak hasilnya diam-diam salah.
    berkas = Path(a.classes) if a.classes else next(
        (k for k in (folder / "classes.txt", folder.parent / "classes.txt",
                     folder / "labels" / "classes.txt", folder.parent / "labels" / "classes.txt")
         if k.is_file()), None)
    if berkas is not None:
        if not berkas.is_file():
            raise SystemExit(f"File class tidak ditemukan: {berkas}")
        nama_label = [l.strip() for l in berkas.read_text(encoding="utf-8").splitlines() if l.strip()]
        if nama_label != nama_class:
            raise SystemExit(
                f"Class di {berkas.name} {nama_label} BEDA dengan class model {nama_class}.\n"
                "Samakan urutannya dulu, kalau tidak id class label tidak cocok dengan model."
            )
    else:
        print("(classes.txt tidak ketemu, id class label dianggap sama urutannya dengan model)")

    print("PERHATIAN: pakai gambar yang TIDAK dipakai saat training. Gambar training/validasi")
    print("membuat hasil terlalu bagus dan tidak mewakili kondisi lapangan.\n")

    gambar_semua = sorted(p for p in folder.rglob("*") if p.suffix.lower() in EKSTENSI_GAMBAR)
    if not gambar_semua:
        raise SystemExit("Tidak ada gambar di folder itu.")

    per_class = {c: {"tp": [], "skor": [], "n_gt": 0} for c in range(nc)}
    data = []   # per gambar: (path, pred_box, pred_skor, pred_cls, gt_box, gt_cls)
    tanpa_label = 0
    for no, gbr in enumerate(gambar_semua, 1):
        lab = cari_label(gbr)
        if lab is None:
            tanpa_label += 1
            continue
        img = baca_gambar(gbr)
        if img is None:
            print(f"(gambar rusak, dilewati: {gbr.name})")
            continue
        h, w = img.shape[:2]
        gt_cls, gt_box = baca_label_yolo(lab, w, h)
        if len(gt_cls) and (gt_cls.min() < 0 or gt_cls.max() >= nc):
            raise SystemExit(f"{lab}: id class di luar 0..{nc - 1}. Cek classes.txt / label.")
        det = model.predict(img, conf=0.001, iou=IOU_NMS, max_det=300)   # conf rendah: perlu untuk kurva AP
        p_box, p_skor, p_cls = det[:, :4], det[:, 4], det[:, 5].astype(int)
        for c in range(nc):
            m = p_cls == c
            urut = np.argsort(-p_skor[m], kind="stable")
            tp = cocok_per_class(p_box[m][urut], gt_box[gt_cls == c])
            per_class[c]["tp"].append(tp)
            per_class[c]["skor"].append(p_skor[m][urut])
            per_class[c]["n_gt"] += int((gt_cls == c).sum())
        data.append((gbr, p_box, p_skor, p_cls, gt_box, gt_cls))
        if no % 50 == 0:
            print(f"  ...{no}/{len(gambar_semua)} gambar")

    if not data:
        raise SystemExit("Tidak ada gambar yang punya file label. Cek letak file .txt-nya.")
    for c in range(nc):
        d = per_class[c]
        d["tp"] = np.concatenate(d["tp"]) if d["tp"] else np.zeros((0, len(IOU_AP)), bool)
        d["skor"] = np.concatenate(d["skor"]) if d["skor"] else np.zeros(0)
    print(f"Gambar dievaluasi: {len(data)} (tanpa file label, dilewati: {tanpa_label})")

    # ---------- AP ----------
    ap = {c: hitung_ap(per_class[c]["tp"], per_class[c]["skor"], per_class[c]["n_gt"]) for c in range(nc)}

    # ---------- SAPUAN THRESHOLD (precision/recall/F1 pada IoU 0.5) ----------
    ambang = np.round(np.arange(0.05, 0.96, 0.05), 2)

    def prf(c, t):
        d = per_class[c]
        pilih = d["skor"] >= t
        tp = int(d["tp"][pilih, 0].sum())
        n_pred = int(pilih.sum())
        pre = tp / n_pred if n_pred else 0.0
        rec = tp / d["n_gt"] if d["n_gt"] else 0.0
        f1 = 2 * pre * rec / (pre + rec) if pre + rec else 0.0
        return tp, n_pred, pre, rec, f1

    ada_gt = [c for c in range(nc) if per_class[c]["n_gt"] > 0]
    f1_makro = [float(np.mean([prf(c, t)[4] for c in ada_gt])) if ada_gt else 0.0 for t in ambang]
    # Kalau banyak threshold sama bagusnya, ambil yang di TENGAH plateau (bukan ujung yang rawan).
    kandidat_t = ambang[np.array(f1_makro) >= max(f1_makro) - 1e-9]
    t_terbaik = float(kandidat_t[len(kandidat_t) // 2])

    # ---------- TABEL PER CLASS ----------
    print(f"\n=== A. HASIL PER CLASS (threshold kerja {a.conf:.2f}, IoU cocok {EVAL_IOU_COCOK:.2f}) ===")
    print(f"{'Class':<10}{'Label':>7}{'AP50':>8}{'AP50-95':>9}{'Precision':>11}{'Recall':>9}{'F1':>7}{'TP':>6}{'FP':>6}{'FN':>6}  Vonis")
    baris_csv = []
    for c in range(nc):
        tp, n_pred, pre, rec, f1 = prf(c, a.conf)
        n_gt = per_class[c]["n_gt"]
        v = vonis_eval(n_gt, pre, rec, tp, n_pred)
        cat = "  (SAMPEL SEDIKIT)" if 0 < n_gt < EVAL_MIN_KOTAK else ""
        print(f"{nama_class[c]:<10}{n_gt:>7}{ap[c][0]:>8.3f}{ap[c].mean():>9.3f}{pre:>11.3f}{rec:>9.3f}{f1:>7.3f}"
              f"{tp:>6}{n_pred - tp:>6}{n_gt - tp:>6}  {v}{cat}")
        baris_csv.append([nama_class[c], n_gt, f"{ap[c][0]:.4f}", f"{ap[c].mean():.4f}", f"{pre:.4f}",
                          f"{rec:.4f}", f"{f1:.4f}", tp, n_pred - tp, n_gt - tp, v])
    if ada_gt:
        print(f"{'RATA2':<10}{sum(per_class[c]['n_gt'] for c in ada_gt):>7}"
              f"{np.mean([ap[c][0] for c in ada_gt]):>8.3f}{np.mean([ap[c].mean() for c in ada_gt]):>9.3f}"
              "   <- mAP50 dan mAP50-95")
    print(f"Batas: YAKIN = batas bawah interval 95% precision & recall >= {EVAL_AMBANG_YAKIN:.2f} | "
          f"KURANG YAKIN = precision atau recall < {EVAL_AMBANG_KURANG:.2f}")
    print(f"Threshold dengan F1 rata2 terbaik: {t_terbaik:.2f} (F1 {max(f1_makro):.3f})"
          + ("" if abs(t_terbaik - a.conf) < 1e-9 else f"  -> coba jalankan lagi dengan --conf {t_terbaik:.2f}"))

    # ---------- CONFUSION MATRIX pada threshold kerja ----------
    cm = np.zeros((nc + 1, nc + 1), dtype=int)   # baris: asli (+ "tidak ada objek"), kolom: hasil (+ "tidak terdeteksi")
    gambar_salah = []
    for gbr, p_box, p_skor, p_cls, gt_box, gt_cls in data:
        pilih = p_skor >= a.conf
        pasangan, fp, fn = cocok_semua_class(p_box[pilih], p_skor[pilih], p_cls[pilih], gt_box, gt_cls, EVAL_IOU_COCOK)
        for j, i in pasangan:
            cm[gt_cls[j], p_cls[pilih][i]] += 1
        for i in fp:
            cm[nc, p_cls[pilih][i]] += 1
        for j in fn:
            cm[gt_cls[j], nc] += 1
        salah_kelas = [(j, i) for j, i in pasangan if gt_cls[j] != p_cls[pilih][i]]
        if fp or fn or salah_kelas:
            gambar_salah.append((gbr, p_box[pilih], p_skor[pilih], p_cls[pilih], gt_box, gt_cls, pasangan, fp, fn))
    kolom = nama_class + ["(tdk terdeteksi)"]
    baris_nama = nama_class + ["(tdk ada objek)"]
    print(f"\n=== B. CONFUSION MATRIX (jumlah kotak, threshold {a.conf:.2f}; baris = objek asli) ===")
    print(f"{'':<18}" + "".join(f"{k:>18}" for k in kolom))
    for i, nama in enumerate(baris_nama):
        print(f"{nama:<18}" + "".join(f"{cm[i, j]:>18}" for j in range(nc + 1)))

    # ---------- SAPUAN (tabel ringkas) ----------
    print("\n=== C. SAPUAN THRESHOLD (rata2 semua class, IoU 0.5) ===")
    print(f"{'Threshold':<11}{'Precision':>10}{'Recall':>9}{'F1 rata2':>10}")
    baris_sapuan = []
    for t, f in zip(ambang, f1_makro):
        pr = [prf(c, t) for c in ada_gt]
        pre_r = float(np.mean([x[2] for x in pr])) if pr else 0.0
        rec_r = float(np.mean([x[3] for x in pr])) if pr else 0.0
        baris_sapuan.append([f"{t:.2f}", f"{pre_r:.4f}", f"{rec_r:.4f}", f"{f:.4f}"])
        if round(t * 100) % 10 == 5 or abs(t - t_terbaik) < 1e-9 or abs(t - a.conf) < 1e-9:
            tanda = "  <- terbaik" if abs(t - t_terbaik) < 1e-9 else ""
            print(f"{t:<11.2f}{pre_r:>10.3f}{rec_r:>9.3f}{f:>10.3f}{tanda}")

    # ---------- SIMPAN ----------
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + "".join(
        c if c.isalnum() or c in "-_" else "-" for c in path_model.stem)
    FOLDER_LOG.mkdir(parents=True, exist_ok=True)
    path_csv = FOLDER_LOG / f"evaldata_{stamp}.csv"
    with open(path_csv, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["class", "jumlah_label", "ap50", "ap50_95", "precision", "recall", "f1", "tp", "fp", "fn", "vonis"])
        wr.writerows(baris_csv)
    path_sapuan = FOLDER_LOG / f"evaldata_sapuan_{stamp}.csv"
    with open(path_sapuan, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["threshold", "precision_rata2", "recall_rata2", "f1_rata2"])
        wr.writerows(baris_sapuan)
    print(f"\nTabel disimpan : {path_csv}\n                 {path_sapuan}")

    if gambar_salah:
        folder_salah = FOLDER_LOG / f"evaldata_salah_{stamp}"
        folder_salah.mkdir(parents=True, exist_ok=True)
        for gbr, pb, ps, pc, gb, gc, pasangan, fp, fn in gambar_salah[:EVAL_MAKS_GAMBAR_ERROR]:
            img = baca_gambar(gbr)
            if img is None:
                continue
            for j in fn:   # label yang tidak ketemu = merah
                p1, p2 = (int(gb[j][0]), int(gb[j][1])), (int(gb[j][2]), int(gb[j][3]))
                cv2.rectangle(img, p1, p2, (0, 0, 255), 2)
                cv2.putText(img, f"FN {nama_class[gc[j]]}", (p1[0], max(p1[1] - 6, 14)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            for i in fp:   # prediksi tanpa label = kuning
                p1, p2 = (int(pb[i][0]), int(pb[i][1])), (int(pb[i][2]), int(pb[i][3]))
                cv2.rectangle(img, p1, p2, (0, 200, 255), 2)
                cv2.putText(img, f"FP {nama_class[pc[i]]} {ps[i]:.2f}", (p1[0], max(p1[1] - 6, 14)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
            for j, i in pasangan:   # kotak cocok tapi class salah = oranye
                if gc[j] != pc[i]:
                    p1, p2 = (int(pb[i][0]), int(pb[i][1])), (int(pb[i][2]), int(pb[i][3]))
                    cv2.rectangle(img, p1, p2, (0, 128, 255), 2)
                    cv2.putText(img, f"SALAH {nama_class[gc[j]]}->{nama_class[pc[i]]}", (p1[0], max(p1[1] - 6, 14)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 128, 255), 2)
            ok, buf = cv2.imencode(".jpg", img)
            if ok:
                (folder_salah / f"{gbr.stem}.jpg").write_bytes(buf.tobytes())
        print(f"Gambar salah   : {folder_salah}  ({min(len(gambar_salah), EVAL_MAKS_GAMBAR_ERROR)} dari "
              f"{len(gambar_salah)}; merah=label terlewat, kuning=prediksi tanpa label, oranye=class tertukar)")
        print("Buka dan cek manual: kadang yang salah justru labelnya, bukan modelnya.")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 4.8))
        for c in ada_gt:
            d = per_class[c]
            u = np.argsort(-d["skor"], kind="stable")
            tpc = np.cumsum(d["tp"][u, 0])
            ax1.plot(tpc / d["n_gt"], tpc / np.maximum(np.arange(1, len(u) + 1), 1),
                     label=f"{nama_class[c]} AP50={ap[c][0]:.2f}")
        ax1.set_xlim(0, 1.02); ax1.set_ylim(0, 1.05)
        ax1.set_xlabel("Recall"); ax1.set_ylabel("Precision"); ax1.set_title("Kurva precision-recall (IoU 0.5)")
        ax1.legend(); ax1.grid(alpha=0.3)
        ax2.plot(ambang, f1_makro, marker="o")
        ax2.axvline(t_terbaik, color="#1D9E75", linestyle="--", linewidth=1)
        ax2.set_xlabel("Threshold confidence"); ax2.set_ylabel("F1 rata2 class")
        ax2.set_title(f"F1 vs threshold (terbaik {t_terbaik:.2f})"); ax2.grid(alpha=0.3)
        norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100
        ax3.imshow(norm, cmap="Blues", vmin=0, vmax=100)
        ax3.set_xticks(range(nc + 1)); ax3.set_xticklabels(kolom, rotation=30, ha="right", fontsize=8)
        ax3.set_yticks(range(nc + 1)); ax3.set_yticklabels(baris_nama, fontsize=8)
        for i in range(nc + 1):
            for j in range(nc + 1):
                ax3.text(j, i, f"{norm[i, j]:.0f}%", ha="center", va="center",
                         color="white" if norm[i, j] > 55 else "black", fontsize=8)
        ax3.set_title(f"Confusion matrix (% per baris, thr {a.conf:.2f})")
        plt.tight_layout()
        path_png = FOLDER_LOG / f"evaldata_{stamp}.png"
        plt.savefig(path_png, dpi=150)
        plt.close(fig)
        print(f"Gambar grafik  : {path_png}")
    except ImportError:
        print("(matplotlib tidak ada, grafik dilewati)")


def jalankan_deteksi():
    """Uji deteksi lewat kamera. Mengembalikan (path log deteksi, stamp)."""
    # ==========================================
    # LOAD MODEL
    # ==========================================

    PATH_MODEL = pilih_model()
    if not PATH_MODEL.is_file():
        raise FileNotFoundError(
            f"Model tidak ditemukan: {PATH_MODEL}\n"
            "Taruh file .onnx di folder yang sama dengan deteksi.py, "
            "atau jalankan: python3 deteksi.py lokasi/model.onnx"
        )

    print(f"Memuat model ONNX: {PATH_MODEL.name}")
    try:
        model = DetektorONNX(PATH_MODEL)
    except Exception as e:
        print(f"ERROR memuat model: {e}")
        print("Coba update dulu: pip install -U onnxruntime")
        raise SystemExit(1)

    names = model.names  # {0: 'bola merah', ...}
    nama_ke_id = {v: k for k, v in names.items()}
    print("Kelas yang dikenal model:", names)

    # Daftar objek uji = semua class model, urut sesuai id (maks 9 karena tombol 1-9)
    OBJEK_UJI = [names[i] for i in sorted(names)]
    if len(OBJEK_UJI) > 9:
        print(f"(Peringatan: model punya {len(OBJEK_UJI)} class, hanya 9 pertama "
              "yang bisa dipilih lewat tombol angka.)")
        OBJEK_UJI = OBJEK_UJI[:9]
    if LABEL_TIDAK_ADA in OBJEK_UJI:
        raise ValueError(f"Nama class tidak boleh sama dengan '{LABEL_TIDAK_ADA}'.")

    # Pemanasan: inferensi pertama biasanya lambat, lakukan sekali di awal
    model.predict(np.zeros((CAMERA_HEIGHT, CAMERA_WIDTH, 3), dtype=np.uint8))

    # tombol -> nama objek
    tombol_label = {ord(str(i)): n for i, n in enumerate(OBJEK_UJI, start=1)}
    tombol_label[ord("0")] = LABEL_TIDAK_ADA

    petunjuk = f"1-{len(OBJEK_UJI)} ganti objek | 0 kosong | P pause | Q keluar"

    # ==========================================
    # PILIH CLASS AWAL
    # ==========================================

    print("\nPilih objek yang mau diuji dulu:")
    for i, n in enumerate(OBJEK_UJI, start=1):
        print(f"  {i}. {n}")
    print("  0. tidak ada objek (cek false positive)")

    label = None
    while label is None:
        try:
            pilih = input("Masukkan nomor: ").strip()
        except (EOFError, KeyboardInterrupt):
            raise SystemExit("\nDibatalkan.")
        if len(pilih) == 1 and ord(pilih) in tombol_label:
            label = tombol_label[ord(pilih)]
        else:
            print("Nomor tidak valid, coba lagi.")
    print(f"Mulai dengan: {label}")

    # ==========================================
    # BUKA KAMERA
    # ==========================================

    print("\nMembuka kamera...")
    cap = buka_kamera()
    if cap is None:
        print("ERROR: Kamera tidak dapat dibuka.")
        print("Coba tutup aplikasi lain yang memakai kamera, atau ganti CAMERA_INDEX.")
        raise SystemExit(1)

    for _ in range(WARMUP_FRAMES):
        cap.read()

    # ==========================================
    # FILE LOG
    # ==========================================

    FOLDER_LOG.mkdir(parents=True, exist_ok=True)

    # Hapus log lama (hanya file hasil program ini/analisis, bukan isi folder lain).
    # Dilakukan setelah kamera berhasil dibuka, jadi kalau start gagal log lama aman.
    if HAPUS_LOG_LAMA:
        terhapus = gagal_hapus = 0
        for pola in POLA_LOG_LAMA:
            for f in FOLDER_LOG.glob(pola):
                try:
                    f.unlink()
                    terhapus += 1
                except OSError:
                    gagal_hapus += 1
        if terhapus or gagal_hapus:
            print(f"Log lama dihapus: {terhapus} file", end="")
            print(f" ({gagal_hapus} gagal, mungkin sedang dibuka di program lain)"
                  if gagal_hapus else "")

    nama_model = "".join(
        c if c.isalnum() or c in "-_" else "-" for c in PATH_MODEL.stem
    )
    stamp = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{nama_model}"
    nama_log = FOLDER_LOG / f"log_{stamp}.csv"
    nama_deteksi = FOLDER_LOG / f"deteksi_{stamp}.csv"
    nama_meta = FOLDER_LOG / f"meta_{stamp}.csv"

    file_log = open(nama_log, "w", newline="", encoding="utf-8")
    penulis = csv.writer(file_log)
    penulis.writerow(["frame", "waktu_detik", "objek_ditunjukkan", "latensi_ms"])

    file_deteksi = open(nama_deteksi, "w", newline="", encoding="utf-8")
    penulis_deteksi = csv.writer(file_deteksi)
    penulis_deteksi.writerow(
        ["frame", "waktu_detik", "objek_ditunjukkan", "kelas_terdeteksi", "confidence"]
    )
    print("Data dicatat ke:", nama_log, "dan", nama_deteksi)
    print("Kontrol:", petunjuk, "\n")

    # ==========================================
    # LOOP UTAMA
    # ==========================================

    kamera = KameraThread(cap)
    fokus_id = None if label == LABEL_TIDAK_ADA else nama_ke_id[label]
    jumlah = {}              # label -> jumlah frame tercatat
    nomor_frame = 0
    id_terakhir = 0
    grace = GRACE_FRAME      # sisa frame masa siap
    tunggu = AUTO_BERHENTI_TANPA_OBJEK   # True = menunggu objek muncul, tidak mencatat
    buffer_miss = []         # frame kosong yang belum pasti (jeda singkat vs objek diambil)
    dilewati = {}            # label -> jumlah frame yang tidak dicatat karena kamera kosong
    pause = False
    tombol_terakhir = "-"
    t_mulai = time.monotonic()
    t_prev = t_mulai
    fps = 0.0

    cv2.namedWindow(JUDUL_JENDELA, cv2.WINDOW_AUTOSIZE)

    try:
        while True:
            # ---------- TOMBOL (dicek tiap putaran, termasuk saat menunggu frame) ----------
            tombol = cv2.waitKey(1) & 0xFF
            if 65 <= tombol <= 90:          # huruf besar -> kecil (Caps Lock aman)
                tombol += 32
            if tombol != 255:
                tombol_terakhir = chr(tombol) if 32 <= tombol < 127 else str(tombol)
            if tombol in (ord("q"), 27):
                break
            if tombol == ord("p"):
                pause = not pause
                buffer_miss.clear()
                tunggu = AUTO_BERHENTI_TANPA_OBJEK
                if not pause:
                    grace = GRACE_FRAME
                print("Pencatatan di-PAUSE." if pause else "Pencatatan dilanjutkan.")
            elif tombol in tombol_label:
                label = tombol_label[tombol]
                fokus_id = None if label == LABEL_TIDAK_ADA else nama_ke_id[label]
                grace = GRACE_FRAME
                buffer_miss.clear()
                tunggu = AUTO_BERHENTI_TANPA_OBJEK
                print(f"-> Objek ditunjukkan: {label}")

            # ---------- AMBIL FRAME TERBARU ----------
            id_frame, frame = kamera.ambil()
            if frame is None or id_frame == id_terakhir:
                if not kamera.berjalan:
                    break
                time.sleep(0.002)
                continue
            id_terakhir = id_frame
            h_frame = frame.shape[0]

            # Selalu deteksi semua class (untuk log)
            t_inf = time.perf_counter()
            semua = model.predict(frame, conf=CONF_MINIMAL, iou=IOU_NMS, max_det=MAX_DET)
            latensi = round((time.perf_counter() - t_inf) * 1000, 1)
            now = time.monotonic()
            waktu = round(now - t_mulai, 3)

            # ---------- LOG (semua deteksi) ----------
            mencatat = (not pause) and grace == 0
            pakai_auto = AUTO_BERHENTI_TANPA_OBJEK and fokus_id is not None
            if mencatat:
                ada_objek = len(semua) > 0
                tulis = True
                if pakai_auto:
                    if ada_objek:
                        # Objek (ada deteksi) muncul lagi. Kalau jedanya singkat,
                        # frame kosong tadi dicatat sebagai "tidak terdeteksi".
                        for nf, w, lat in buffer_miss:
                            penulis.writerow([nf, w, label, lat])
                        jumlah[label] = jumlah.get(label, 0) + len(buffer_miss)
                        buffer_miss.clear()
                        tunggu = False
                    else:
                        tulis = False
                        if tunggu:
                            dilewati[label] = dilewati.get(label, 0) + 1
                        else:
                            buffer_miss.append((nomor_frame, waktu, latensi))
                            if len(buffer_miss) >= MAX_JEDA_FRAME:
                                # Kosong terlalu lama: objek diambil, buang jedanya
                                dilewati[label] = (
                                    dilewati.get(label, 0) + len(buffer_miss)
                                )
                                buffer_miss.clear()
                                tunggu = True
                if tulis:
                    penulis.writerow([nomor_frame, waktu, label, latensi])
                    for _x1, _y1, _x2, _y2, conf, cid in semua:
                        penulis_deteksi.writerow([
                            nomor_frame, waktu, label,
                            names[int(cid)],
                            round(float(conf), 3),
                        ])
                    jumlah[label] = jumlah.get(label, 0) + 1
                if nomor_frame % FLUSH_SETIAP == 0:
                    file_log.flush()
                    file_deteksi.flush()
            elif not pause and grace > 0:
                grace -= 1

            # ---------- FILTER TAMPILAN: hanya class fokus ----------
            tampil_dets = semua
            if fokus_id is not None:
                tampil_dets = semua[semua[:, 5] == fokus_id]

            # ---------- TAMPILAN ----------
            tampilan = gambar_deteksi(frame, tampil_dets, names)
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - t_prev, 1e-6))
            t_prev = now

            n = jumlah.get(label, 0)
            status = "[PAUSE] " if pause else ""
            cv2.putText(
                tampilan, f"{status}FPS {fps:.0f}",
                (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2,
            )
            cv2.putText(
                tampilan, f"Ditunjukkan: {label}  ({n}/{SAMPEL_TARGET} frame)",
                (10, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (0, 200, 0) if n >= SAMPEL_TARGET else (0, 165, 255), 2,
            )
            if pause:
                cv2.putText(
                    tampilan, "PAUSE - tidak dicatat", (10, 66),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2,
                )
            elif grace > 0:
                cv2.putText(
                    tampilan, f"Siapkan objek... {grace}", (10, 66),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2,
                )
            elif pakai_auto and tunggu:
                cv2.putText(
                    tampilan,
                    f"Menunggu objek - tidak dicatat (dilewati {dilewati.get(label, 0)})",
                    (10, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2,
                )
            cv2.putText(
                tampilan, f"Tombol terakhir: {tombol_terakhir}", (10, h_frame - 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1,
            )
            cv2.putText(
                tampilan, petunjuk, (10, h_frame - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
            )
            cv2.imshow(JUDUL_JENDELA, tampilan)
            if nomor_frame == 0:
                cv2.waitKey(1)
                fokuskan_jendela()
            nomor_frame += 1

    except KeyboardInterrupt:
        print("\nDihentikan oleh pengguna.")

    finally:
        kamera.berhenti()
        file_log.close()
        file_deteksi.close()
        # Frame kosong yang belum sempat diputuskan saat keluar ikut dihitung "dilewati".
        if buffer_miss:
            dilewati[label] = dilewati.get(label, 0) + len(buffer_miss)
        # Catatan jumlah frame dicatat vs dilewati per objek. Dibaca confidence.py supaya
        # objek yang TIDAK PERNAH terdeteksi (semua frame dilewati) tetap muncul di laporan.
        with open(nama_meta, "w", newline="", encoding="utf-8") as fm:
            wm = csv.writer(fm)
            wm.writerow(["objek", "frame_dicatat", "frame_dilewati"])
            for nama in sorted(set(jumlah) | set(dilewati) | set(OBJEK_UJI) | {LABEL_TIDAK_ADA}):
                wm.writerow([nama, jumlah.get(nama, 0), dilewati.get(nama, 0)])
        cap.release()
        cv2.destroyAllWindows()
        print("\nSelesai. Frame tercatat per objek:")
        for nama in sorted(set(jumlah) | set(dilewati)):
            n = jumlah.get(nama, 0)
            catatan = "" if n >= SAMPEL_TARGET else "  (sampel sedikit)"
            lewat = dilewati.get(nama, 0)
            tambahan = f"  [{lewat} frame kosong dilewati]" if lewat else ""
            print(f"  {nama}: {n}{catatan}{tambahan}")
        print(f"Log           : {nama_log}")
        print(f"                {nama_deteksi}")

    return nama_deteksi, stamp


# ==========================================
# PROGRAM UTAMA
# ==========================================


def buka_gambar_hasil(path_png):
    """Buka gambar hasil analisis otomatis (Windows)."""
    if not path_png.is_file():
        return
    if hasattr(os, "startfile"):
        os.startfile(str(path_png))
    else:
        print("Gambar hasil:", path_png)


def main():
    # Mode evaluasi dataset uji: mAP / precision / recall (tanpa kamera)
    if len(sys.argv) > 1 and sys.argv[1] == "--eval-dataset":
        evaluasi_dataset(sys.argv[2:])
        return

    # 1. DETEKSI
    nama_deteksi, stamp = jalankan_deteksi()

    # 2. ANALISIS (confidence.py, dijalankan setelah deteksi selesai normal)
    file_analisis = BASE_DIR / "confidence.py"
    if not file_analisis.is_file():
        raise SystemExit(f"File analisis tidak ditemukan: {file_analisis}")
    print(f"\n=== Menjalankan {file_analisis.name} ===\n")
    kode = subprocess.call(
        [sys.executable, str(file_analisis), str(nama_deteksi)], cwd=str(BASE_DIR)
    )
    if kode != 0:
        raise SystemExit(f"\n{file_analisis.name} berhenti dengan error (kode {kode}).")

    # 3. BUKA GAMBAR
    if BUKA_GAMBAR:
        buka_gambar_hasil(FOLDER_LOG / f"analisis_{stamp}.png")


if __name__ == "__main__":
    main()
