"""
tes_uji.py : uji otomatis untuk deteksi.py dan confidence.py (tanpa kamera).
Jalankan:  python3 tes_uji.py
Semua harus berakhir "SEMUA LULUS". Tes lama dari AP/IoU memakai jawaban yang bisa dihitung tangan.
"""
import csv, importlib, os, subprocess, sys, tempfile, builtins
from pathlib import Path
import numpy as np, cv2

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
sys.argv = ["deteksi.py"]
import deteksi as d

lulus = 0
def cek(nama, kondisi, info=""):
    global lulus
    print(("LULUS  " if kondisi else "GAGAL  ") + nama + (f"  [{info}]" if info else ""))
    if not kondisi:
        raise SystemExit(f"Tes gagal: {nama}")
    lulus += 1

# ---------- IoU ----------
a = np.array([[0, 0, 10, 10]], np.float32)
cek("IoU kotak identik = 1", abs(d.iou_matriks(a, a)[0, 0] - 1) < 1e-6)
cek("IoU kotak terpisah = 0", d.iou_matriks(a, np.array([[20, 20, 30, 30]], np.float32))[0, 0] == 0)
cek("IoU separuh tumpang tindih = 1/3",
    abs(d.iou_matriks(a, np.array([[5, 0, 15, 10]], np.float32))[0, 0] - 1 / 3) < 1e-6)

# ---------- AP: jawaban bisa dihitung tangan ----------
gt = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], np.float32)
tp = d.cocok_per_class(gt.copy(), gt)
ap = d.hitung_ap(tp, np.array([0.9, 0.8]), 2)
cek("Prediksi sempurna -> AP50-95 = 1", abs(ap.mean() - 1) < 1e-6, f"{ap.mean():.4f}")

# 100 label, 50 ditemukan tanpa FP (kasus realistis: banyak titik di kurva PR)
gt100 = np.array([[i * 20, 0, i * 20 + 10, 10] for i in range(100)], np.float32)
tp = d.cocok_per_class(gt100[:50].copy(), gt100)
ap = d.hitung_ap(tp, np.linspace(0.99, 0.5, 50), 100)
cek("Recall 50% tanpa FP -> AP50 ~ 0.5", abs(ap[0] - 0.505) < 0.01, f"{ap[0]:.4f}")

geser = gt + np.array([2, 0, 2, 0], np.float32)   # IoU = 8/12 = 0.667 -> cocok di 0.5, gagal di >=0.7
tp = d.cocok_per_class(geser, gt)
ap = d.hitung_ap(tp, np.array([0.9, 0.8]), 2)
cek("Kotak agak geser: AP50 = 1, AP50-95 jauh lebih rendah", abs(ap[0] - 1) < 1e-6 and ap.mean() < 0.6, f"AP50={ap[0]:.3f} AP50-95={ap.mean():.3f}")

pred = np.concatenate([gt, [[50, 50, 60, 60]]]).astype(np.float32)   # + 1 kotak palsu berskor paling tinggi
tp = d.cocok_per_class(pred[[2, 0, 1]], gt)
ap = d.hitung_ap(tp, np.array([0.99, 0.9, 0.8]), 2)
cek("FP berskor tinggi menurunkan AP50 (< 1)", ap[0] < 0.9, f"{ap[0]:.3f}")

dobel = np.array([[0, 0, 10, 10], [0, 0, 10, 10]], np.float32)   # dua prediksi untuk satu label
tp = d.cocok_per_class(dobel, gt[:1])
cek("Satu label hanya boleh dipakai satu prediksi", tp[:, 0].tolist() == [True, False])

# ---------- Wilson ----------
lo, hi = d.wilson_batas(30, 30)
cek("Wilson 30/30: batas bawah ~ 0.886", abs(lo - 0.886) < 0.005 and hi == 1.0, f"{lo:.3f}")
cek("Wilson 0 sampel aman", d.wilson_batas(0, 0) == (0.0, 0.0))

# ---------- Pencocokan semua class (confusion) ----------
pb = np.array([[0, 0, 10, 10], [50, 50, 60, 60]], np.float32)
pasangan, fp, fn = d.cocok_semua_class(pb, np.array([0.9, 0.8]), np.array([1, 0]), gt, np.array([0, 0]), 0.5)
cek("Confusion: 1 pasangan, 1 FP, 1 FN", len(pasangan) == 1 and fp == [1] and fn == [1])
pasangan, fp, fn = d.cocok_semua_class(np.zeros((0, 4), np.float32), np.zeros(0), np.zeros(0, int), gt, np.array([0, 0]), 0.5)
cek("Confusion tanpa prediksi: semua label = FN", pasangan == [] and fp == [] and fn == [0, 1])
pasangan, fp, fn = d.cocok_semua_class(pb, np.array([0.9, 0.8]), np.array([0, 0]), np.zeros((0, 4), np.float32), np.zeros(0, int), 0.5)
cek("Confusion tanpa label: semua prediksi = FP", pasangan == [] and sorted(fp) == [0, 1] and fn == [])

# ---------- Vonis dataset ----------
cek("Vonis eval: sampel sedikit tidak bisa langsung YAKIN", d.vonis_eval(10, 1.0, 1.0, 10, 10) == "CUKUP")
cek("Vonis eval: sampel banyak & bagus = YAKIN", d.vonis_eval(300, 0.99, 0.99, 297, 300) == "YAKIN")
cek("Vonis eval: recall rendah = KURANG YAKIN", d.vonis_eval(100, 0.95, 0.6, 60, 63) == "KURANG YAKIN")

# ---------- Model asli: sanity ----------
ada_model = (BASE / "best.onnx").is_file()
if ada_model:
    m = d.DetektorONNX(BASE / "best.onnx")
    kosong = m.predict(np.full((480, 640, 3), 114, np.uint8))
    cek("Model: gambar abu polos tidak menghasilkan deteksi", len(kosong) == 0)
    rng = np.random.default_rng(1)
    noise = rng.integers(0, 255, (480, 640, 3)).astype(np.uint8)
    cek("Model: noise acak tidak menghasilkan deteksi", len(m.predict(noise)) == 0)

    # ---------- Evaluasi dataset ujung ke ujung pada data sintetis ----------
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "images").mkdir(); (tmp / "labels").mkdir()
        names = [m.names[i] for i in sorted(m.names)]
        (tmp / "classes.txt").write_text("\n".join(names), encoding="utf-8")
        rng = np.random.default_rng(0)
        for i in range(12):
            f = np.clip(np.full((480, 640, 3), (120, 90, 40)) + rng.integers(-8, 8, (480, 640, 3)), 0, 255).astype(np.uint8)
            cx, cy, r = int(rng.integers(150, 490)), int(rng.integers(120, 360)), 45
            warna, cid = ((0, 0, 220), names.index("bm")) if i % 2 == 0 else ((0, 200, 0), names.index("bh"))
            cv2.circle(f, (cx, cy), r, warna, -1)
            cv2.imwrite(str(tmp / "images" / f"s{i}.jpg"), f)
            (tmp / "labels" / f"s{i}.txt").write_text(
                f"{cid} {cx/640:.6f} {cy/480:.6f} {2*r/640:.6f} {2*r/480:.6f}\n", encoding="utf-8")
        cwd = os.getcwd(); os.chdir(tmp)
        d.FOLDER_LOG = tmp / "log"
        try:
            d.evaluasi_dataset([str(tmp), "--model", str(BASE / "best.onnx")])
        finally:
            os.chdir(cwd)
        keluar = sorted(p.name for p in (tmp / "log").iterdir())
        cek("Eval dataset menulis csv, sapuan, dan grafik",
            any(k.startswith("evaldata_2") and k.endswith(".csv") for k in keluar)
            and any(k.startswith("evaldata_sapuan_") for k in keluar)
            and any(k.endswith(".png") for k in keluar), ", ".join(keluar)[:90])
        # urutan class salah harus ditolak
        (tmp / "classes.txt").write_text("\n".join(reversed(names)), encoding="utf-8")
        try:
            d.evaluasi_dataset([str(tmp), "--model", str(BASE / "best.onnx")])
            cek("Urutan class beda dengan model harus ditolak", False)
        except SystemExit as e:
            cek("Urutan class beda dengan model ditolak", "BEDA" in str(e))

    # ---------- Sesi kamera palsu ujung ke ujung + confidence.py ----------
    import time, threading
    sesi = {"mulai": None, "adegan": "hijau", "kunci": [(3.5, "2", "merah"), (7.0, "3", "kosong"), (9.0, "0", "kosong"), (11.0, "q", None)]}

    def bingkai(adegan, i):
        r = np.random.default_rng(i)
        f = np.clip(np.full((480, 640, 3), (120, 90, 40)) + r.integers(-8, 8, (480, 640, 3)), 0, 255).astype(np.uint8)
        if adegan == "merah": cv2.circle(f, (320 + (i % 7) * 5, 240), 45, (0, 0, 220), -1)
        if adegan == "hijau": cv2.circle(f, (320 + (i % 7) * 5, 240), 45, (0, 200, 0), -1)
        return f

    class KameraPalsu:
        def __init__(self): self.n = 0
        def isOpened(self): return True
        def set(self, *a): return True
        def release(self): pass
        def read(self):
            time.sleep(1 / 30)
            self.n += 1
            return True, bingkai(sesi["adegan"], self.n)

    def waitKey_palsu(_):
        if sesi["mulai"] is None: sesi["mulai"] = time.monotonic()
        t = time.monotonic() - sesi["mulai"]
        while sesi["kunci"] and t >= sesi["kunci"][0][0]:
            _, tombol, adegan = sesi["kunci"].pop(0)
            if adegan: sesi["adegan"] = adegan
            return ord(tombol)
        return 255

    asli = {k: getattr(cv2, k) for k in ("waitKey", "imshow", "namedWindow", "destroyAllWindows", "setWindowProperty")}
    cv2.waitKey = waitKey_palsu
    for k in ("imshow", "namedWindow", "destroyAllWindows", "setWindowProperty"):
        setattr(cv2, k, lambda *a, **kw: None)
    asli_input, asli_kamera, asli_log = builtins.input, d.buka_kamera, d.FOLDER_LOG
    builtins.input = lambda *a: "1"
    d.buka_kamera = lambda: KameraPalsu()
    with tempfile.TemporaryDirectory() as tmp2:
        d.FOLDER_LOG = Path(tmp2) / "log"
        try:
            path_det, stamp = d.jalankan_deteksi()
        finally:
            for k, v in asli.items(): setattr(cv2, k, v)
            builtins.input, d.buka_kamera, d.FOLDER_LOG = asli_input, asli_kamera, asli_log
        logdir = Path(tmp2) / "log"
        with open(logdir / f"log_{stamp}.csv", newline="", encoding="utf-8") as f:
            kolom = next(csv.reader(f))
        cek("Log frame punya kolom latensi_ms", kolom == ["frame", "waktu_detik", "objek_ditunjukkan", "latensi_ms"], str(kolom))
        cek("File meta ditulis", (logdir / f"meta_{stamp}.csv").is_file())
        hasil = subprocess.run([sys.executable, str(BASE / "confidence.py"), str(path_det)],
                               capture_output=True, text=True, cwd=tmp2)
        out = hasil.stdout
        print(out[-3500:])
        cek("confidence.py selesai tanpa error", hasil.returncode == 0, hasil.stderr[-300:])
        cek("Objek yang TIDAK PERNAH terdeteksi (sbox) muncul di laporan", "sbox: tidak pernah terdeteksi" in out and "TIDAK TERDETEKSI" in out)
        cek("Objek belum diuji (ubox) dilaporkan", "belum diuji sama sekali: ubox" in out)
        cek("Laporan punya kesimpulan, per objek, kamera kosong, threshold saran, dan kecepatan",
            all(k in out for k in ("KESIMPULAN:", "PER OBJEK", "KAMERA KOSONG:", "THRESHOLD SARAN:", "KECEPATAN:")))
        cek("Laporan tidak lagi memuat pengawas warna", "warna" not in out.lower().replace("warna_", ""))
        cek("Kesimpulan = BELUM LAYAK karena sbox gagal", "BELUM LAYAK" in out)
        cek("File sapuan dan ringkasan ditulis", (logdir / f"sapuan_{stamp}.csv").is_file() and (logdir / f"ringkasan_{stamp}.csv").is_file())
else:
    print("(best.onnx tidak ada di folder ini, tes model dilewati)")

print(f"\nSEMUA LULUS ({lulus} tes)")
