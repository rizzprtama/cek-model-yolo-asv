"""
confidence.py (analisis hasil deteksi.py, laporan dibuat singkat dan mudah dibaca)

Membaca log hasil deteksi.py:
  log/deteksi_<stamp>.csv  -> kolom: frame, objek_ditunjukkan, kelas_terdeteksi, confidence
  log/log_<stamp>.csv      -> kolom: frame, objek_ditunjukkan, latensi_ms
  log/meta_<stamp>.csv     -> kolom: objek, frame_dicatat, frame_dilewati

Laporan di layar (urut dari yang terpenting):
  KESIMPULAN       LAYAK / LAYAK BERSYARAT / BELUM LAYAK + alasannya
  PER OBJEK        satu baris per objek: vonis, terdeteksi, yakin model, salah kenali
  KAMERA KOSONG    false positive (tekan 0 saat uji)
  THRESHOLD SARAN  threshold yang aman dipakai di program ASV
  KECEPATAN        FPS dan ms per frame

Cara menghitung (tidak berubah dari versi sebelumnya):
  1. Satu frame dihitung SATU kali per kelas (confidence tertinggi).
  2. YAKIN hanya kalau batas BAWAH interval 95% (Wilson) tingkat terdeteksi sudah
     lolos, jadi sampel sedikit tidak menipu.
  3. Objek yang tidak pernah terdeteksi tetap muncul (dari meta_<stamp>.csv).
Detail lengkap (sapuan threshold per langkah, confusion matrix) ada di file
sapuan_<stamp>.csv, ringkasan_<stamp>.csv, dan gambar analisis_<stamp>.png.
"""

from collections import defaultdict
import csv
import glob
import os
import statistics
import sys
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FOLDER_LOG = "log"
LABEL_TIDAK_ADA = "tidak ada objek"
LABEL_BELUM = "belum dilabel"

AMBANG_CONF_YAKIN = 0.80
AMBANG_CONF_KURANG = 0.60
AMBANG_DETEKSI_YAKIN = 0.90
AMBANG_DETEKSI_KURANG = 0.70
AMBANG_SALAH_MAKS = 0.10   # lebih dari 10% frame salah-kenali -> KURANG YAKIN
MIN_FRAME_SAMPEL = 30      # di bawah ini, hasil diberi peringatan "sampel sedikit"
MIN_SEGMEN = 3             # objek sebaiknya ditunjukkan >= sekian kali (posisi/jarak/cahaya berbeda)
AMBANG_DILEWATI_MAKS = 0.30  # frame dilewati > 30% dari total -> peringatan hasil bisa terlalu optimis
THRESHOLD_SAPUAN = [round(0.25 + 0.05 * i, 2) for i in range(14)]   # 0.25 .. 0.90
AMBANG_LATENSI_MS = 100.0  # rata-rata inferensi di atas ini -> peringatan (kurang real-time)
KOLOM_TIDAK_TERDETEKSI = "(tidak terdeteksi)"


def persentil(data, p):
  data = sorted(data)
  if not data:
    return None
  k = (len(data) - 1) * p
  lo, hi = int(k), min(int(k) + 1, len(data) - 1)
  return data[lo] + (data[hi] - data[lo]) * (k - lo)


def wilson_batas(k, n, z=1.96):
  """Interval kepercayaan 95% (Wilson) untuk proporsi k dari n. -> (bawah, atas)."""
  if n == 0:
    return 0.0, 0.0
  p = k / n
  d = 1 + z * z / n
  pusat = (p + z * z / (2 * n)) / d
  sisi = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / d
  return max(pusat - sisi, 0.0), min(pusat + sisi, 1.0)


def vonis(rata_conf, tingkat_deteksi, tingkat_salah, deteksi_bawah=None):
  """deteksi_bawah = batas bawah interval 95% tingkat deteksi. YAKIN hanya kalau
  batas bawah ini sudah >= ambang, jadi sampel sedikit tidak bisa langsung YAKIN."""
  if rata_conf is None:
    return "TIDAK TERDETEKSI"
  if (
      tingkat_deteksi < AMBANG_DETEKSI_KURANG
      or rata_conf < AMBANG_CONF_KURANG
      or tingkat_salah > AMBANG_SALAH_MAKS
  ):
    return "KURANG YAKIN"
  pembanding = tingkat_deteksi if deteksi_bawah is None else deteksi_bawah
  if pembanding >= AMBANG_DETEKSI_YAKIN and rata_conf >= AMBANG_CONF_YAKIN:
    return "YAKIN"
  return "CUKUP"


def cari_deteksi_terbaru():
  daftar = sorted(glob.glob(os.path.join(FOLDER_LOG, "deteksi_*.csv")))
  if not daftar:
    print(
        f"Tidak ada file deteksi di folder '{FOLDER_LOG}'. Jalankan"
        " deteksi.py dulu."
    )
    sys.exit(1)
  return daftar[-1]


def baca_csv(path, kolom_wajib):
  """Baca CSV, lewati baris rusak. Keluar dengan pesan jelas kalau kolom kurang."""
  with open(path, newline="", encoding="utf-8-sig") as f:
    pembaca = csv.DictReader(f)
    hilang = [k for k in kolom_wajib if k not in (pembaca.fieldnames or [])]
    if hilang:
      print(f"File {path} tidak punya kolom: {', '.join(hilang)}")
      sys.exit(1)
    for b in pembaca:
      yield b


path_deteksi = sys.argv[1] if len(sys.argv) > 1 else cari_deteksi_terbaru()
nama_dasar = os.path.basename(path_deteksi)
stamp = nama_dasar[len("deteksi_") : -len(".csv")]
path_frame = os.path.join(os.path.dirname(path_deteksi), f"log_{stamp}.csv")
print("Membaca:", path_deteksi)

# ---------- BACA DATA ----------
deteksi = []
rusak = 0
for b in baca_csv(
    path_deteksi,
    ["frame", "objek_ditunjukkan", "kelas_terdeteksi", "confidence"],
):
  try:
    deteksi.append({
        "frame": int(b["frame"]),
        "label": b["objek_ditunjukkan"],
        "kelas": b["kelas_terdeteksi"],
        "conf": float(b["confidence"]),
    })
  except (ValueError, TypeError):
    rusak += 1
if rusak:
  print(f"(Peringatan: {rusak} baris deteksi rusak dilewati)")

# Satu frame + satu kelas = satu deteksi (ambil confidence tertinggi)
terbaik = {}
for d in deteksi:
  kunci = (d["frame"], d["label"], d["kelas"])
  if kunci not in terbaik or d["conf"] > terbaik[kunci]["conf"]:
    terbaik[kunci] = d
deteksi = list(terbaik.values())

frame_per_label = defaultdict(set)
latensi = []   # ms per frame, kolom opsional (hanya ada di log dari deteksi.py versi baru)
ada_log_frame = os.path.exists(path_frame)
if ada_log_frame:
  for b in baca_csv(path_frame, ["frame", "objek_ditunjukkan"]):
    try:
      frame_per_label[b["objek_ditunjukkan"]].add(int(b["frame"]))
    except (ValueError, TypeError):
      continue
    try:
      latensi.append(float(b.get("latensi_ms") or ""))
    except ValueError:
      pass
else:
  print(f"(File {path_frame} tidak ketemu, tingkat deteksi tidak bisa dihitung)")

# meta_<stamp>.csv: jumlah frame dicatat dan DILEWATI (kamera kosong) per objek.
# Tanpa ini, objek yang tidak pernah terdeteksi tidak punya baris log sama sekali dan hilang dari laporan.
path_meta = os.path.join(os.path.dirname(path_deteksi), f"meta_{stamp}.csv")
meta = {}
if os.path.exists(path_meta):
  for b in baca_csv(path_meta, ["objek", "frame_dicatat", "frame_dilewati"]):
    try:
      meta[b["objek"]] = (int(b["frame_dicatat"]), int(b["frame_dilewati"]))
    except (ValueError, TypeError):
      pass
else:
  print(f"(File {path_meta} tidak ketemu: frame yang dilewati dan objek yang belum diuji tidak bisa dilaporkan)")


def hitung_segmen(frames):
  """Jumlah 'penampilan' terpisah: frame berurutan dihitung satu segmen."""
  urut = sorted(frames)
  return sum(1 for i, f in enumerate(urut) if i == 0 or f - urut[i - 1] > 1)

# ---------- HITUNG PER OBJEK ----------
hasil_objek = []  # (label, rata, min, max, tingkat, vonis, tingkat_salah, bawah95, n_frame, dilewati, segmen)
confusion = defaultdict(lambda: defaultdict(int))  # label -> kelas -> jumlah frame
salah_info = {}   # label -> {kelas yang salah: jumlah frame}

_khusus = (LABEL_TIDAK_ADA, LABEL_BELUM)
labels_uji = sorted(
    l for l in set(frame_per_label) | {k for k, v in meta.items() if v[1] > 0}
    if l not in _khusus
)
belum_diuji = sorted(
    k for k, v in meta.items()
    if k not in _khusus and k not in labels_uji and v == (0, 0)
)
if not ada_log_frame:
  print("Tidak bisa dihitung: file log frame tidak ada.")
elif not labels_uji:
  print(
      "Belum ada objek yang dilabel. Saat uji, tekan tombol 1/2/3/4 sesuai"
      " objek."
  )

for label in labels_uji:
  frames = frame_per_label[label]
  benar = [d for d in deteksi if d["label"] == label and d["kelas"] == label]
  frame_benar = {d["frame"] for d in benar}
  tingkat = len(frame_benar) / len(frames) if frames else 0.0

  salah = defaultdict(set)  # kelas salah -> set frame
  for d in deteksi:
    if d["label"] == label and d["kelas"] != label:
      salah[d["kelas"]].add(d["frame"])
  frame_salah = set().union(*salah.values()) if salah else set()
  tingkat_salah = len(frame_salah) / len(frames) if frames else 0.0
  salah_info[label] = {k: len(fs) for k, fs in salah.items()}

  confusion[label][label] = len(frame_benar)
  for k, fs in salah.items():
    confusion[label][k] = len(fs)
  confusion[label][KOLOM_TIDAK_TERDETEKSI] = len(
      frames - frame_benar - frame_salah
  )

  if benar:
    confs = [d["conf"] for d in benar]
    rata, cmin, cmax = sum(confs) / len(confs), min(confs), max(confs)
  else:
    rata = cmin = cmax = None

  bawah95, atas95 = wilson_batas(len(frame_benar), len(frames))
  dilewati = meta.get(label, (0, 0))[1]
  segmen = hitung_segmen(frames)
  v = vonis(rata, tingkat, tingkat_salah, bawah95)
  hasil_objek.append(
      (label, rata, cmin, cmax, tingkat, v, tingkat_salah, bawah95, len(frames), dilewati, segmen)
  )

# ---------- FALSE POSITIVE (frame tanpa objek) ----------
fp_total = fp_frame = 0
fp_per_kelas = {}   # kelas -> (jumlah frame, confidence rata2)
frames_kosong = frame_per_label.get(LABEL_TIDAK_ADA, set())
if frames_kosong:
  fp = defaultdict(set)
  for d in deteksi:
    if d["label"] == LABEL_TIDAK_ADA:
      fp[d["kelas"]].add(d["frame"])
  frame_fp = set().union(*fp.values()) if fp else set()
  fp_total, fp_frame = len(frames_kosong), len(frame_fp)
  for k, fs in sorted(fp.items()):
    confs = [d["conf"] for d in deteksi
             if d["label"] == LABEL_TIDAK_ADA and d["kelas"] == k]
    fp_per_kelas[k] = (len(fs), sum(confs) / len(confs))

# kolom confusion matrix (dipakai gambar)
kolom_cm = labels_uji + [k for k in sorted(
    {k for r in confusion.values() for k in r}
    - set(labels_uji) - {KOLOM_TIDAK_TERDETEKSI}
)] + [KOLOM_TIDAK_TERDETEKSI]

# ---------- SAPUAN THRESHOLD ----------
# Log dicatat pada threshold rendah (CONF_MINIMAL), jadi di sini bisa dihitung apa yang
# terjadi kalau program utama (ASV) memakai threshold lebih tinggi. Tabel lengkapnya
# disimpan ke sapuan_<stamp>.csv, di layar cukup threshold yang disarankan.
sapuan = []        # (threshold, {label: (tingkat_deteksi, tingkat_salah)}, fp_rate atau None)
t_pilihan = None
det_terlemah = None
labels_ada = [l for l in labels_uji if frame_per_label.get(l)]
if labels_ada:
  per_label = defaultdict(list)
  for d in deteksi:
    per_label[d["label"]].append(d)
  for t in THRESHOLD_SAPUAN:
    baris = {}
    for l in labels_ada:
      fb = {d["frame"] for d in per_label[l] if d["kelas"] == l and d["conf"] >= t}
      fs = {d["frame"] for d in per_label[l] if d["kelas"] != l and d["conf"] >= t}
      n = len(frame_per_label[l])
      baris[l] = (len(fb) / n, len(fs) / n)
    fp_rate = None
    if frames_kosong:
      ff = {d["frame"] for d in per_label[LABEL_TIDAK_ADA] if d["conf"] >= t}
      fp_rate = len(ff) / len(frames_kosong)
    sapuan.append((t, baris, fp_rate))

  # threshold layak = tidak ada FP di frame kosong dan salah-kenali <= batas; pilih yang
  # deteksi terburuknya paling tinggi, kalau banyak yang sama pilih yang di tengah.
  layak = [
      (min(b[0] for b in baris.values()), t) for t, baris, fp_rate in sapuan
      if (fp_rate in (None, 0.0)) and all(b[1] <= AMBANG_SALAH_MAKS for b in baris.values())
  ]
  if layak:
    det_terlemah = max(x[0] for x in layak)
    tengah = [t for m, t in layak if m >= det_terlemah - 1e-9]
    t_pilihan = tengah[len(tengah) // 2]

# ---------- KECEPATAN ----------
rata_lat = None
if latensi:
  rata_lat = sum(latensi) / len(latensi)

# ---------- KESIMPULAN (alasan = masalah, catatan = bukti kurang) ----------
alasan, catatan = [], []
for h in hasil_objek:
  if h[5] == "TIDAK TERDETEKSI":
    lewat = f" ({h[9]} frame dilewati sebagai kamera kosong)" if h[9] else ""
    alasan.append(f"{h[0]}: tidak pernah terdeteksi oleh model{lewat}")
    continue   # alasan ini sudah cukup, tidak perlu catatan "data kurang" lagi
  if h[5] == "KURANG YAKIN":
    alasan.append(f"{h[0]}: KURANG YAKIN (terdeteksi {h[4]*100:.0f}%, salah kenali {h[6]*100:.0f}%)")
  if h[8] < MIN_FRAME_SAMPEL or h[10] < MIN_SEGMEN:
    catatan.append(
        f"{h[0]}: data kurang ({h[8]} frame, ditunjukkan {h[10]}x; sebaiknya minimal"
        f" {MIN_FRAME_SAMPEL} frame dan {MIN_SEGMEN}x)")
  if h[9] and h[9] / (h[9] + h[8]) > AMBANG_DILEWATI_MAKS:
    catatan.append(f"{h[0]}: banyak frame kamera kosong dilewati ({h[9]}), hasil bisa terlalu bagus")
if belum_diuji:
  catatan.append("belum diuji sama sekali: " + ", ".join(belum_diuji))
if not frames_kosong:
  catatan.append("false positive belum diuji (tekan 0 saat uji, dengan kamera tanpa objek)")
elif fp_frame:
  alasan.append(f"model mendeteksi sesuatu padahal kamera kosong: {fp_frame} dari {fp_total} frame")
if rata_lat is not None and rata_lat > AMBANG_LATENSI_MS:
  catatan.append(f"inferensi lambat ({rata_lat:.0f} ms per frame)")

# ==========================================
# LAPORAN (yang tampil di layar)
# ==========================================
bagian_stamp = stamp.split("_", 2)
nama_model = bagian_stamp[2] if len(bagian_stamp) == 3 else stamp

print()
print(f"HASIL UJI MODEL: {nama_model}")
print()

# --- 1. KESIMPULAN ---
if not hasil_objek:
  print("KESIMPULAN: BELUM BISA DINILAI")
  print("  Belum ada objek yang diuji.")
elif alasan:
  print("KESIMPULAN: BELUM LAYAK")
  print("  Alasan:")
  for a in alasan:
    print("   -", a)
elif catatan:
  print("KESIMPULAN: LAYAK BERSYARAT")
  print("  Hasil yang ada bagus, tapi buktinya belum lengkap.")
else:
  print("KESIMPULAN: LAYAK")
  print("  Semua objek YAKIN, tidak ada false positive, bukti cukup (untuk data kamera ini saja).")
if catatan:
  print("  Yang masih kurang:")
  for c in catatan:
    print("   *", c)

# --- 2. PER OBJEK ---
if hasil_objek or belum_diuji:
  print()
  print("PER OBJEK")
  print(f"{'Objek':<10}{'Vonis':<20}{'Terdeteksi':>11}{'Yakin model':>13}{'Salah kenali':>14}{'Frame':>8}")
  for h in hasil_objek:
    yakin = f"{h[1]:.2f}" if h[1] is not None else "-"
    print(f"{h[0]:<10}{h[5]:<20}{h[4]*100:>10.0f}%{yakin:>13}{h[6]*100:>13.0f}%{h[8]:>8}")
  for nama in belum_diuji:
    print(f"{nama:<10}{'(belum diuji)':<20}")
  tertukar = [
      f"{l} dikira {k} ({n} frame)"
      for l, d in salah_info.items() for k, n in d.items()
  ]
  if tertukar:
    print("Tertukar: " + "; ".join(tertukar))
  print()
  print("Cara baca:")
  print("  Terdeteksi    persen frame yang objeknya ditemukan model (makin tinggi makin baik)")
  print("  Yakin model   rata-rata confidence saat model benar, maksimal 1.00")
  print("  Salah kenali  persen frame model mengira itu objek lain (idealnya 0%)")
  print(f"  YAKIN = terdeteksi >= {AMBANG_DETEKSI_YAKIN*100:.0f}% (sudah memperhitungkan jumlah sampel)"
        f" dan yakin >= {AMBANG_CONF_YAKIN:.2f}")
  print(f"  KURANG YAKIN = terdeteksi < {AMBANG_DETEKSI_KURANG*100:.0f}%, atau yakin < {AMBANG_CONF_KURANG:.2f},"
        f" atau salah kenali > {AMBANG_SALAH_MAKS*100:.0f}%. Di antaranya = CUKUP.")

# --- 3. KAMERA KOSONG ---
print()
if not frames_kosong:
  print("KAMERA KOSONG: belum diuji (tekan 0 saat uji untuk mengecek false positive)")
elif not fp_frame:
  print(f"KAMERA KOSONG: 0 dari {fp_total} frame salah deteksi -> AMAN")
else:
  print(f"KAMERA KOSONG: {fp_frame} dari {fp_total} frame ({fp_frame/fp_total*100:.0f}%) salah deteksi"
        " -> BAHAYA, model mendeteksi benda yang tidak ada")
  for k, (n, c) in fp_per_kelas.items():
    print(f"  {k}: {n} frame (yakin rata2 {c:.2f})")

# --- 4. THRESHOLD SARAN ---
if labels_ada:
  if any(h[5] == "TIDAK TERDETEKSI" for h in hasil_objek):
    print("THRESHOLD SARAN: belum bisa (ada objek yang tidak terdeteksi sama sekali)")
  elif t_pilihan is not None:
    print(f"THRESHOLD SARAN: {t_pilihan:.2f}  (objek terlemah masih terdeteksi {det_terlemah*100:.0f}%,"
          " tanpa false positive)")
  else:
    print("THRESHOLD SARAN: tidak ada yang aman. Masalahnya di model (perlu data / training ulang),"
          " bukan di threshold.")

# --- 5. KECEPATAN ---
if rata_lat is not None:
  print(f"KECEPATAN: ~{1000/rata_lat:.0f} FPS (rata2 {rata_lat:.1f} ms per frame;"
        f" 95% frame di bawah {persentil(latensi, 0.95):.1f} ms)")
  if rata_lat > AMBANG_LATENSI_MS:
    print(f"  Peringatan: lebih dari {AMBANG_LATENSI_MS:.0f} ms, kurang real-time untuk kendali kapal.")
  print("  Angka ini hanya berlaku di komputer uji; ukur lagi di komputer ASV.")

print()
print("Ini uji kamera pada kondisi yang kamu buat. Untuk angka yang lebih objektif jalankan juga:"
      "  python3 deteksi.py --eval-dataset <folder_gambar_uji>")
print()

# ---------- RINGKASAN CSV ----------
folder_out = os.path.dirname(path_deteksi) or "."
if hasil_objek:
  path_ringkas = os.path.join(folder_out, f"ringkasan_{stamp}.csv")
  with open(path_ringkas, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["objek", "vonis", "conf_rata2", "conf_min", "conf_max",
                "tingkat_terdeteksi", "tingkat_salah", "terdeteksi_batas_bawah95",
                "frame_dicatat", "frame_dilewati", "jumlah_penampilan"])
    for h in hasil_objek:
      w.writerow([h[0], h[5]] + [
          "" if x is None else f"{x:.4f}" for x in (h[1], h[2], h[3], h[4], h[6], h[7])
      ] + [h[8], h[9], h[10]])
  print("Ringkasan disimpan:", path_ringkas)
  if sapuan:
    path_sapuan = os.path.join(folder_out, f"sapuan_{stamp}.csv")
    with open(path_sapuan, "w", newline="", encoding="utf-8") as f:
      w = csv.writer(f)
      w.writerow(["threshold", "objek", "tingkat_terdeteksi", "tingkat_salah"])
      for t, baris, fp_rate in sapuan:
        for l, (det, sal) in baris.items():
          w.writerow([t, l, f"{det:.4f}", f"{sal:.4f}"])
        if fp_rate is not None:
          w.writerow([t, LABEL_TIDAK_ADA, "", f"{fp_rate:.4f}"])
    print("Sapuan threshold disimpan:", path_sapuan)

# ---------- GAMBAR ----------
warna_vonis = {
    "YAKIN": "#1D9E75",
    "CUKUP": "#EF9F27",
    "KURANG YAKIN": "#D14343",
    "TIDAK TERDETEKSI": "#888780",
}

if hasil_objek:
  nama = [h[0] for h in hasil_objek]
  warna = [warna_vonis[h[5]] for h in hasil_objek]
  rata_list = [h[1] if h[1] is not None else 0 for h in hasil_objek]
  err_bawah = [(h[1] - h[2]) if h[1] is not None else 0 for h in hasil_objek]
  err_atas = [(h[3] - h[1]) if h[1] is not None else 0 for h in hasil_objek]
  tingkat_list = [h[4] * 100 for h in hasil_objek]

  fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 4.8))

  ax1.bar(nama, rata_list, color=warna, yerr=[err_bawah, err_atas], capsize=6)
  ax1.axhline(AMBANG_CONF_YAKIN, color="#1D9E75", linestyle="--", linewidth=1)
  ax1.axhline(AMBANG_CONF_KURANG, color="#D14343", linestyle="--", linewidth=1)
  ax1.set_ylim(0, 1.05)
  ax1.set_ylabel("Confidence (batang = rata-rata, garis = min-max)")
  ax1.set_title("Confidence per objek")

  ax2.bar(nama, tingkat_list, color=warna)
  ax2.axhline(AMBANG_DETEKSI_YAKIN * 100, color="#1D9E75", linestyle="--", linewidth=1)
  ax2.axhline(AMBANG_DETEKSI_KURANG * 100, color="#D14343", linestyle="--", linewidth=1)
  ax2.set_ylim(0, 105)
  ax2.set_ylabel("% frame objek terdeteksi benar")
  ax2.set_title("Tingkat terdeteksi per objek")

  for ax in (ax1, ax2):
    ax.tick_params(axis="x", labelrotation=15)
    ax.grid(axis="y", alpha=0.3)

  # confusion matrix dinormalisasi per baris (% frame)
  matriks = []
  for label in labels_uji:
    total = sum(confusion[label].get(k, 0) for k in kolom_cm) or 1
    matriks.append([confusion[label].get(k, 0) / total * 100 for k in kolom_cm])
  im = ax3.imshow(matriks, cmap="Blues", vmin=0, vmax=100)
  ax3.set_xticks(range(len(kolom_cm)))
  ax3.set_xticklabels(kolom_cm, rotation=30, ha="right", fontsize=8)
  ax3.set_yticks(range(len(labels_uji)))
  ax3.set_yticklabels(labels_uji, fontsize=8)
  for i, baris in enumerate(matriks):
    for j, nilai in enumerate(baris):
      ax3.text(j, i, f"{nilai:.0f}%", ha="center", va="center",
               color="white" if nilai > 55 else "black", fontsize=8)
  ax3.set_title("Confusion matrix (% per baris)")
  ax3.set_xlabel("Hasil deteksi")
  ax3.set_ylabel("Objek asli")

  plt.tight_layout()
  path_png = os.path.join(folder_out, f"analisis_{stamp}.png")
  plt.savefig(path_png, dpi=150)
  print("Gambar disimpan:", path_png)
