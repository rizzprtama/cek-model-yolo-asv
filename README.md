# Cek model YOLO untuk ASV

Alat untuk menguji model YOLO berformat `.onnx` sebelum dipakai di ASV. Model dijalankan lewat kamera atau pada dataset berlabel, lalu hasilnya dirangkum jadi vonis LAYAK, LAYAK BERSYARAT, atau BELUM LAYAK beserta alasannya.

Model yang dipakai di project ini adalah YOLOv5n dengan 4 class (`bh`, `bm`, `sbox`, `ubox`) dan input 640x384. Daftar class dibaca otomatis dari metadata model, jadi kode tidak perlu diubah untuk model lain. Model harus diekspor dari Ultralytics (YOLOv8, v5u, atau 11) dengan output `[1, 4+nc, N]`.

## File

| File | Fungsi |
| --- | --- |
| `deteksi.py` | Program utama. Membuka kamera, menjalankan model, mencatat hasil. Punya satu mode tanpa kamera, `--eval-dataset`. |
| `confidence.py` | Membaca catatan dari `deteksi.py`, lalu membuat laporan, kesimpulan, dan grafik. Jalan otomatis setelah `deteksi.py` ditutup. |
| `tes_uji.py` | Tes otomatis (29 tes) untuk memastikan dua file di atas tidak rusak setelah diubah. Tidak dibutuhkan untuk menjalankan alat. |

Letakkan `best.onnx` di folder yang sama dengan `deteksi.py`. File model tidak ikut di repo (lihat `.gitignore`).

## Instalasi

```bash
git clone https://github.com/USERNAME/cek-model-yolo-asv.git
cd cek-model-yolo-asv
pip install -r requirements.txt
```

Ganti `USERNAME` dengan nama akun GitHub yang memiliki repo ini.

Untuk memastikan semuanya utuh, jalankan `python3 tes_uji.py`. Hasilnya harus berakhir dengan "SEMUA LULUS".

## Dua cara menilai model

Uji kamera menunjukkan kondisi nyata: cahaya, jarak, pantulan, dan false positive. Hasilnya hanya sebagus kondisi yang kamu buat.

Uji dataset menghitung mAP, precision, dan recall pada gambar berlabel. Hasilnya lebih objektif dan bisa diulang, tapi gambarnya harus yang tidak dipakai saat training. Kalau gambar training ikut masuk, hasil jadi terlalu bagus.

Sebaiknya lakukan keduanya sebelum memutuskan model layak.

## Uji kamera

```bash
python3 deteksi.py
python3 deteksi.py model_lain.onnx
```

1. Ketik nomor objek yang mau diuji di terminal (1 = bh, 2 = bm, 3 = sbox, 4 = ubox, 0 = tidak ada objek).
2. Jendela video terbuka. Tunjukkan hanya objek itu ke kamera.
3. Ganti objek kapan saja dengan tombol angka di jendela video.
4. Tekan Q atau Esc untuk selesai. Analisis jalan otomatis dan gambar hasilnya terbuka.

Tombol di jendela video:

| Tombol | Fungsi |
| --- | --- |
| 1 sampai 9 | Ganti objek yang ditunjukkan, urut sesuai class model |
| 0 | Kamera kosong, dipakai untuk mengecek false positive |
| P | Pause atau lanjut (saat pause tidak dicatat) |
| Q atau Esc | Keluar |

Huruf besar dan kecil sama saja. Kalau tombol tidak merespons, klik jendela video.

Beberapa hal yang terjadi di belakang layar:

- Model selalu mencari semua class dengan threshold rendah (0,25), supaya deteksi lemah dan salah kenali tetap terlihat di analisis. Layar hanya menampilkan class yang sedang diuji.
- Setelah ganti objek ada masa siap 15 frame yang tidak dicatat, supaya tangan yang masih memindahkan objek tidak dihitung sebagai kegagalan.
- Kalau kamera kosong lebih dari 15 frame, misalnya karena objek diambil, pencatatan berhenti sendiri dan lanjut begitu ada objek. Jumlah frame yang dilewati dicatat dan dilaporkan.
- Tidak ada pengawas warna. Penilaian murni dari hasil model.

Supaya hasilnya bisa dipercaya:

- Tunjukkan tiap objek minimal 3 kali dengan posisi, jarak, atau cahaya berbeda. Frame berurutan dari satu posisi hampir sama dengan satu sampel.
- Kumpulkan minimal 30 frame per objek (angkanya tampil di layar sebagai n/30).
- Tekan 0 dan rekam kamera kosong, kalau tidak false positive tidak teruji.
- Uji semua class.

### File hasil

Semua file ada di folder `log/` dengan cap waktu dan nama model, jadi tidak saling menimpa. Log sesi lama tidak dihapus. Kalau mau menghapusnya otomatis, ubah `HAPUS_LOG_LAMA = True` di `deteksi.py`.

| File | Isi |
| --- | --- |
| `log_<stamp>.csv` | frame, waktu, objek yang ditunjukkan, latensi (ms) |
| `deteksi_<stamp>.csv` | tiap deteksi: class dan confidence |
| `meta_<stamp>.csv` | jumlah frame dicatat dan dilewati per objek |
| `ringkasan_<stamp>.csv` | vonis per objek, bisa dibuka di Excel |
| `sapuan_<stamp>.csv` | tabel sapuan threshold 0,25 sampai 0,90 |
| `analisis_<stamp>.png` | grafik confidence, tingkat terdeteksi, dan confusion matrix |

## Membaca laporan `confidence.py`

Laporan bisa dijalankan ulang kapan saja:

```bash
python3 confidence.py
python3 confidence.py log/deteksi_<stamp>.csv
```

Contoh keluaran:

```
HASIL UJI MODEL: best

KESIMPULAN: BELUM LAYAK
  Alasan:
   - sbox: tidak pernah terdeteksi oleh model
  Yang masih kurang:
   * bh: data kurang (51 frame, ditunjukkan 1x; sebaiknya minimal 30 frame dan 3x)
   * belum diuji sama sekali: ubox

PER OBJEK
Objek     Vonis                Terdeteksi  Yakin model  Salah kenali   Frame
bh        YAKIN                      100%         0.90            0%      51
bm        YAKIN                      100%         0.91            0%      49
sbox      TIDAK TERDETEKSI             0%            -            0%       0
ubox      (belum diuji)

KAMERA KOSONG: 0 dari 21 frame salah deteksi -> AMAN
THRESHOLD SARAN: 0.55
KECEPATAN: ~19 FPS (rata2 53.4 ms per frame; 95% frame di bawah 67.6 ms)
```

Laporan disusun dari yang terpenting. Biasanya dua bagian pertama sudah cukup.

### Kesimpulan

| Vonis | Artinya |
| --- | --- |
| LAYAK | Semua objek YAKIN, tanpa false positive, bukti cukup. Berlaku untuk data kamera ini saja. |
| LAYAK BERSYARAT | Hasilnya bagus tapi buktinya belum lengkap. Baris "Yang masih kurang" menyebut apa yang kurang. |
| BELUM LAYAK | Ada masalah nyata. Baris "Alasan" menyebutnya: ada objek KURANG YAKIN atau TIDAK TERDETEKSI, atau ada false positive. |
| BELUM BISA DINILAI | Belum ada objek yang diuji. |

### Per objek

- Terdeteksi: persen frame yang objeknya ditemukan model. Makin tinggi makin baik.
- Yakin model: rata-rata confidence saat model benar, maksimal 1,00. Tanda "-" berarti tidak pernah benar.
- Salah kenali: persen frame model mengira objek itu objek lain. Idealnya 0%. Kalau ada, baris "Tertukar" di bawah tabel menyebut siapa dikira siapa.
- Frame: jumlah frame yang dicatat untuk objek itu.

Aturan vonis per objek:

| Vonis | Syarat |
| --- | --- |
| YAKIN | Terdeteksi minimal 90% (dihitung dari batas bawah interval 95% Wilson, jadi frame yang sedikit tidak bisa langsung YAKIN) dan yakin model minimal 0,80 |
| CUKUP | Tidak YAKIN, tapi juga tidak KURANG YAKIN |
| KURANG YAKIN | Terdeteksi di bawah 70%, atau yakin model di bawah 0,60, atau salah kenali lebih dari 10% frame |
| TIDAK TERDETEKSI | Objek ditunjukkan tapi model tidak pernah menemukannya |

Sebagai gambaran, 30 dari 30 frame hanya menjamin sekitar 89% sampai 100%, bukan 100%. Makin sedikit frame, makin kurang pasti. Confidence juga bukan peluang benar: model bisa 0,9 yakin dan tetap salah, sehingga "Terdeteksi" dan "Salah kenali" lebih menentukan vonis.

### Kamera kosong

Dihitung dari frame saat tombol 0 ditekan. Idealnya tidak ada frame yang salah deteksi. Kalau ada, program menulis class apa yang muncul dan seberapa yakin. Di ASV false positive berbahaya karena kapal bisa bereaksi pada benda yang tidak ada. Kalau tertulis "belum diuji", tekan 0 saat uji berikutnya.

### Threshold saran

Threshold yang aman dipakai di program ASV: bebas false positive, salah kenali kecil, dan objek terlemah masih terdeteksi setinggi mungkin. Tabel lengkapnya ada di `sapuan_<stamp>.csv`. Tulisan "tidak ada yang aman" berarti masalahnya ada di model (perlu data atau training ulang), bukan di threshold. Tulisan "belum bisa" berarti ada objek yang sama sekali tidak terdeteksi, jadi sarannya belum bisa dihitung.

### Kecepatan

FPS dan waktu per frame (preprocess, model, dan NMS). Ada peringatan kalau rata-rata di atas 100 ms. Angka ini hanya berlaku di komputer yang dipakai uji, jadi ukur ulang di komputer ASV.

### Gambar analisis

Panel 1 menampilkan confidence rata-rata per objek (garis dari minimum sampai maksimum), panel 2 persen terdeteksi, dan panel 3 confusion matrix dalam persen per baris. Warna batang: hijau YAKIN, kuning CUKUP, merah KURANG YAKIN, abu TIDAK TERDETEKSI. Garis putus-putus adalah batas YAKIN dan KURANG YAKIN.

## Uji dataset

```bash
python3 deteksi.py --eval-dataset folder_uji
python3 deteksi.py --eval-dataset folder_uji classes.txt
python3 deteksi.py --eval-dataset folder_uji --model model_lain.onnx --conf 0.4
```

Folder berisi gambar (`.jpg`, `.png`, `.bmp`) dan file label `.txt` berformat YOLO (hasil labelImg). Label boleh satu folder dengan gambar, atau berpasangan sebagai `.../images/x.jpg` dan `.../labels/x.txt`. Gambar tanpa file label dilewati dan dihitung di keterangan.

Urutan class di `classes.txt` harus sama dengan class model. Kalau beda, program berhenti dengan pesan yang jelas supaya hasil tidak diam-diam salah.

Tiap kotak prediksi dicocokkan dengan kotak label dari class yang sama, dan dianggap cocok kalau tumpang tindihnya (IoU) cukup besar. Satu label hanya boleh dipakai satu prediksi.

### A. Hasil per class

- Label: jumlah kotak label class itu.
- AP50: mutu deteksi pada IoU 0,5 (0 sampai 1, makin tinggi makin baik).
- AP50-95: sama, tapi dirata-rata pada IoU 0,5 sampai 0,95, jadi ikut menilai ketepatan posisi kotak. Selalu lebih rendah dari AP50.
- Precision: dari semua yang dideteksi, berapa yang benar. Rendah berarti banyak false positive.
- Recall: dari semua objek yang ada, berapa yang ketemu. Rendah berarti banyak yang terlewat.
- F1: gabungan precision dan recall.
- TP, FP, FN: benar, deteksi salah, dan objek terlewat, dihitung pada threshold kerja (default 0,25).

Baris RATA2 berisi mAP50 dan mAP50-95. Vonis YAKIN kalau batas bawah interval 95% precision dan recall sama-sama minimal 0,90, KURANG YAKIN kalau precision atau recall di bawah 0,75, dan CUKUP di antaranya. Class dengan label kurang dari 30 diberi tanda "SAMPEL SEDIKIT".

AP di sini sedikit lebih ketat daripada mAP di laporan training Ultralytics kalau recall tidak penuh, jadi wajar kalau angkanya agak lebih rendah.

### B. Confusion matrix

Baris adalah objek asli dan kolom adalah hasil model. Kolom "(tdk terdeteksi)" berarti objek ada tapi tidak ketemu. Kolom "(tdk ada objek)" berarti model mendeteksi sesuatu padahal tidak ada label (FP).

### C. Sapuan threshold

Precision, recall, dan F1 rata-rata pada threshold 0,05 sampai 0,95. "Threshold dengan F1 rata2 terbaik" adalah angka yang disarankan untuk program ASV. Jalankan lagi dengan `--conf` angka itu untuk melihat hasil per class di sana.

### File hasil

| File | Isi |
| --- | --- |
| `evaldata_<stamp>.csv` | tabel per class |
| `evaldata_sapuan_<stamp>.csv` | tabel sapuan threshold |
| `evaldata_<stamp>.png` | kurva precision-recall, F1 terhadap threshold, confusion matrix |
| `evaldata_salah_<stamp>/` | gambar yang salah (maksimal 100) |

Kotak berwarna pada gambar yang salah: merah berarti objek ada tapi terlewat (FN), kuning berarti model mendeteksi tapi tidak ada label (FP), oranye berarti kotak cocok tapi class tertukar. Periksa gambar-gambar ini secara manual, karena kadang yang salah justru labelnya.

## Pengaturan

Bagian atas `deteksi.py`:

| Nama | Fungsi |
| --- | --- |
| `CAMERA_INDEX` | Nomor kamera. Ganti kalau kamera salah atau tidak terbuka. |
| `CONF_MINIMAL` | Threshold pencatatan uji kamera (default 0,25). |
| `PROVIDER` | Tambahkan `"CUDAExecutionProvider"` di depan kalau memakai GPU. |
| `GRACE_FRAME` | Masa siap setelah ganti objek (default 15). |
| `MAX_JEDA_FRAME` | Kamera kosong lebih lama dari ini dianggap objek diambil (default 15). |
| `HAPUS_LOG_LAMA` | `True` untuk menghapus log sesi sebelumnya (default `False`). |
| `EVAL_CONF`, `EVAL_AMBANG_YAKIN`, `EVAL_AMBANG_KURANG` | Untuk `--eval-dataset`. |

Bagian atas `confidence.py`: `AMBANG_CONF_YAKIN` dan `AMBANG_CONF_KURANG`, `AMBANG_DETEKSI_YAKIN` dan `AMBANG_DETEKSI_KURANG`, `AMBANG_SALAH_MAKS`, `MIN_FRAME_SAMPEL`, `MIN_SEGMEN`, `AMBANG_DILEWATI_MAKS`, `AMBANG_LATENSI_MS`.

## Batasan

- Semua vonis hanya sebagus data ujinya. Uji di kondisi lapangan sebenarnya (air, silau, pantulan, jarak jauh, kapal bergoyang) lebih berharga daripada uji di meja.
- Ambang vonis (90%, 75%, dan seterusnya) adalah patokan yang dipilih untuk alat ini, bukan standar baku. Sesuaikan dengan kebutuhan lomba atau ASV.
- Kalau model sudah LAYAK di komputer uji, ukur lagi kecepatannya di komputer yang benar-benar dipakai di ASV.
