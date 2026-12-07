# Panduan Deteksi AFB + Stitching Mosaic (RT-DETR, YOLO26, YOLOv7)

Alur kerja mengikuti notebook `src/tbc_detection/3SCA_SK4_Y7_ep110.ipynb`
(dataset → training 110 epoch → evaluasi → deteksi per FoV → klasifikasi → laporan),
dengan tiga model deteksi yang masing-masing punya file sendiri:

| Model | File | Pretrained | Training |
| :--- | :--- | :--- | :--- |
| RT-DETR | `src/tbc_detection/detector_rtdetr.py` | `rtdetr-l.pt` | Ultralytics, 110 epoch, img 640, batch 4 |
| YOLO26 | `src/tbc_detection/detector_yolo26.py` | `yolo26m.pt` | Ultralytics, 110 epoch, img 640, batch 8 |
| YOLOv7 | `src/tbc_detection/detector_yolov7.py` | `yolov7-w6_training.pt` | `train_aux.py` + `hyp.scratch.custom.yaml` (sama dengan notebook), 110 epoch, batch 4 |

## 1. Persiapan

```bash
git lfs install                                        # bobot models/*.pt disimpan dengan Git LFS
git clone --recursive https://github.com/suci86/test_project_stitching.git
uv sync
```

Repo sudah berisi dataset (`datasets/`), bobot terbaik ketiga model (`models/best_*.pt` + model card
`best_*.json`), laporan CSV (`output/`, `output_stitching/`) dan kurva training (`runs/train/<nama>/`).
Dataset hanya perlu diunduh ulang dari Roboflow jika ingin versi terbaru:

```bash
uv run python tools/download_roboflow_dataset.py      # dataset -> datasets/ta_mosaic-microscopic-images-v3-yolov8
```
API key Roboflow dibaca dari `ROBOFLOW_API_KEY` atau file `.env` (tidak ikut di-commit).
`src/yolov7` adalah submodule repo resmi YOLOv7; jika kosong (clone tanpa `--recursive`), repo itu
di-clone otomatis beserta patch kompatibilitas torch/numpy baru. Bobot pretrained (`yolo26m.pt`,
`rtdetr-l.pt`, `yolov7-w6_training.pt`) juga diunduh otomatis saat training.

## 2. Training + evaluasi

```bash
uv run python tools/train_all_detectors.py                 # ketiga model berurutan
uv run python -m src.tbc_detection.detector_yolo26 all     # atau satu model saja
```

Per model:
1. training → `runs/train/<nama>/weights/best.pt`, disalin ke `models/best_<model>.pt`
2. confidence threshold dipilih dari F1 terbaik pada split **valid**, disimpan di `models/best_<model>.json`
3. precision, recall, F1 (IoU 0.5) pada split **test** dengan conf tersebut, ditambah mAP50 dan mAP50-95
   → `output/metrics/detection_metrics.csv`

Ketiga model dievaluasi dengan protokol yang sama sehingga angkanya bisa dibandingkan.

## 3. Detect-then-stitch

Letakkan tile FoV mentah per sampel di `datasets/<kategori>/<sampel>/`
(kategori: `negatif`, `scanty`, `tb1+`, `tb2+`, `tb3+`). Overlap dibaca dari `overlap.txt`
di folder sampel, dari folder `overlapNN` pada path, atau dari argumen `--overlap`.

```bash
# satu sampel
uv run python src/detect_and_stitch.py -i "datasets/tb3+/25000901A3-203" --model yolo26 --overlap 0.3

# semua sampel x semua model + laporan CSV
uv run python tools/run_detect_stitch_all.py --overlaps 0.2 0.3 0.5
```

### Data uji mosaic dengan ground truth (`datasets/mosaic_test`)

Gambar Roboflow adalah lapang pandang (FoV) terpisah, bukan tile yang saling overlap,
sehingga tidak bisa langsung di-stitch. `tools/build_mosaic_testset.py` membuat "slide"
dari split **test** (tidak dipakai untuk training maupun tuning conf):

1. FoV diurutkan menurut nama sumber (IMG_xxxx), lalu diambil 9 per slide (3×3)
2. pinggir putih letterbox dibuang (→ 640×480), lalu 9 FoV disusun menjadi satu kanvas
3. kanvas dipotong menjadi 4×4 tile 640×480 dengan overlap **sebenarnya 30%** + jitter posisi ±8 px
4. `groundtruth.json` per slide berisi posisi tile sebenarnya, semua box AFB, jumlah AFB,
   dan grade IUATLD yang benar (grade ini juga menjadi nama folder kategori)

Set tile yang sama diproses dengan tiga setelan overlap (20/30/50%):

```bash
uv run python tools/build_mosaic_testset.py
uv run python tools/run_detect_stitch_all.py --data-root datasets/mosaic_test --overlaps 0.2 0.3 0.5
```

Jika ada `groundtruth.json`, laporan juga memuat kolom `gt_*`: akurasi registrasi
terhadap posisi sebenarnya, akurasi penghitungan AFB, serta precision/recall/F1 deteksi pada mosaic.

Untuk inference di CPU (misalnya saat GPU sedang training): `TBC_DEVICE=cpu`.

Stitching otomatis per model begitu training + evaluasinya selesai (tanpa menunggu model lain),
hasil tiap model di folder sendiri `output_stitching/<model>/`:

```bash
uv run python tools/stitch_when_trained.py          # menunggu, cek tiap 5 menit
uv run python tools/stitch_when_trained.py --once   # hanya model yang sudah siap
```

Langkah per sampel:
1. deteksi AFB pada setiap tile mentah
2. stitching (grid + phase correlation + global least squares)
3. proyeksi box ke koordinat mosaic
4. de-duplikasi: setiap box hanya dihitung oleh tile yang pusatnya paling dekat
   (AFB di area overlap tidak terhitung dua kali)
5. klasifikasi IUATLD/WHO per 100 lapang pandang **efektif** (luas mosaic / luas 1 tile)
6. akurasi stitching: persentase pasangan tile bertetangga yang offset-nya cocok (≤ 3 px) dengan korelasi gambar

## 4. Laporan CSV

| File | Isi |
| :--- | :--- |
| `output_stitching/<model>/<Kategori>/overlapXX/<sampel>/<sampel>_classification_report.csv` | 6 kolom per sampel |
| `output_stitching/<model>/laporan_gabungan_<model>.csv` | gabungan, format sama dengan `output/gabungan_hasil_deteksi.csv` |
| `output_stitching/<model>/detail_gabungan_<model>.csv` | semua metrik per sampel (FoV efektif, grade vs kategori, akurasi stitching, ...) |
| `output_stitching/ringkasan_akurasi_model.csv` | perbandingan model per setelan overlap (+ baris `all`): P/R/F1/mAP deteksi, akurasi grading, akurasi stitching, kolom `gt_*` |
| `output/metrics/detection_metrics.csv` | riwayat evaluasi deteksi |
| `output/metrics/stitching_synthetic.csv` | benchmark stitching dengan ground truth (`tools/eval_stitching_synthetic.py`) |

## 5. Klasifikasi (IUATLD / WHO)

| AFB | Hasil |
| :--- | :--- |
| 0 per 100 LP | Negatif |
| 1–9 per 100 LP | Scanty (n AFB/100 FoV) |
| 10–99 per 100 LP | TB 1+ |
| 1–10 per LP | TB 2+ |
| > 10 per LP | TB 3+ |

## 6. Monitoring

```bash
uv run python tools/monitor_training.py --watch 60    # progres training per model (%, metrik, ETA)
uv run python tools/monitor_push.py --watch 2         # progres git push (jalankan di terminal kedua)
```

`monitor_push.py` menampilkan dua tahap push: bobot `models/*.pt` lewat Git LFS, lalu data git,
dengan persentase, kecepatan dan perkiraan sisa waktu. Tanpa push berjalan, ia mengecek apakah
branch lokal sudah sama dengan GitHub.
