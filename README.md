# UAS-GRAF-SAINS-DATA-KELAS-2023-A-KELOMPOK-9

**Prediksi laga rubber game pada cabang tunggal bulu tangkis BWF menggunakan GNN**

Repo ini memprediksi apakah sebuah laga tunggal BWF (MS/WS) berakhir dalam **tiga gim** (*rubber game*). Masalahnya dimodelkan sebagai **klasifikasi simpul (node prediction) induktif** pada *knowledge graph* temporal heterogen, lalu diselesaikan dengan GNN `TransformerConv` heterogen.

Motivasi *sport science*: laga tiga gim berarti durasi dan beban fisik lebih besar. Prediksinya berguna untuk perencanaan pemulihan, rotasi pemain, dan jadwal lapangan.

## Pertanyaan penelitian
- **RQ1:** Seberapa akurat GNN pada graf pengetahuan laga tunggal BWF dalam memprediksi terjadinya rubber game?
- **RQ2:** Apakah struktur graf (bentuk dan keketatan laga lampau, head-to-head, kekuatan lawan) menambah daya prediksi dibanding Elo dan model tabular? Dijawab dengan membandingkan A3 dengan A1, B1, dan B2.

## Desain singkat
| Bagian | Pilihan |
|---|---|
| Label | `y = 1` jika `jumlah_set = 3`, `y = 0` jika 2. Laga retired/walkover dibuang |
| Ontologi | 5 tipe simpul (Player, Match, Tournament, Tier, Country), 5 relasi (PLAYED, PART_OF, HAS_TIER, HOSTED_IN, REPRESENTS), dan reverse masing-masing, jadi 10 tipe edge |
| Label sebagai fitur | Hasil laga (`is_rubber`, durasi, menang) menjadi fitur input **ber-mask** (*masked label prediction*, Shi dkk. 2021). Hasil laga hanya terlihat jika laga itu milik split yang diizinkan dan terjadi **sebelum** laga yang diprediksi. Simpul yang diprediksi selalu di-mask |
| Split | **Kronologis 70:15:15** per turnamen |
| Visibilitas hasil | Latih dan validasi: hasil train. Uji: hasil train + val |
| Setting | **Induktif temporal:** graf dibangun per fase, sehingga simpul val/test tidak ada saat latih. Tetangga diambil dengan `NeighborLoader` temporal, ketat `< t` |
| Model | Linear/Embedding per tipe → K × `HeteroConv(TransformerConv)` + LayerNorm/ReLU/Dropout → readout simetris `[h_M, z_u+z_v, abs(z_u−z_v), z_u⊙z_v]` → sigmoid → temperature scaling → ambang F1 |
| Tuning | 16 run: K {2, 3} × d {32, 64} × lr {1e-3, 5e-3} × dropout {0,1; 0,3}; dipilih berdasarkan ROC-AUC val |
| Pembanding | B0 prevalensi, B1 logistik \|ΔElo\|, B2 tabular (logistik, GBDT), A1 GNN tanpa message passing |
| Metrik | ROC-AUC (utama), Brier + reliability diagram, F1, CI bootstrap 95% |

## Struktur
```
data/raw/                    CSV input (sample sekarang; data final 2015–2025 menyusul)
src/badminton_rubber_game_node_prediction/
  data.py        pembersihan, label, normalisasi nama, babak → tahap, split kronologis
  features.py    fitur pra-laga as-of (Elo, H2H, istirahat) + blok hasil ber-mask
  graph.py       HeteroData per fase, loader temporal, ekspor Neo4j (opsional)
  model.py       GNN A3 dan ablasi A1
  train.py       pelatihan, tuning, temperature scaling, ambang F1
  evaluate.py    baseline, metrik, bootstrap CI
notebooks/       01_dataset · 02_knowledge_graph · 03_training · 04_evaluation (marimo)
tests/           uji kebocoran dan desain
figures/         visualisasi yang dihasilkan notebook
```

## Menjalankan
Butuh [uv](https://docs.astral.sh/uv/). Torch CPU dan `pyg-lib` diambil dari indeks yang tercantum di `pyproject.toml`.

```bash
uv sync
uv run pytest
uv run marimo edit notebooks/01_dataset.py      # lalu 02, 03, 04 berurutan
```

Untuk mengekspor notebook tanpa membuka editor: `uv run marimo export html notebooks/03_training.py -o 03.html`.

Ekspor Neo4j bersifat opsional. Set env `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD`, lalu tekan tombol ekspor di notebook 02.

**Mode demo:** jika CSV di `data/raw/` berisi kurang dari 3 turnamen (seperti sample sekarang), notebook 01 memakai data sintetis dengan skema yang sama. Ini supaya seluruh alur bisa dijalankan. Angka dari mode demo **bukan** hasil penelitian.

## Uji kebocoran (`tests/test_leakage.py`)
- Graf train hanya berisi laga train; graf val berisi train + val.
- Hasil laga val/test tidak terlihat di fase yang melarangnya.
- Setiap tetangga yang disampel lebih awal daripada laga yang diprediksi, dan blok hasil laga yang diprediksi di-mask.
- **Bukti induktif:** logit laga train identik, baik dihitung dari `G_train` maupun dari graf penuh.
- Readout simetris: `p(u, v) = p(v, u)`.

## Keterbatasan
- Kolom `score` di data sample hanya memuat poin player1, sehingga fitur berbasis skor belum dipakai.
- Hasil laga di dalam split yang sedang dinilai tetap di-mask, sehingga riwayat makin basi menjelang akhir periode.
- Hanya satu split kronologis, dan belum ada analisis pergeseran pola antar-tahun.
- Hanya nomor tunggal. Ganda menjadi pekerjaan lanjutan.

## Referensi metode
- You, J., Ying, R., & Leskovec, J. (2020). Design Space for Graph Neural Networks. *NeurIPS*. https://arxiv.org/abs/2011.08843
- Shi, Y., Huang, Z., Feng, S., Zhong, H., Wang, W., & Sun, Y. (2021). Masked Label Prediction: Unified Message Passing Model for Semi-Supervised Classification. *IJCAI*. https://doi.org/10.24963/ijcai.2021/214
- Hamilton, W. L., Ying, R., & Leskovec, J. (2017). Inductive Representation Learning on Large Graphs. *NeurIPS*. https://arxiv.org/abs/1706.02216
- Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. *ICML*. https://arxiv.org/abs/1706.04599
