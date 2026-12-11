# UAS-GRAF-SAINS-DATA-KELAS-2023-A-KELOMPOK-9

**Prediksi laga rubber game pada cabang tunggal bulu tangkis BWF menggunakan GNN**

Repo ini memprediksi apakah sebuah laga tunggal BWF (MS/WS) berakhir dalam **tiga gim** (*rubber game*). Masalahnya dimodelkan sebagai **klasifikasi simpul (node prediction) induktif** pada *knowledge graph* temporal heterogen, lalu diselesaikan dengan GNN `TransformerConv` heterogen.

Motivasi *sport science*: laga tiga gim berarti durasi dan beban fisik lebih besar. Prediksinya berguna untuk perencanaan pemulihan, rotasi pemain, dan jadwal lapangan.

## Pertanyaan penelitian
Bagaimana metode Graph Neural Network (GNN) memanfaatkan Knowledge Graph riwayat pertandingan BWF dalam memodelkan keseimbangan kekuatan serta dinamika relasi antar pemain (head-to-head, lawan bersama, dan keketatan laga lampau) untuk memprediksi terjadinya rubber game?

## Desain singkat
| Bagian | Pilihan |
|---|---|
| Data | `data/badminton-match.csv`: 20.923 baris 2015–2025, setelah pembersihan (self-loop, duplikat, termasuk laga Olimpiade 2021 yang tercatat ganda dengan dua label babak) 20.895 laga dari 313 turnamen. Skor per gim di-parse dan diselaraskan ke sisi player1 (`parse_score`). `fix_time` menjaga urutan antarbabak untuk laga yang hanya bertanggal |
| Label | `y = 1` jika `jumlah_set = 3`, `y = 0` jika 2 |
| Ontologi | 5 tipe simpul (Player, Match, Tournament, Tier, Country), 5 relasi (PLAYED, PART_OF, HAS_TIER, HOSTED_IN, REPRESENTS), dan reverse masing-masing, jadi 10 tipe edge |
| Label sebagai fitur | Hasil laga (`is_rubber`, durasi, menang, selisih poin, gim ketat, proporsi poin) menjadi fitur input **ber-mask** (*masked label prediction*, Shi dkk. 2021). Hasil laga hanya terlihat jika laga itu milik split yang diizinkan dan terjadi **sebelum** laga yang diprediksi. Simpul yang diprediksi selalu di-mask |
| Split | **Kronologis 70:15:15** per turnamen |
| Visibilitas hasil | Latih dan validasi: hasil train. Uji: hasil train + val |
| Setting | **Induktif temporal:** graf dibangun per fase, sehingga simpul val/test tidak ada saat latih. Tetangga diambil dengan `NeighborLoader` temporal, ketat `< t` |
| Model | Linear/Embedding per tipe → K × `HeteroConv(TransformerConv)` + LayerNorm/ReLU/Dropout → readout simetris `[h_M, z_u+z_v, abs(z_u−z_v), z_u⊙z_v]` → sigmoid → temperature scaling → ambang F1 |
| Tuning | 16 run: K {2, 3} × d {32, 64} × lr {1e-3, 5e-3} × dropout {0,1; 0,3}; dipilih berdasarkan ROC-AUC val |
| Pembanding | B0 prior train, A1 GNN tanpa message passing (ablasi). Uji utama ΔAUC A3 − A1 dengan bootstrap berpasangan |
| Metrik | ROC-AUC (utama), Brier + reliability diagram, F1, CI bootstrap 95% |

## Struktur
```
data/badminton-match.csv     dataset final
src/badminton_rubber_game_node_prediction/
  data.py        pembersihan, babak → tahap, fix_time, split kronologis
  features.py    fitur pra-laga as-of (Elo, H2H, istirahat, tren 10 laga, keketatan dari skor) + blok hasil ber-mask
  graph.py       HeteroData per fase (sumber CSV atau Neo4j), loader temporal
  neo4j_io.py    impor KG ke Neo4j dan baca balik satu fase
  model.py       GNN A3 dan ablasi A1
  train.py       pelatihan, tuning 16 run, temperature scaling, ambang F1
  evaluate.py    B0, metrik, bootstrap CI, ΔAUC berpasangan
notebooks/       01_dataset · 02_knowledge_graph · 03_neo4j_ena · 04_training · 05_evaluation (marimo)
notebooks/jupyter/  salinan .ipynb hasil ekspor dari notebook marimo; khusus 03, .ipynb adalah notebook asli tim dan .py replikanya
tests/           uji kebocoran dan desain
figures/         visualisasi yang dihasilkan notebook
```

## Menjalankan
Butuh [uv](https://docs.astral.sh/uv/). Torch CPU dan `pyg-lib` diambil dari indeks yang tercantum di `pyproject.toml`.

```bash
uv sync
uv run pytest
uv run marimo edit notebooks/01_dataset.py      # lalu 02, 04, 05 berurutan (03 opsional, butuh Neo4j)
```

Notebook 03 (impor Neo4j, spesifikasi graf, ENA) adalah notebook asli tim dan butuh server Neo4j. Sel impornya memakai `RESET = True`, jadi menjalankannya akan mengosongkan database Neo4j lalu mengimpor ulang.

Untuk mengekspor notebook tanpa membuka editor: `uv run marimo export html notebooks/04_training.py -o 04.html`.

Salinan Jupyter: editor marimo otomatis menyimpan snapshot `.ipynb` ke `notebooks/__marimo__/` (diatur lewat `[tool.marimo.runtime]` di `pyproject.toml`). Untuk memperbarui salinan di `notebooks/jupyter/`: `uv run marimo export ipynb notebooks/04_training.py -o notebooks/jupyter/04_training.ipynb --sort top-down -f` (tambah `--include-outputs` bila ingin beserta output).

Tuning penuh bisa dijalankan tanpa notebook: `uv run python -m badminton_rubber_game_node_prediction.train`. Hasil tersimpan di `runs/` dan dibaca notebook 04 dan 05.

**Dua sumber graf** (notebook 02): `heterodata` (utama) menghitung fitur dari CSV langsung di Python; `neo4j` mengimpor setiap fase ke Neo4j (database dikosongkan dulu) lalu membacanya kembali. Kredensial dari env atau `.env`: `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD`, `NEO4J_DATABASE`.

## Uji kebocoran (`tests/test_leakage.py`)
- Graf train hanya berisi laga train; graf val berisi train + val.
- Hasil laga val/test tidak terlihat di fase yang melarangnya.
- Setiap tetangga yang disampel lebih awal daripada laga yang diprediksi, dan blok hasil laga yang diprediksi di-mask.
- **Bukti induktif:** logit laga train identik, baik dihitung dari `G_train` maupun dari graf penuh.
- Fitur pra-laga laga val tidak berubah saat semua hasil val/test dibalik (Elo, rate, tren 10 laga, H2H, dan fitur skor hanya memakai hasil yang terlihat).
- Readout simetris: `p(u, v) = p(v, u)`.
- Sumber Neo4j identik dengan HeteroData (hanya jalan dengan `NEO4J_TEST=1`, karena database dikosongkan).

## Keterbatasan
- Pembanding non-neural hanya B0, sehingga klaim "struktur graf membantu" relatif terhadap A1.
- "Lawan bersama" tidak dikenali eksplisit: sampler disjoint menyalin simpul lawan per jalur.
- Kolom `score` belum dipakai.
- Hasil laga di dalam split yang sedang dinilai tetap di-mask, sehingga riwayat makin basi menjelang akhir periode.
- Hanya satu split kronologis, dan belum ada analisis pergeseran pola antar-tahun.
- Hanya nomor tunggal. Ganda menjadi pekerjaan lanjutan.

## Referensi metode
- You, J., Ying, R., & Leskovec, J. (2020). Design Space for Graph Neural Networks. *NeurIPS*. https://arxiv.org/abs/2011.08843
- Shi, Y., Huang, Z., Feng, S., Zhong, H., Wang, W., & Sun, Y. (2021). Masked Label Prediction: Unified Message Passing Model for Semi-Supervised Classification. *IJCAI*. https://doi.org/10.24963/ijcai.2021/214
- Hamilton, W. L., Ying, R., & Leskovec, J. (2017). Inductive Representation Learning on Large Graphs. *NeurIPS*. https://arxiv.org/abs/1706.02216
- Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. *ICML*. https://arxiv.org/abs/1706.04599
