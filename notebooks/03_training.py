import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import json

    import marimo as mo
    import altair as alt
    import pandas as pd
    import torch

    from badminton_rubber_game_node_prediction.train import GRID, run_all

    ROOT = mo.notebook_dir().parent
    RUNS = ROOT / "runs"
    GRAPHS = ROOT / "data" / "processed" / "graphs.pt"
    return GRAPHS, GRID, RUNS, alt, json, mo, pd, run_all, torch


@app.cell
def _(GRID, mo):
    mo.md(rf"""
    # 03 · Pelatihan GNN (A3) dan ablasi tanpa message passing (A1)

    Desain mengikuti *Design Space for GNNs* (You dkk., 2020):

    | Bagian | Pilihan |
    |---|---|
    | Pra-proses | Linear per tipe (Player, Match, Tournament) / Embedding (Tier, Country) → d |
    | Message passing ×K | `HeteroConv` + `TransformerConv` per relasi; fitur busur di PLAYED/rev_PLAYED; `root_weight`; LayerNorm per simpul → ReLU → Dropout |
    | Readout simetris | MLP(`[h_M, z_u+z_v, abs(z_u−z_v), z_u⊙z_v]`), z = Player lapis K−1 + keadaan pra-laga pemain |
    | Keluaran | sigmoid → temperature scaling (val) → ambang F1 (val) |
    | Pelatihan | BCE tanpa `pos_weight`, Adam, early stopping AUC val (patience 20, maksimal 200 epoch) |
    | Tuning | {len(GRID['k']) * len(GRID['d']) * len(GRID['lr']) * len(GRID['dropout'])} run: {GRID} |

    - **A1** memakai konfigurasi terbaik A3, tetapi setiap lapis message passing diganti Linear per tipe, sehingga A3 − A1 mengukur kontribusi struktur graf.
    - Pemilihan konfigurasi hanya berdasarkan val; test baru disentuh di notebook 04.
    - Tuning penuh memakan waktu lama di CPU. Hasil disimpan di `runs/` dan dibaca ulang; tekan tombol untuk melatih ulang (atau jalankan `uv run python -m badminton_rubber_game_node_prediction.train`).
    """)
    return


@app.cell
def _(mo):
    retrain = mo.ui.run_button(label="Latih ulang (16 run + A1)")
    retrain
    return (retrain,)


@app.cell
def _(GRAPHS, RUNS, json, mo, retrain, run_all, torch):
    if retrain.value or not (RUNS / "tuning.json").exists():
        mo.stop(not GRAPHS.exists(), mo.md("Jalankan notebook 02 dulu untuk membuat `data/processed/graphs.pt`."))
        mo.stop(not retrain.value, mo.md("Belum ada hasil di `runs/`. Tekan tombol untuk melatih."))
        summary = run_all(torch.load(GRAPHS, weights_only=False), RUNS)
    else:
        summary = json.loads((RUNS / "tuning.json").read_text())
    return (summary,)


@app.cell
def _(alt, mo, pd, summary):
    grid = pd.DataFrame(summary["grid"])
    k_effect = grid.groupby("k")["val_auc"].max().rename("val_auc_terbaik").reset_index()
    curve = pd.concat([pd.DataFrame(h).assign(model=m) for m, h in summary["history"].items()])
    chart = alt.Chart(curve).mark_line().encode(x="epoch:Q", y=alt.Y("val_auc:Q", scale=alt.Scale(zero=False)),
                                                color="model:N").properties(
        width=520, height=220, title="AUC val per epoch (konfigurasi terbaik)")
    mo.vstack([
        mo.md(f"""
        ### Hasil tuning (urut AUC val)
        - **Konfigurasi terbaik A3:** `{summary['best_config']}`, AUC val **{summary['a3_val_auc']:.4f}**
        - **A1** (konfigurasi sama, tanpa message passing): AUC val **{summary['a1_val_auc']:.4f}**
        - **Temperature:** A3 {summary['temperature']['A3']:.3f}, A1 {summary['temperature']['A1']:.3f}
        """),
        grid, mo.md("**Efek K (terbaik per K):**"), k_effect, mo.ui.altair_chart(chart),
    ])
    return


if __name__ == "__main__":
    app.run()
