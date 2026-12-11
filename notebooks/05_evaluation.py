import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import json

    import marimo as mo
    import matplotlib.pyplot as plt
    import pandas as pd
    from sklearn.calibration import calibration_curve
    from sklearn.metrics import roc_curve

    from badminton_rubber_game_node_prediction.evaluate import b0, metrics_table, paired_delta_auc

    ROOT = mo.notebook_dir().parent
    RUNS = ROOT / "runs"
    FIG = ROOT / "figures"
    FIG.mkdir(exist_ok=True)
    return FIG, RUNS, b0, calibration_curve, json, metrics_table, mo, paired_delta_auc, pd, plt, roc_curve


@app.cell
def _(mo):
    mo.md(r"""
    # 05 · Evaluasi pada set test (kronologis, 15% terakhir)

    > **Pertanyaan penelitian:** Bagaimana metode GNN memanfaatkan Knowledge Graph riwayat pertandingan BWF dalam
    > memodelkan keseimbangan kekuatan serta dinamika relasi antar pemain (head-to-head, lawan bersama, dan keketatan
    > laga lampau) untuk memprediksi terjadinya rubber game?

    | Kode | Model |
    |---|---|
    | B0 | prior: porsi rubber di train untuk semua laga (batas bawah, AUC 0,5) |
    | A1 | arsitektur dan fitur sama, message passing diganti Linear (ablasi) |
    | A3 | GNN penuh |

    Ambang F1 dipilih di val lalu dibekukan untuk test. Uji utama: ΔAUC A3 − A1 dengan bootstrap berpasangan.
    """)
    return


@app.cell
def _(RUNS, b0, json, pd):
    pred = pd.read_parquet(RUNS / "predictions.parquet")
    summary = json.loads((RUNS / "tuning.json").read_text())
    y = {s: pred.loc[pred["split"] == s, "y"].to_numpy() for s in ("val", "test")}
    preds = {"B0 prior train": {s: b0(summary["train_prior"], len(y[s])) for s in y}}
    for m, label in (("A3", "A3 GNN penuh"), ("A1", "A1 tanpa message passing")):
        preds[label] = {s: pred.loc[pred["split"] == s, f"prob_{m}"].to_numpy() for s in y}
    return preds, y


@app.cell
def _(RUNS, metrics_table, mo, preds, y):
    table = metrics_table(preds, y["val"], y["test"])
    table.to_csv(RUNS / "metrics_test.csv", index=False)
    mo.vstack([mo.md(f"### Metrik test (n = {len(y['test'])}, porsi rubber {y['test'].mean():.3f})"),
               table[["model", "roc_auc", "roc_auc_lo", "roc_auc_hi", "brier", "brier_lo", "brier_hi",
                      "f1", "f1_lo", "f1_hi", "threshold"]].round(4)])
    return


@app.cell
def _(mo, paired_delta_auc, preds, y):
    d = paired_delta_auc(y["test"], preds["A3 GNN penuh"]["test"], preds["A1 tanpa message passing"]["test"])
    verdict = ("CI tidak memuat 0: message passing memberi perbedaan yang signifikan." if d["lo"] > 0 or d["hi"] < 0
               else "CI memuat 0: belum ada bukti bahwa message passing menambah daya prediksi.")
    mo.callout(mo.md(f"**ΔAUC (A3 − A1)** = {d['delta']:+.4f}, CI bootstrap berpasangan 95% "
                     f"[{d['lo']:+.4f}, {d['hi']:+.4f}]. {verdict}"), kind="info")
    return


@app.cell
def _(FIG, calibration_curve, mo, plt, preds, roc_curve, y):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, p in preds.items():
        fpr, tpr, _ = roc_curve(y["test"], p["test"])
        ax1.plot(fpr, tpr, label=name)
        if p["test"].std() > 0:
            frac, mean = calibration_curve(y["test"], p["test"], n_bins=10, strategy="quantile")
            ax2.plot(mean, frac, marker="o", label=name)
    for ax in (ax1, ax2):
        ax.plot([0, 1], [0, 1], "k--", lw=0.8)
        ax.legend(fontsize=7)
    ax1.set(title="ROC (test)", xlabel="FPR", ylabel="TPR")
    ax2.set(title="Reliability diagram (test)", xlabel="probabilitas prediksi", ylabel="frekuensi rubber")
    fig.tight_layout()
    fig.savefig(FIG / "roc_reliability_test.png", dpi=150)
    mo.vstack([mo.md("### ROC dan kalibrasi (disimpan ke `figures/roc_reliability_test.png`)"), fig])
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### Keterbatasan
    - **Pembanding non-neural hanya B0.** Klaim "struktur graf membantu" hanya relatif terhadap A1.
    - **Lawan bersama** tidak dikenali eksplisit: sampler disjoint menyalin simpul lawan per jalur.
    - **Riwayat basi di split yang sedang dinilai.** Hasil laga test yang lebih awal tetap di-mask, sehingga laga di akhir periode memakai bentuk pemain yang makin lama.
    - **Satu split kronologis**, tanpa *rolling-origin*; pergeseran antar-tahun (jeda COVID 2020–2021) dapat memengaruhi hasil.
    - **Kolom `score`** belum dipakai.
    """)
    return


if __name__ == "__main__":
    app.run()
