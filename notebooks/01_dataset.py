import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import altair as alt
    import pandas as pd

    from badminton_rubber_game_node_prediction.data import add_split, load
    from badminton_rubber_game_node_prediction.graph import DATA

    return DATA, add_split, alt, load, mo, pd


@app.cell
def _(mo):
    mo.md(r"""
    # 01 · Dataset: pembersihan, label, split

    **Tugas:** memprediksi apakah laga tunggal BWF (MS/WS) berakhir 3 gim (*rubber game*), `y = 1` jika `jumlah_set = 3`.

    Langkah (pipeline tim, `data.py`):
    1. Nama pemain dinormalisasi (huruf kecil, spasi dibuang); baris self-loop `p1 == p2` dibuang (salah scrape Olimpiade Tokyo).
    2. Duplikat `(tournament_id, event, round, p1, p2)` dibuang.
    3. `round` → `tahap` (R64 = 1 … Final = 6, grup = 0) dan `is_group`.
    4. `fix_time`: hari yang hanya bertanggal (pukul 00:00) diberi satu waktu, dan laga berikutnya seorang pemain di turnamen yang sama digeser minimal +1 menit, sehingga urutan antarbabak tetap kausal.
    5. **Split kronologis 70:15:15** per turnamen utuh (titik tengah kumulatif jumlah laga).
    """)
    return


@app.cell
def _(DATA, add_split, load, pd):
    raw = pd.read_csv(DATA, dtype={"match_code": str})
    df = add_split(load(DATA))
    df["rubber"] = (df["jumlah_set"] == 3).astype(int)
    return df, raw


@app.cell
def _(df, mo, raw):
    p1 = raw["player1"].str.strip().str.lower()
    p2 = raw["player2"].str.strip().str.lower()
    selfloop = int((p1 == p2).sum())
    summary = {
        "baris CSV": len(raw),
        "self-loop dibuang": selfloop,
        "duplikat dibuang": len(raw) - selfloop - len(df),
        "laga bersih": len(df),
        "porsi rubber": round(df["rubber"].mean(), 3),
        "duration_min kosong": int(df["duration_min"].isna().sum()),
        "pemain": len(set(df["p1"]) | set(df["p2"])),
        "turnamen": df["tournament_id"].nunique(),
        "rentang": f"{df['t'].min():%Y-%m-%d} – {df['t'].max():%Y-%m-%d}",
    }
    mo.vstack([mo.md("### Ringkasan"), mo.ui.table([{"metrik": k, "nilai": str(v)} for k, v in summary.items()],
                                                   selection=None)])
    return


@app.cell
def _(alt, df, mo):
    by_year = (df.assign(tahun=df["t"].dt.year)
               .groupby(["tahun", "event"]).agg(porsi_rubber=("rubber", "mean"), laga=("rubber", "size"))
               .reset_index())
    chart = alt.Chart(by_year).mark_line(point=True).encode(
        x="tahun:O", y=alt.Y("porsi_rubber:Q", title="porsi rubber"), color="event:N",
        tooltip=["tahun", "event", "laga", "porsi_rubber"]).properties(width=520, height=260,
                                                                       title="Porsi rubber game per tahun")
    mo.vstack([mo.md("### Label per tahun dan nomor"), mo.ui.altair_chart(chart)])
    return


@app.cell
def _(df, mo):
    split_tbl = (df.groupby("split").agg(laga=("rubber", "size"), porsi_rubber=("rubber", "mean"),
                                         turnamen=("tournament_id", "nunique"), mulai=("t", "min"),
                                         selesai=("t", "max"))
                 .sort_values("mulai").reset_index())
    split_tbl["rasio"] = (split_tbl["laga"] / split_tbl["laga"].sum()).round(3)
    mo.vstack([mo.md("### Split kronologis (target 70:15:15; tiap turnamen utuh di satu split)"), split_tbl])
    return


@app.cell
def _(df, mo):
    mo.vstack([mo.md("### Sampel data bersih"),
               df[["match_uid", "tournament", "tier", "event", "round", "tahap", "is_group", "p1", "p2",
                   "t", "jumlah_set", "duration_min", "split"]].head(20)])
    return


if __name__ == "__main__":
    app.run()
