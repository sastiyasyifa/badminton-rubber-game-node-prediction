import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import os

    import marimo as mo
    import altair as alt
    import pandas as pd
    import torch

    from badminton_rubber_game_node_prediction.features import MATCH_OUT, MATCH_PRE, SIDE_OUT, SIDE_PRE
    from badminton_rubber_game_node_prediction.graph import FANOUT, REV_PLAYED, load_phase, make_loader

    ROOT = mo.notebook_dir().parent
    GRAPHS = ROOT / "data" / "processed" / "graphs.pt"
    return (FANOUT, GRAPHS, MATCH_OUT, MATCH_PRE, REV_PLAYED, SIDE_OUT, SIDE_PRE, alt, load_phase,
            make_loader, mo, os, pd, torch)


@app.cell
def _(mo):
    mo.md(r"""
    # 02 · Knowledge graph

    **Ontologi** (sama dengan KG Neo4j tim): 5 tipe simpul, 5 relasi, 10 tipe edge (setiap relasi punya reverse).

    - **Match tunggal.** Hasil laga (`is_rubber`, durasi, menang) menjadi **fitur input ber-mask** (*masked label prediction*, Shi dkk. 2021).
    - **Induktif temporal.** Graf dibangun per fase: `G_train` = laga train; `G_val` = train + val; `G_test` = semua.
    - **Kausalitas waktu.** Tetangga sebuah laga hanya laga yang **lebih awal** (`NeighborLoader` temporal, `input_time = t − 1 menit`).
    """)
    return


@app.cell
def _(mo):
    mo.mermaid("""
    graph LR
      P[Player] -- PLAYED: pra-laga + hasil ber-mask --> M[Match]
      M -- PART_OF --> T[Tournament]
      T -- HAS_TIER --> R[Tier]
      T -- HOSTED_IN --> C[Country]
      P -- REPRESENTS --> C
    """)
    return


@app.cell
def _(MATCH_OUT, MATCH_PRE, SIDE_OUT, SIDE_PRE, mo):
    mo.md(f"""
    ### Fitur
    | Elemen | Pra-laga (selalu terlihat) | Hasil laga (ber-mask) |
    |---|---|---|
    | Match | {', '.join(MATCH_PRE)} | {', '.join(MATCH_OUT)} |
    | PLAYED (per sisi pemain) | {', '.join(SIDE_PRE)} | {', '.join(SIDE_OUT)} |
    | Player | is_female | – |
    | Tournament | has_group, log_draw_size | – |
    | Tier, Country | Embedding identitas (himpunan tertutup) | – |

    Fitur yang bergantung pada hasil (Elo, win/rubber rate, tren 10 laga, H2H) hanya memakai laga sebelum t
    yang hasilnya terlihat di fase itu: train → train, val → train, test → train + val. Seed selalu di-mask.
    """)
    return


@app.cell
def _(mo, os):
    source = mo.ui.dropdown({"HeteroData dari CSV (utama)": "heterodata", "Neo4j (impor ulang per fase)": "neo4j"},
                            value="HeteroData dari CSV (utama)", label="Sumber graf")
    build = mo.ui.run_button(label="Bangun ulang graf dari Neo4j")
    note = mo.md(
        "Opsi Neo4j **mengosongkan database** `NEO4J_DATABASE`, lalu mengimpor dan membaca balik setiap fase. "
        f"Env Neo4j: {'terbaca' if os.getenv('NEO4J_URI') else 'belum diset (dibaca dari .env saat tombol ditekan)'}.")
    mo.vstack([source, note, build])
    return build, source


@app.cell
def _(GRAPHS, build, load_phase, mo, source, torch):
    if source.value == "neo4j":
        mo.stop(not build.value, mo.md("Tekan tombol untuk membangun graf dari Neo4j."))
        from badminton_rubber_game_node_prediction.neo4j_io import connect

        with connect() as driver:
            graphs = {p: load_phase(p, source="neo4j", driver=driver) for p in ("train", "val", "test")}
    else:
        graphs = {p: load_phase(p) for p in ("train", "val", "test")}
    GRAPHS.parent.mkdir(parents=True, exist_ok=True)
    torch.save(graphs, GRAPHS)
    return (graphs,)


@app.cell
def _(graphs, mo, pd):
    nodes = pd.DataFrame([{"fase": p, "tipe": nt, "simpul": g[nt].num_nodes}
                          for p, g in graphs.items() for nt in g.node_types])
    edges = pd.DataFrame([{"fase": p, "tipe edge": " → ".join(et), "busur": g[et].num_edges}
                          for p, g in graphs.items() for et in g.edge_types])
    mo.vstack([mo.md("### Ukuran graf per fase (disimpan ke `data/processed/graphs.pt`)"),
               mo.hstack([nodes.pivot(index="tipe", columns="fase", values="simpul").reset_index(),
                          edges.pivot(index="tipe edge", columns="fase", values="busur").reset_index()])])
    return


@app.cell
def _(REV_PLAYED, alt, graphs, mo, pd, torch):
    counts = torch.bincount(graphs["test"][REV_PLAYED].edge_index[1]).numpy()
    deg = pd.DataFrame({"laga": counts[counts > 0]})
    hist = alt.Chart(deg).mark_bar().encode(
        x=alt.X("laga:Q", bin=alt.Bin(maxbins=40), title="jumlah laga per pemain"),
        y=alt.Y("count():Q", title="pemain")).properties(width=520, height=220,
                                                          title="Derajat Player (berekor panjang)")
    mo.vstack([mo.md(f"Median laga per pemain: **{deg['laga'].median():.0f}**; maksimum **{deg['laga'].max()}**. "
                     "Banyaknya pemain dengan sedikit laga mendukung arsitektur tanpa embedding per-ID."),
               mo.ui.altair_chart(hist)])
    return


@app.cell
def _(FANOUT, REV_PLAYED, graphs, make_loader, mo, pd):
    rows = []
    for k in (1, 2, 3):
        batch = next(iter(make_loader(graphs["test"], "test", k=k, batch_size=1)))
        earlier = bool((batch["match"].time[1:] < batch["match"].time[0]).all())
        rows.append({"K": k, **{nt: batch[nt].num_nodes for nt in batch.node_types},
                     "semua Match lain lebih awal": earlier})
    mo.vstack([
        mo.md(f"""
        ### Receptive field satu laga uji per K (sampling temporal)
        Fanout: Player ← Match = {FANOUT[REV_PLAYED]} laga terakhir; hub dibatasi 20.

        | K | Informasi baru yang tercapai |
        |---|---|
        | 1 | kedua pemain + busur PLAYED seed, turnamen |
        | 2 | laga lampau kedua pemain (keketatan, durasi), tier, negara, laga se-edisi yang lebih awal |
        | 3 | busur laga lampau: Elo pra-laga lawan lama (kekuatan lawan), turnamen lampau |
        """),
        pd.DataFrame(rows),
    ])
    return


if __name__ == "__main__":
    app.run()
