import marimo

__generated_with = "0.26.1"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 05 · Neo4j: impor, spesifikasi graf, dan ENA

    Notebook tim, dikonversi ke marimo. Kredensial dibaca dari `.env` (`NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD`, `NEO4J_DATABASE`). Impor ulang **mengosongkan database** dan hanya jalan lewat tombol; bagian spesifikasi dan ENA membaca isi database yang sudah ada.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Setup dan Parameter
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Library yang digunakan
    """)


@app.cell
def _():
    import os
    from dotenv import load_dotenv
    from neo4j import GraphDatabase

    import numpy as np
    import pandas as pd

    return GraphDatabase, load_dotenv, np, os, pd


@app.cell
def _(mo):
    show = mo.output.append
    return (show,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Koneksi ke Database
    """)


@app.cell
def _(GraphDatabase, load_dotenv, mo, os):
    load_dotenv()

    URI = os.getenv("NEO4J_URI")
    AUTH = (os.getenv("NEO4J_USER"), os.getenv("NEO4J_PASSWORD"))
    DATABASE = os.getenv("NEO4J_DATABASE", "neo4j")

    mo.stop(not URI, mo.callout(mo.md("`NEO4J_URI` belum diisi di `.env`, notebook berhenti."), kind="warn"))

    driver = GraphDatabase.driver(URI, auth=AUTH)
    driver.verify_connectivity()
    print("Koneksi ke Neo4j berhasil!")
    return DATABASE, driver


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Parameter
    """)


@app.cell
def _(mo):
    from badminton_rubber_game_node_prediction.graph import DATA

    FILE_PATH = DATA
    phase_ui = mo.ui.dropdown(["train", "val", "test"], value="test", label="Fase")
    import_button = mo.ui.run_button(label="Impor ulang (RESET database)", kind="danger")
    mo.hstack([phase_ui, import_button], justify="start")
    return FILE_PATH, import_button, phase_ui


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Constraint dan Impor Batch CSV
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Pembersihan data, perhitungan fitur statistik, dan dan import ke Neo4j
    """)


@app.cell
def _():
    from badminton_rubber_game_node_prediction.features import prepare
    from badminton_rubber_game_node_prediction.neo4j_io import import_graph

    return import_graph, prepare


@app.cell
def _(
    DATABASE,
    FILE_PATH,
    driver,
    import_button,
    import_graph,
    phase_ui,
    prepare,
):
    PHASE = phase_ui.value
    RESET = True
    imported = False

    if import_button.value:
        data = prepare(FILE_PATH, PHASE)
        print(
            data["split"].value_counts().to_dict(),
            "| pemain:", len(set(data["p1"]) | set(data["p2"])),
            "| turnamen:", data["tournament_id"].nunique(),
        )
        import_graph(data, driver=driver, database=DATABASE, reset=RESET)
        imported = True
        print("Impor selesai.")
    return (imported,)


@app.cell
def _(DATABASE, driver, imported, mo):
    with driver.session(database=DATABASE) as _session:
        n_match_db = _session.run("MATCH (m:Match) RETURN count(m) AS c").single()["c"]

    mo.stop(n_match_db == 0 and not imported, mo.callout(mo.md("Database kosong. Tekan tombol impor dulu."), kind="warn"))
    db_ready = True
    return (db_ready,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Spesifikasi Graf (Distribusi data, Simpul, Busur, dan Fitur)
    """)


@app.cell
def _(DATABASE, db_ready, driver, pd, show):
    db_ready
    with driver.session(database=DATABASE) as _session:
        # 1. Persebaran Event & Rubber Game (pakai m.y agar split test tidak terbaca 0 karena masking)
        df_dist_match = pd.DataFrame(
            _session.run("""
                MATCH (m:Match)
                RETURN m.event AS Event,
                       CASE WHEN m.y = 1 THEN 'Rubber (3 Set)' ELSE 'Straight (2 Set)' END AS HasilSet,
                       count(m) AS JumlahLaga
                ORDER BY Event, HasilSet
            """).data()
        )
        df_dist_match["Persentase (%)"] = (
            df_dist_match["JumlahLaga"] / df_dist_match["JumlahLaga"].sum() * 100
        ).round(2)

        # 2. Persebaran Laga & Rasio Rubber per Tier
        df_dist_tier = pd.DataFrame(
            _session.run("""
                MATCH (m:Match)-[:PART_OF]->(:Tournament)-[:HAS_TIER]->(tr:Tier)
                RETURN tr.name AS Tier,
                       count(m) AS JumlahLaga,
                       round(avg(m.y) * 100, 2) AS RasioRubberPersen
                ORDER BY JumlahLaga DESC
            """).data()
        )

        # 3. Persebaran per Split (train / val / test) & Status Masking
        df_dist_split = pd.DataFrame(
            _session.run("""
                MATCH (m:Match)
                RETURN m.split AS Split,
                       count(m) AS JumlahLaga,
                       sum(m.label_known) AS LabelTerlihat,
                       round(avg(m.y) * 100, 2) AS RasioRubberAsliPersen
                ORDER BY JumlahLaga DESC
            """).data()
        )
        df_dist_split["Persentase (%)"] = (
            df_dist_split["JumlahLaga"] / df_dist_split["JumlahLaga"].sum() * 100
        ).round(2)

    print("=== PERSEBARAN EVENT & RUBBER GAME ===")
    show(df_dist_match)

    print("\n=== PERSEBARAN PER TIER ===")
    show(df_dist_tier)

    print("\n=== PERSEBARAN PER SPLIT ===")
    show(df_dist_split)


@app.cell
def _(DATABASE, db_ready, driver, pd, show):
    db_ready
    with driver.session(database=DATABASE) as _session:
        df_nodes = pd.DataFrame(
            _session.run(
                "MATCH (n) RETURN labels(n)[0] AS Simpul, count(n) AS Jumlah ORDER BY Jumlah DESC"
            ).data()
        )
        df_rels = pd.DataFrame(
            _session.run(
                "MATCH ()-[r]->() RETURN type(r) AS Busur, count(r) AS Jumlah ORDER BY Jumlah DESC"
            ).data()
        )

    print(f"Total Simpul: {df_nodes['Jumlah'].sum():,}")
    show(df_nodes)

    print(f"\nTotal Busur: {df_rels['Jumlah'].sum():,}")
    show(df_rels)


@app.cell
def _(DATABASE, db_ready, driver, pd, show):
    db_ready
    node_types = ["Match", "Player", "Tournament", "Tier", "Country"]

    with driver.session(database=DATABASE) as _session:
        df_schema = pd.DataFrame(
            _session.run("""
                MATCH (n)
                UNWIND labels(n) AS TipeSimpul
                UNWIND keys(n) AS NamaProperti
                RETURN TipeSimpul,
                       count(DISTINCT n) AS JumlahSimpul,
                       collect(DISTINCT NamaProperti) AS PropertiTersimpan
                ORDER BY JumlahSimpul DESC
            """).data()
        )
        print("=== SKEMA PROPERTI TIAP SIMPUL DI NEO4J ===")
        show(df_schema)

        for label in node_types:
            df_sample = pd.DataFrame(
                _session.run(f"MATCH (n:{label}) RETURN properties(n) AS props LIMIT 3").data()
            )
            print(f"\n=== SAMPEL FITUR SIMPUL: {label} ===")
            if not df_sample.empty:
                show(pd.json_normalize(df_sample["props"]))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Exploratory Network Analysis (ENA)
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Statistik makro dan derajat per tipe simpul
    """)


@app.cell
def _(DATABASE, db_ready, driver, pd, show):
    db_ready
    with driver.session(database=DATABASE) as _session:
        df_deg_type = pd.DataFrame(
            _session.run("""
                MATCH (n)
                OPTIONAL MATCH (n)-[r]-()
                WITH labels(n)[0] AS TipeSimpul, n, count(r) AS deg
                RETURN TipeSimpul,
                       count(n) AS JumlahSimpul,
                       min(deg) AS MinDerajat,
                       percentileDisc(deg, 0.5) AS MedianDerajat,
                       round(avg(deg), 2) AS RataRataDerajat,
                       max(deg) AS MaxDerajat
                ORDER BY JumlahSimpul DESC
            """).data()
        )

        total_edges = _session.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]

    total_nodes = int(df_deg_type["JumlahSimpul"].sum())
    avg_deg_undirected = (2 * total_edges) / total_nodes
    density_undirected = (2 * total_edges) / (total_nodes * (total_nodes - 1))

    df_macro = pd.DataFrame([
        {"Metrik Makro (Graf Penuh Heterogen)": "Total Simpul (|V|)", "Nilai": f"{total_nodes:,}"},
        {"Metrik Makro (Graf Penuh Heterogen)": "Total Busur Utama (|E|)", "Nilai": f"{total_edges:,}"},
        {"Metrik Makro (Graf Penuh Heterogen)": "Total Busur + Reverse (2|E|)", "Nilai": f"{total_edges * 2:,}"},
        {"Metrik Makro (Graf Penuh Heterogen)": "Rata-rata Derajat Tak Berarah (2|E|/|V|)", "Nilai": f"{avg_deg_undirected:.4f}"},
        {"Metrik Makro (Graf Penuh Heterogen)": "Kepadatan Graf (Density)", "Nilai": f"{density_undirected:.6f}"},
    ])

    print("RINGKASAN MAKRO GRAF PENUH:")
    show(df_macro)

    print("\nSTATISTIK DERAJAT PER TIPE SIMPUL:")
    show(df_deg_type)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Analisis konektivitas
    """)


@app.cell
def _(DATABASE, db_ready, driver, pd, show):
    db_ready
    import networkx as nx

    with driver.session(database=DATABASE) as _session:
        full_edges = _session.run("""
            MATCH (a)-[r]->(b)
            RETURN labels(a)[0] + ':' + coalesce(toString(a.uid), toString(a.key), toString(a.id), a.name, a.code) AS src,
                   labels(b)[0] + ':' + coalesce(toString(b.uid), toString(b.key), toString(b.id), b.name, b.code) AS dst
        """).data()

        match_rows = _session.run("""
            MATCH (p1:Player)-[:PLAYED {side: 1}]->(m:Match)<-[:PLAYED {side: 2}]-(p2:Player)
            RETURN p1.key AS p1, p2.key AS p2, m.uid AS match_uid, m.event AS event
        """).data()

    G_full = nx.Graph()
    G_full.add_edges_from((r["src"], r["dst"]) for r in full_edges)

    G_pm = nx.Graph()
    G_pp_ms = nx.Graph()
    G_pp_ws = nx.Graph()

    for r in match_rows:
        G_pm.add_edge(f"P:{r['p1']}", f"M:{r['match_uid']}")
        G_pm.add_edge(f"P:{r['p2']}", f"M:{r['match_uid']}")
        if r["event"] == "MS":
            G_pp_ms.add_edge(r["p1"], r["p2"])
        elif r["event"] == "WS":
            G_pp_ws.add_edge(r["p1"], r["p2"])

    def summarize_connectivity(name, G):
        comps = sorted(nx.connected_components(G), key=len, reverse=True)
        n_nodes = G.number_of_nodes()
        n_edges = G.number_of_edges()
        gc_size = len(comps[0]) if comps else 0
        second_size = len(comps[1]) if len(comps) > 1 else 0
        isolated_small = sum(1 for c in comps if len(c) <= 10)
        return {
            "Subgraf": name,
            "Simpul (|V|)": n_nodes,
            "Busur Unik (|E|)": n_edges,
            "Rata-rata Derajat": round(2 * n_edges / n_nodes, 2) if n_nodes else 0,
            "Density": round(nx.density(G), 6),
            "Jumlah Komponen (WCC)": len(comps),
            "Ukuran Giant Comp": gc_size,
            "Giant Comp (%)": round(gc_size / n_nodes * 100, 2) if n_nodes else 0,
            "Komponen ke-2": second_size,
            "Komponen Kecil (<=10 simpul)": isolated_small,
        }

    df_conn = pd.DataFrame([
        summarize_connectivity("Graf Penuh (5 Tipe Simpul)", G_full),
        summarize_connectivity("Subgraf Bipartit Player-Match", G_pm),
        summarize_connectivity("Proyeksi Player-Player (MS)", G_pp_ms),
        summarize_connectivity("Proyeksi Player-Player (WS)", G_pp_ws),
    ])

    print("=== ANALISIS KONEKTIVITAS (WCC & DENSITY) ===")
    show(df_conn)
    return G_full, G_pp_ms, G_pp_ws, nx


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Jarak graf
    """)


@app.cell
def _(G_full, G_pp_ms, G_pp_ws, nx, pd, show):
    import random

    def path_metrics(name, G, sample_size=300, seed=42):
        gc_nodes = max(nx.connected_components(G), key=len)
        H = G.subgraph(gc_nodes)
        n = H.number_of_nodes()

        if n <= 600:
            avg_sp = nx.average_shortest_path_length(H)
            diam = nx.diameter(H)
            metode = "Eksak"
        else:
            rng = random.Random(seed)
            sources = rng.sample(list(H.nodes()), min(sample_size, n))
            total_dist, total_pairs, max_dist = 0, 0, 0
            for s in sources:
                lengths = nx.single_source_shortest_path_length(H, s)
                total_dist += sum(lengths.values())
                total_pairs += len(lengths) - 1
                local_max = max(lengths.values())
                if local_max > max_dist:
                    max_dist = local_max
            avg_sp = total_dist / total_pairs
            diam = max_dist
            metode = f"Sampling ({len(sources)} BFS)"

        return {
            "Giant Component": name,
            "Simpul di GC": n,
            "Rata-rata Jarak (Avg Shortest Path)": round(avg_sp, 3),
            "Diameter (Maks Jarak)": diam,
            "Transitivity (Global Clustering)": round(nx.transitivity(H), 4),
            "Metode Hitung": metode,
        }

    df_paths = pd.DataFrame([
        path_metrics("Proyeksi Player-Player (MS)", G_pp_ms),
        path_metrics("Proyeksi Player-Player (WS)", G_pp_ws),
        path_metrics("Graf Penuh (5 Tipe Simpul)", G_full),
    ])

    print("=== METRIK JARAK & CLUSTERING PADA GIANT COMPONENT ===")
    show(df_paths)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Analisis Sparsity
    """)


@app.cell
def _(DATABASE, db_ready, driver, np, pd, show):
    db_ready
    def gini(arr):
        x = np.sort(np.asarray(arr, dtype=float))
        n = len(x)
        if n == 0 or x.sum() == 0:
            return 0.0
        idx = np.arange(1, n + 1)
        return float((2 * np.sum(idx * x) / (n * np.sum(x))) - (n + 1) / n)

    with driver.session(database=DATABASE) as _session:
        df_p_deg = pd.DataFrame(
            _session.run("""
                MATCH (p:Player)
                OPTIONAL MATCH (p)-[:PLAYED]->(m:Match)
                RETURN p.key AS player, p.is_female AS is_female, count(m) AS n_matches
            """).data()
        )

        df_country = pd.DataFrame(
            _session.run("""
                MATCH (c:Country)
                OPTIONAL MATCH (p:Player)-[:REPRESENTS]->(c)
                WITH c, count(DISTINCT p) AS n_players
                OPTIONAL MATCH (t:Tournament)-[:HOSTED_IN]->(c)
                RETURN c.code AS country, n_players, count(DISTINCT t) AS n_hosted
            """).data()
        )

        df_match = pd.DataFrame(
            _session.run("""
                MATCH (m:Match)-[:PART_OF]->(t:Tournament)-[:HAS_TIER]->(tr:Tier)
                RETURN m.uid AS uid, m.split AS split, toString(m.time) AS match_time,
                       t.id AS tournament_id, t.year AS year, tr.name AS tier,
                       m.h2h_known AS h2h_known, m.h2h_log_n AS h2h_log_n,
                       m.label_known AS label_known, m.duration_known AS duration_known
            """).data()
        )

        df_pm = pd.DataFrame(
            _session.run("""
                MATCH (p:Player)-[r:PLAYED]->(m:Match)
                RETURN p.key AS player, m.uid AS uid, m.split AS split,
                       toString(m.time) AS match_time,
                       r.side AS side, r.has_history AS has_history,
                       r.log_n_prev AS log_n_prev, r.known_frac AS known_frac
            """).data()
        )

    df_match["match_time"] = pd.to_datetime(df_match["match_time"])
    df_pm["match_time"] = pd.to_datetime(df_pm["match_time"])

    m_cnt = df_p_deg["n_matches"]
    df_struct_sparsity = pd.DataFrame([
        {"Indikator Sparsity Struktural": "Pemain hanya bertanding 1 kali", "Jumlah": int((m_cnt == 1).sum()), "Persentase (%)": round((m_cnt == 1).mean() * 100, 2)},
        {"Indikator Sparsity Struktural": "Pemain bertanding < 5 kali", "Jumlah": int((m_cnt < 5).sum()), "Persentase (%)": round((m_cnt < 5).mean() * 100, 2)},
        {"Indikator Sparsity Struktural": "Pemain bertanding < 10 kali", "Jumlah": int((m_cnt < 10).sum()), "Persentase (%)": round((m_cnt < 10).mean() * 100, 2)},
        {"Indikator Sparsity Struktural": "Koefisien Gini Distribusi Laga Pemain", "Jumlah": "-", "Persentase (%)": round(gini(m_cnt), 4)},
        {"Indikator Sparsity Struktural": "Negara dengan <= 2 atlet", "Jumlah": int((df_country["n_players"] <= 2).sum()), "Persentase (%)": round((df_country["n_players"] <= 2).mean() * 100, 2)},
        {"Indikator Sparsity Struktural": "Negara tidak pernah jadi tuan rumah (0 HOSTED_IN)", "Jumlah": int((df_country["n_hosted"] == 0).sum()), "Persentase (%)": round((df_country["n_hosted"] == 0).mean() * 100, 2)},
    ])

    df_match["n_h2h_prev"] = np.rint(np.expm1(df_match["h2h_log_n"])).astype(int)

    df_h2h_tier = (
        df_match.groupby("tier")
        .agg(
            TotalLaga=("uid", "count"),
            TanpaH2H_Pct=("n_h2h_prev", lambda s: round((s == 0).mean() * 100, 2)),
            H2H_Terlihat_Pct=("h2h_known", lambda s: round(s.mean() * 100, 2)),
            Rematch_3Plus_Pct=("n_h2h_prev", lambda s: round((s >= 3).mean() * 100, 2)),
            DurasiKosong_PadaBerlabel_Pct=(
                "duration_known",
                lambda s: round(
                    (1 - s[df_match.loc[s.index, "label_known"] == 1].mean()) * 100, 2
                ) if (df_match.loc[s.index, "label_known"] == 1).any() else np.nan,
            ),
        )
        .sort_values("TotalLaga", ascending=False)
        .reset_index()
    )

    print("=== 1. SPARSITY STRUKTURAL (LONG-TAIL & GINI) ===")
    show(df_struct_sparsity)

    print("\n=== 2. SPARSITY RELASIONAL (H2H) & DURASI KOSONG PER TIER ===")
    show(df_h2h_tier)
    return df_match, df_pm


@app.cell
def _(df_match, df_pm, np, pd, show):
    df_pm["n_prev"] = np.rint(np.expm1(df_pm["log_n_prev"])).astype(int)
    df_pm_s = df_pm.sort_values(["player", "match_time", "uid"]).reset_index(drop=True)
    df_pm_s["rest_days"] = df_pm_s.groupby("player")["match_time"].diff().dt.total_seconds() / 86400.0

    cs_match = (
        df_pm_s.groupby(["uid", "split"])["has_history"]
        .sum()
        .reset_index(name="n_exp_players")
    )
    df_cs_match = (
        cs_match.groupby("split")["n_exp_players"]
        .agg(
            TotalLaga="count",
            KeduanyaDebutan_Pct=lambda s: round((s == 0).mean() * 100, 2),
            SatuDebutan_Pct=lambda s: round((s == 1).mean() * 100, 2),
            KeduanyaBerpengalaman_Pct=lambda s: round((s == 2).mean() * 100, 2),
        )
        .reindex(["train", "val", "test"])
        .reset_index()
    )

    p_train = set(df_pm_s.loc[df_pm_s["split"] == "train", "player"])
    p_train_val = set(df_pm_s.loc[df_pm_s["split"].isin(["train", "val"]), "player"])

    unseen_rows = []
    for sp, ref_name, ref_set in [
        ("val", "train", p_train),
        ("test", "train", p_train),
        ("test", "train + val", p_train_val),
    ]:
        sub = df_pm_s[df_pm_s["split"] == sp]
        sp_players = set(sub["player"])
        unseen_p = sp_players - ref_set
        match_has_unseen = sub.groupby("uid")["player"].apply(lambda s: any(p in unseen_p for p in s))
        unseen_rows.append({
            "Split Evaluasi": sp,
            "Referensi Riwayat": ref_name,
            "Total Pemain Aktif": len(sp_players),
            "Pemain Baru (Unseen)": len(unseen_p),
            "Pemain Baru (%)": round(len(unseen_p) / len(sp_players) * 100, 2),
            "Laga dgn >=1 Pemain Baru (%)": round(match_has_unseen.mean() * 100, 2),
        })
    df_unseen = pd.DataFrame(unseen_rows)

    df_obs = (
        df_pm_s.groupby("split")
        .agg(
            RataRata_known_frac=("known_frac", lambda s: round(s.mean(), 4)),
            RiwayatTutupTotal_Pct=(
                "known_frac",
                lambda s: round(((s == 0) & (df_pm_s.loc[s.index, "has_history"] == 1)).mean() * 100, 2),
            ),
            Hiatus_Lebih90Hari_Pct=("rest_days", lambda s: round((s > 90).mean() * 100, 2)),
            Hiatus_Lebih180Hari_Pct=("rest_days", lambda s: round((s > 180).mean() * 100, 2)),
        )
        .reindex(["train", "val", "test"])
        .reset_index()
    )

    df_match["n_prev_tourney"] = (
        df_match.groupby("tournament_id")["match_time"].rank(method="min") - 1
    ).astype(int)

    df_fanout = pd.DataFrame([
        {
            "Target Sampling": "Player -> Match lampau (Fanout = 10)",
            "Kosong (= 0) %": round((df_pm_s["n_prev"] == 0).mean() * 100, 2),
            "Under-Saturated (1..9) %": round(((df_pm_s["n_prev"] >= 1) & (df_pm_s["n_prev"] < 10)).mean() * 100, 2),
            "Tepat Penuh (= 10) %": round((df_pm_s["n_prev"] == 10).mean() * 100, 2),
            "Terpotong / Truncated (> 10) %": round((df_pm_s["n_prev"] > 10).mean() * 100, 2),
        },
        {
            "Target Sampling": "Tournament -> Match lampau (Fanout = 20)",
            "Kosong (= 0) %": round((df_match["n_prev_tourney"] == 0).mean() * 100, 2),
            "Under-Saturated (1..19) %": round(((df_match["n_prev_tourney"] >= 1) & (df_match["n_prev_tourney"] < 20)).mean() * 100, 2),
            "Tepat Penuh (= 20) %": round((df_match["n_prev_tourney"] == 20).mean() * 100, 2),
            "Terpotong / Truncated (> 20) %": round((df_match["n_prev_tourney"] > 20).mean() * 100, 2),
        },
    ])

    print("=== 3. COLD-START LEVEL PERTANDINGAN PER SPLIT ===")
    show(df_cs_match)

    print("\n=== 4. COLD-START INDUKTIF (UNSEEN PLAYERS) ===")
    show(df_unseen)

    print("\n=== 5. SPARSITY OBSERVASI (MASKING & LONG HIATUS) ===")
    show(df_obs)

    print("\n=== 6. SATURASI VS PEMOTONGAN FANOUT SAMPLING ===")
    show(df_fanout)


if __name__ == "__main__":
    app.run()
