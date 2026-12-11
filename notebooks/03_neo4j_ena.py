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
    ## Setup dan Parameter
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Library yang digunakan
    """)


@app.cell
def _():
    import argparse
    import os
    from collections import defaultdict, deque
    from dotenv import load_dotenv
    from neo4j import GraphDatabase

    import numpy as np
    import pandas as pd
    from tqdm import tqdm

    return GraphDatabase, defaultdict, deque, load_dotenv, np, os, pd, tqdm


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Koneksi ke Database
    """)


@app.cell
def _(GraphDatabase, load_dotenv, os):
    load_dotenv()

    URI = os.getenv("NEO4J_URI")
    AUTH = (os.getenv("NEO4J_USER"), os.getenv("NEO4J_PASSWORD"))
    DATABASE = os.getenv("NEO4J_DATABASE", "neo4j")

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
def _():
    FILE_PATH = "../data/badminton-match.csv"
    PHASE = "test" 
    RESET = True
    DRY_RUN = False
    return DRY_RUN, FILE_PATH, PHASE, RESET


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
def _(DATABASE, defaultdict, deque, np, pd, tqdm):
    PHASES = {'train': (['train'], ['train']), 'val': (['train', 'val'], ['train']), 'test': (['train', 'val', 'test'], ['train', 'val'])}

    def parse_round(label):
        if 'Group' in label:
            return (0, 1, 0.0)
        if label in ('R1', 'R2', 'R3'):
            return (0, 1, int(label[1]) / 10)
    # ---------- 1. Pembersihan ----------
        table = {'R64': 1, 'R32': 2, 'R16': 3, 'Round of 16': 3, 'QF': 4, 'Quarterfinals': 4, 'SF': 5, 'Semi-finals': 5, '3/4': 5, 'Final': 6}
        stage = table[label]
        return (stage, 0, 5.5 if label == '3/4' else float(stage))

    def load(path):
        df = pd.read_csv(path, encoding='utf-8-sig', dtype={'match_code': str})
        for i in ('1', '2'):
            df[f'p{i}'] = df[f'player{i}'].str.strip().str.lower()
        df = df.drop_duplicates(['tournament_id', 'event', 'round', 'p1', 'p2']).copy()
        for c in ('country1', 'country2', 'country_host'):
            df[c] = df[c].fillna('UNK').str.strip().str.upper()
        df[['tahap', 'is_group', 'order']] = [parse_round(r) for r in df['round']]
        df['match_uid'] = df['tournament_id'].astype(str) + '_' + df['match_code']
        assert df['match_uid'].is_unique
        return fix_time(df)

    def fix_time(df):
        t = pd.to_datetime(df['match_time'])
        day = t.dt.normalize()
        midnight = t == day
        mixed = midnight.groupby([df['tournament_id'], day]).transform('any')
        df['t'] = t.where(~mixed, day)
        last, fixed = ({}, {})
        for r in df.sort_values(['tournament_id', 'order', 't', 'match_uid']).itertuples():
            keys = [(r.tournament_id, r.p1), (r.tournament_id, r.p2)]
            prev = [last[k] + pd.Timedelta(minutes=1) for k in keys if k in last]
            fixed[r.Index] = max([r.t, *prev])
            for k in keys:
                last[k] = fixed[r.Index]
        df['t'] = pd.Series(fixed)
        return df.sort_values(['t', 'match_uid']).reset_index(drop=True)

    def add_split(df):
        g = df.groupby('tournament_id')['t'].agg(['min', 'size']).sort_values('min')
        mid = (g['size'].cumsum() - g['size'] / 2) / len(df)
        split = pd.Series(np.select([mid <= 0.7, mid <= 0.85], ['train', 'val'], 'test'), index=g.index)
        df['split'] = df['tournament_id'].map(split)
        return df

    def build_features(df, visible):
        elo = defaultdict(lambda: 1500.0)
        times = defaultdict(list)
        seen = defaultdict(list)
        h2h = defaultdict(lambda: [0, 0, 0])
        rows = []
        for t, group in df.groupby('t', sort=True):
            for r in group.itertuples():
                pair = h2h[frozenset((r.p1, r.p2))]
                row = {'idx': r.Index, 'h2h_log_n': np.log1p(pair[0]), 'h2h_known': int(pair[1] > 0), 'h2h_rubber_rate': pair[2] / pair[1] if pair[1] else 0.0, 'abs_elo_diff': abs(elo[r.p1] - elo[r.p2])}
                for s, p, country in (('p1', r.p1, r.country1), ('p2', r.p2, r.country2)):
                    past, vis = (times[p], seen[p])
                    n, last10 = (len(past), deque(vis, maxlen=10))
                    n14 = 0
                    for x in reversed(past):
                        if t - x > pd.Timedelta(days=14):
                            break
    # ---------- 2. Fitur as-of (hanya laga dengan waktu < t) ----------
                        n14 = n14 + 1
                    row.update({f'{s}_at_home': int(country == r.country_host), f'{s}_elo': elo[p], f'{s}_log_n_prev': np.log1p(n), f'{s}_has_history': int(n > 0), f'{s}_rest': (t - past[-1]).total_seconds() / 86400 if n else np.nan, f'{s}_known_frac': len(vis) / n if n else 0.0, f'{s}_win_rate': np.mean([v[0] for v in vis]) if vis else 0.0, f'{s}_rubber_rate': np.mean([v[1] for v in vis]) if vis else 0.0, f'{s}_n_match_14d': n14, f'{s}_rubber_rate_last10': np.mean([v[1] for v in last10]) if vis else 0.0, f'{s}_elo_change_last10': elo[p] - last10[0][2] if vis else 0.0})
                rows.append(row)
            for r in group.itertuples():
                pair = h2h[frozenset((r.p1, r.p2))]
                pair[0] = pair[0] + 1
                times[r.p1].append(t)
                times[r.p2].append(t)
                if r.split not in visible:
                    continue
                rubber, won1 = (int(r.jumlah_set == 3), int(r.winner_side == 1))
                r1, r2 = (elo[r.p1], elo[r.p2])
                delta = 32 * (won1 - 1 / (1 + 10 ** ((r2 - r1) / 400)))
                elo[r.p1], elo[r.p2] = (r1 + delta, r2 - delta)
                seen[r.p1].append((won1, rubber, r1))
                seen[r.p2].append((1 - won1, rubber, r2))
                pair[1] = pair[1] + 1
                pair[2] = pair[2] + rubber
        return df.join(pd.DataFrame(rows).set_index('idx'))

    def prepare(path, phase):
        in_graph, visible = PHASES[phase]
        df = add_split(load(path))
        df = build_features(df[df['split'].isin(in_graph)].copy(), visible)
        train = df[df['split'] == 'train']

        def z(cols, name):
            ref = pd.concat([train[c] for c in cols])
            for c, out in zip(cols, name):
                df[out] = ((df[c] - ref.mean()) / ref.std()).fillna(0.0)
        z(['p1_elo', 'p2_elo'], ['p1_elo_z', 'p2_elo_z'])
        z(['p1_rest', 'p2_rest'], ['p1_rest_z', 'p2_rest_z'])
        z(['abs_elo_diff'], ['abs_elo_diff_z'])
        z(['duration_min'], ['duration_z'])
        known = df['split'].isin(visible)
        df['label_known'] = known.astype(int)
        df['y'] = (df['jumlah_set'] == 3).astype(int)
        df['is_rubber'] = df['y'] * known
        df['duration_known'] = (known & df['duration_min'].notna()).astype(int)
        df['duration_z'] = df['duration_z'] * df['duration_known']
        df['p1_won'] = ((df['winner_side'] == 1) & known).astype(int)
        df['p2_won'] = ((df['winner_side'] == 2) & known).astype(int)
        df['p1_label_known'] = df['p2_label_known'] = df['label_known']
        df['is_female'] = (df['event'] == 'WS').astype(int)
        df['n_home'] = df['p1_at_home'] + df['p2_at_home']
        df['same_country'] = (df['country1'] == df['country2']).astype(int)
        draw = {}
        for tid, g in df.groupby('tournament_id'):
            sizes = []
            for _, e in g.groupby('event'):
                first = e['round'].map({'R64': 64, 'R32': 32, 'R16': 16}).max()
                if e['is_group'].any() or pd.isna(first):
                    first = len(set(e['p1']) | set(e['p2']))
                sizes.append(first)
            draw[tid] = float(np.log2(max(sizes)))
        df['log_draw_size'] = df['tournament_id'].map(draw)
        df['has_group'] = df.groupby('tournament_id')['is_group'].transform('max')
        df['tournament_time'] = df.groupby('tournament_id')['t'].transform('min').dt.normalize() - pd.Timedelta(minutes=1)
        return df
    CONSTRAINTS = [f'CREATE CONSTRAINT {label.lower()}_key IF NOT EXISTS FOR (n:{label}) REQUIRE n.{key} IS UNIQUE' for label, key in [('Player', 'key'), ('Match', 'uid'), ('Tournament', 'id'), ('Tier', 'name'), ('Country', 'code')]]
    MATCH_PROPS = ['tahap', 'is_group', 'is_female', 'n_home', 'same_country', 'abs_elo_diff_z', 'h2h_log_n', 'h2h_known', 'h2h_rubber_rate', 'label_known', 'is_rubber', 'duration_z', 'duration_known', 'y', 'split', 'round', 'event']
    PLAYED_PROPS = ['at_home', 'elo_z', 'log_n_prev', 'has_history', 'rest_z', 'known_frac', 'win_rate', 'rubber_rate', 'n_match_14d', 'rubber_rate_last10', 'elo_change_last10', 'label_known', 'won']
    IMPORT_QUERY = '\nUNWIND $batch AS row\n\nMERGE (t:Tournament {id: row.tournament_id})\n  SET t.name = row.tournament, t.year = row.year,\n      t.log_draw_size = row.log_draw_size, t.has_group = row.has_group,\n      t.time = localdatetime(row.tournament_time)\nMERGE (tier:Tier {name: row.tier})\nMERGE (host:Country {code: row.country_host})\nMERGE (t)-[:HAS_TIER]->(tier)\nMERGE (t)-[:HOSTED_IN]->(host)\n\nMERGE (m:Match {uid: row.match_uid})\n  SET m += row.match_props, m.time = localdatetime(row.time)\nMERGE (m)-[:PART_OF]->(t)\n\nWITH row, m\nUNWIND row.players AS pl\nMERGE (p:Player {key: pl.key})\n  ON CREATE SET p.name = pl.name, p.is_female = row.match_props.is_female,\n                p.country = pl.country\nMERGE (p)-[e:PLAYED {side: pl.side}]->(m)\n  SET e += pl.props\n'
    REPRESENTS_QUERY = '\nMATCH (p:Player)\nMERGE (c:Country {code: p.country})\nMERGE (p)-[:REPRESENTS]->(c)\n'
    RESET_QUERY = '\nMATCH (n) WHERE n:Player OR n:Match OR n:Tournament OR n:Tier OR n:Country\nCALL (n) { DETACH DELETE n } IN TRANSACTIONS OF 5000 ROWS\n'

    def to_records(chunk):
        records = []
        for r in chunk.to_dict(orient='records'):
            players = [{'side': i, 'key': r[f'p{i}'], 'name': r[f'player{i}'], 'country': r[f'country{i}'], 'props': {k: r[f'p{i}_{k}'] for k in PLAYED_PROPS}} for i in (1, 2)]
            records.append({**{k: r[k] for k in ['match_uid', 'tournament_id', 'tournament', 'year', 'tier', 'country_host', 'log_draw_size', 'has_group']}, 'time': r['t'].isoformat(), 'tournament_time': r['tournament_time'].isoformat(), 'match_props': {k: r[k] for k in MATCH_PROPS}, 'players': players})
        return records

    def import_graph(df, driver, database=DATABASE, reset=False, batch_size=1000):
        with driver.session(database=database) as session:
            write_tx = session.execute_write if hasattr(session, 'execute_write') else session.write_transaction
            if reset:
                try:
                    session.run(RESET_QUERY).consume()
                except Exception:
                    session.run('MATCH (n) WHERE n:Player OR n:Match OR n:Tournament OR n:Tier OR n:Country DETACH DELETE n').consume()
            for q in CONSTRAINTS:
                session.run(q).consume()
            for start in tqdm(range(0, len(df), batch_size), desc='Impor batch'):
                batch = to_records(df.iloc[start:start + batch_size])
                write_tx(lambda tx, b=batch: tx.run(IMPORT_QUERY, batch=b).consume())
    # ---------- 3. Impor ke Neo4j (Terhubung dengan driver dari Sel 1) ----------
            write_tx(lambda tx: tx.run(REPRESENTS_QUERY).consume())  # Otomatis mendukung neo4j driver v5 (execute_write) & v4 (write_transaction)  # Fallback jika versi server Neo4j belum mendukung CALL (n)

    return import_graph, prepare


@app.cell
def _(
    DATABASE,
    DRY_RUN,
    FILE_PATH,
    PHASE,
    RESET,
    display,
    driver,
    import_graph,
    prepare,
):
    data = prepare(FILE_PATH, PHASE)
    print(
        data["split"].value_counts().to_dict(),
        "| pemain:", len(set(data["p1"]) | set(data["p2"])),
        "| turnamen:", data["tournament_id"].nunique(),
    )

    if DRY_RUN:
        data.to_csv("features_preview.csv", index=False)
        display(data.head(3))
    else:
        import_graph(data, driver=driver, database=DATABASE, reset=RESET)
        print("Impor selesai.")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Spesifikasi Graf (Distribusi data, Simpul, Busur, dan Fitur)
    """)


@app.cell
def _(DATABASE, display, driver, pd):
    with driver.session(database=DATABASE) as _session:
        df_dist_match = pd.DataFrame(_session.run("\n            MATCH (m:Match)\n            RETURN m.event AS Event,\n                   CASE WHEN m.y = 1 THEN 'Rubber (3 Set)' ELSE 'Straight (2 Set)' END AS HasilSet,\n                   count(m) AS JumlahLaga\n            ORDER BY Event, HasilSet\n        ").data())  # 1. Persebaran Event & Rubber Game (pakai m.y agar split test tidak terbaca 0 karena masking)
        df_dist_match['Persentase (%)'] = (df_dist_match['JumlahLaga'] / df_dist_match['JumlahLaga'].sum() * 100).round(2)
        df_dist_tier = pd.DataFrame(_session.run('\n            MATCH (m:Match)-[:PART_OF]->(:Tournament)-[:HAS_TIER]->(tr:Tier)\n            RETURN tr.name AS Tier,\n                   count(m) AS JumlahLaga,\n                   round(avg(m.y) * 100, 2) AS RasioRubberPersen\n            ORDER BY JumlahLaga DESC\n        ').data())
        df_dist_split = pd.DataFrame(_session.run('\n            MATCH (m:Match)\n            RETURN m.split AS Split,\n                   count(m) AS JumlahLaga,\n                   sum(m.label_known) AS LabelTerlihat,\n                   round(avg(m.y) * 100, 2) AS RasioRubberAsliPersen\n            ORDER BY JumlahLaga DESC\n        ').data())
        df_dist_split['Persentase (%)'] = (df_dist_split['JumlahLaga'] / df_dist_split['JumlahLaga'].sum() * 100).round(2)
    print('=== PERSEBARAN EVENT & RUBBER GAME ===')
    display(df_dist_match)
    print('\n=== PERSEBARAN PER TIER ===')
    display(df_dist_tier)
    print('\n=== PERSEBARAN PER SPLIT ===')
    display(df_dist_split)  # 2. Persebaran Laga & Rasio Rubber per Tier  # 3. Persebaran per Split (train / val / test) & Status Masking


@app.cell
def _(DATABASE, display, driver, pd):
    with driver.session(database=DATABASE) as _session:
        df_nodes = pd.DataFrame(_session.run('MATCH (n) RETURN labels(n)[0] AS Simpul, count(n) AS Jumlah ORDER BY Jumlah DESC').data())
        df_rels = pd.DataFrame(_session.run('MATCH ()-[r]->() RETURN type(r) AS Busur, count(r) AS Jumlah ORDER BY Jumlah DESC').data())
    print(f"Total Simpul: {df_nodes['Jumlah'].sum():,}")
    display(df_nodes)
    print(f"\nTotal Busur: {df_rels['Jumlah'].sum():,}")
    display(df_rels)


@app.cell
def _(DATABASE, display, driver, pd):
    node_types = ['Match', 'Player', 'Tournament', 'Tier', 'Country']
    with driver.session(database=DATABASE) as _session:
        df_schema = pd.DataFrame(_session.run('\n            MATCH (n)\n            UNWIND labels(n) AS TipeSimpul\n            UNWIND keys(n) AS NamaProperti\n            RETURN TipeSimpul,\n                   count(DISTINCT n) AS JumlahSimpul,\n                   collect(DISTINCT NamaProperti) AS PropertiTersimpan\n            ORDER BY JumlahSimpul DESC\n        ').data())
        print('=== SKEMA PROPERTI TIAP SIMPUL DI NEO4J ===')
        display(df_schema)
        for label in node_types:
            df_sample = pd.DataFrame(_session.run(f'MATCH (n:{label}) RETURN properties(n) AS props LIMIT 3').data())
            print(f'\n=== SAMPEL FITUR SIMPUL: {label} ===')
            if not df_sample.empty:
                display(pd.json_normalize(df_sample['props']))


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
def _(DATABASE, display, driver, pd):
    with driver.session(database=DATABASE) as _session:
        df_deg_type = pd.DataFrame(_session.run('\n            MATCH (n)\n            OPTIONAL MATCH (n)-[r]-()\n            WITH labels(n)[0] AS TipeSimpul, n, count(r) AS deg\n            RETURN TipeSimpul,\n                   count(n) AS JumlahSimpul,\n                   min(deg) AS MinDerajat,\n                   percentileDisc(deg, 0.5) AS MedianDerajat,\n                   round(avg(deg), 2) AS RataRataDerajat,\n                   max(deg) AS MaxDerajat\n            ORDER BY JumlahSimpul DESC\n        ').data())
        total_edges = _session.run('MATCH ()-[r]->() RETURN count(r) AS c').single()['c']
    total_nodes = int(df_deg_type['JumlahSimpul'].sum())
    avg_deg_undirected = 2 * total_edges / total_nodes
    density_undirected = 2 * total_edges / (total_nodes * (total_nodes - 1))
    df_macro = pd.DataFrame([{'Metrik Makro (Graf Penuh Heterogen)': 'Total Simpul (|V|)', 'Nilai': f'{total_nodes:,}'}, {'Metrik Makro (Graf Penuh Heterogen)': 'Total Busur Utama (|E|)', 'Nilai': f'{total_edges:,}'}, {'Metrik Makro (Graf Penuh Heterogen)': 'Total Busur + Reverse (2|E|)', 'Nilai': f'{total_edges * 2:,}'}, {'Metrik Makro (Graf Penuh Heterogen)': 'Rata-rata Derajat Tak Berarah (2|E|/|V|)', 'Nilai': f'{avg_deg_undirected:.4f}'}, {'Metrik Makro (Graf Penuh Heterogen)': 'Kepadatan Graf (Density)', 'Nilai': f'{density_undirected:.6f}'}])
    print('RINGKASAN MAKRO GRAF PENUH:')
    display(df_macro)
    print('\nSTATISTIK DERAJAT PER TIPE SIMPUL:')
    display(df_deg_type)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Analisis konektivitas
    """)


@app.cell
def _(DATABASE, display, driver, pd):
    import networkx as nx
    with driver.session(database=DATABASE) as _session:
        full_edges = _session.run("\n        MATCH (a)-[r]->(b)\n        RETURN labels(a)[0] + ':' + coalesce(toString(a.uid), toString(a.key), toString(a.id), a.name, a.code) AS src,\n               labels(b)[0] + ':' + coalesce(toString(b.uid), toString(b.key), toString(b.id), b.name, b.code) AS dst\n    ").data()
        match_rows = _session.run('\n        MATCH (p1:Player)-[:PLAYED {side: 1}]->(m:Match)<-[:PLAYED {side: 2}]-(p2:Player)\n        RETURN p1.key AS p1, p2.key AS p2, m.uid AS match_uid, m.event AS event\n    ').data()
    G_full = nx.Graph()
    G_full.add_edges_from(((r['src'], r['dst']) for r in full_edges))
    G_pm = nx.Graph()
    G_pp_ms = nx.Graph()
    G_pp_ws = nx.Graph()
    for r in match_rows:
        G_pm.add_edge(f"P:{r['p1']}", f"M:{r['match_uid']}")
        G_pm.add_edge(f"P:{r['p2']}", f"M:{r['match_uid']}")
        if r['event'] == 'MS':
            G_pp_ms.add_edge(r['p1'], r['p2'])
        elif r['event'] == 'WS':
            G_pp_ws.add_edge(r['p1'], r['p2'])

    def summarize_connectivity(name, G):
        comps = sorted(nx.connected_components(G), key=len, reverse=True)
        n_nodes = G.number_of_nodes()
        n_edges = G.number_of_edges()
        gc_size = len(comps[0]) if comps else 0
        second_size = len(comps[1]) if len(comps) > 1 else 0
        isolated_small = sum((1 for c in comps if len(c) <= 10))
        return {'Subgraf': name, 'Simpul (|V|)': n_nodes, 'Busur Unik (|E|)': n_edges, 'Rata-rata Derajat': round(2 * n_edges / n_nodes, 2) if n_nodes else 0, 'Density': round(nx.density(G), 6), 'Jumlah Komponen (WCC)': len(comps), 'Ukuran Giant Comp': gc_size, 'Giant Comp (%)': round(gc_size / n_nodes * 100, 2) if n_nodes else 0, 'Komponen ke-2': second_size, 'Komponen Kecil (<=10 simpul)': isolated_small}
    df_conn = pd.DataFrame([summarize_connectivity('Graf Penuh (5 Tipe Simpul)', G_full), summarize_connectivity('Subgraf Bipartit Player-Match', G_pm), summarize_connectivity('Proyeksi Player-Player (MS)', G_pp_ms), summarize_connectivity('Proyeksi Player-Player (WS)', G_pp_ws)])
    print('=== ANALISIS KONEKTIVITAS (WCC & DENSITY) ===')
    display(df_conn)
    return G_full, G_pp_ms, G_pp_ws, nx


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Jarak graf
    """)


@app.cell
def _(G_full, G_pp_ms, G_pp_ws, display, nx, pd):
    import random

    def path_metrics(name, G, sample_size=300, seed=42):
        gc_nodes = max(nx.connected_components(G), key=len)
        H = G.subgraph(gc_nodes)
        n = H.number_of_nodes()
        if n <= 600:
            avg_sp = nx.average_shortest_path_length(H)
            diam = nx.diameter(H)
            metode = 'Eksak'
        else:
            rng = random.Random(seed)
            sources = rng.sample(list(H.nodes()), min(sample_size, n))
            total_dist, total_pairs, max_dist = (0, 0, 0)
            for s in sources:
                lengths = nx.single_source_shortest_path_length(H, s)
                total_dist = total_dist + sum(lengths.values())
                total_pairs = total_pairs + (len(lengths) - 1)
                local_max = max(lengths.values())
                if local_max > max_dist:
                    max_dist = local_max
            avg_sp = total_dist / total_pairs
            diam = max_dist
            metode = f'Sampling ({len(sources)} BFS)'
        return {'Giant Component': name, 'Simpul di GC': n, 'Rata-rata Jarak (Avg Shortest Path)': round(avg_sp, 3), 'Diameter (Maks Jarak)': diam, 'Transitivity (Global Clustering)': round(nx.transitivity(H), 4), 'Metode Hitung': metode}
    df_paths = pd.DataFrame([path_metrics('Proyeksi Player-Player (MS)', G_pp_ms), path_metrics('Proyeksi Player-Player (WS)', G_pp_ws), path_metrics('Graf Penuh (5 Tipe Simpul)', G_full)])
    print('=== METRIK JARAK & CLUSTERING PADA GIANT COMPONENT ===')
    display(df_paths)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Analisis Sparsity
    """)


@app.cell
def _(DATABASE, display, driver, np, pd):
    def gini(arr):
        x = np.sort(np.asarray(arr, dtype=float))
        n = len(x)
        if n == 0 or x.sum() == 0:
            return 0.0
        idx = np.arange(1, n + 1)
        return float(2 * np.sum(idx * x) / (n * np.sum(x)) - (n + 1) / n)
    with driver.session(database=DATABASE) as _session:
        df_p_deg = pd.DataFrame(_session.run('\n            MATCH (p:Player)\n            OPTIONAL MATCH (p)-[:PLAYED]->(m:Match)\n            RETURN p.key AS player, p.is_female AS is_female, count(m) AS n_matches\n        ').data())
        df_country = pd.DataFrame(_session.run('\n            MATCH (c:Country)\n            OPTIONAL MATCH (p:Player)-[:REPRESENTS]->(c)\n            WITH c, count(DISTINCT p) AS n_players\n            OPTIONAL MATCH (t:Tournament)-[:HOSTED_IN]->(c)\n            RETURN c.code AS country, n_players, count(DISTINCT t) AS n_hosted\n        ').data())
        df_match = pd.DataFrame(_session.run('\n            MATCH (m:Match)-[:PART_OF]->(t:Tournament)-[:HAS_TIER]->(tr:Tier)\n            RETURN m.uid AS uid, m.split AS split, toString(m.time) AS match_time,\n                   t.id AS tournament_id, t.year AS year, tr.name AS tier,\n                   m.h2h_known AS h2h_known, m.h2h_log_n AS h2h_log_n,\n                   m.label_known AS label_known, m.duration_known AS duration_known\n        ').data())
        df_pm = pd.DataFrame(_session.run('\n            MATCH (p:Player)-[r:PLAYED]->(m:Match)\n            RETURN p.key AS player, m.uid AS uid, m.split AS split,\n                   toString(m.time) AS match_time,\n                   r.side AS side, r.has_history AS has_history,\n                   r.log_n_prev AS log_n_prev, r.known_frac AS known_frac\n        ').data())
    df_match['match_time'] = pd.to_datetime(df_match['match_time'])
    df_pm['match_time'] = pd.to_datetime(df_pm['match_time'])
    m_cnt = df_p_deg['n_matches']
    df_struct_sparsity = pd.DataFrame([{'Indikator Sparsity Struktural': 'Pemain hanya bertanding 1 kali', 'Jumlah': int((m_cnt == 1).sum()), 'Persentase (%)': round((m_cnt == 1).mean() * 100, 2)}, {'Indikator Sparsity Struktural': 'Pemain bertanding < 5 kali', 'Jumlah': int((m_cnt < 5).sum()), 'Persentase (%)': round((m_cnt < 5).mean() * 100, 2)}, {'Indikator Sparsity Struktural': 'Pemain bertanding < 10 kali', 'Jumlah': int((m_cnt < 10).sum()), 'Persentase (%)': round((m_cnt < 10).mean() * 100, 2)}, {'Indikator Sparsity Struktural': 'Koefisien Gini Distribusi Laga Pemain', 'Jumlah': '-', 'Persentase (%)': round(gini(m_cnt), 4)}, {'Indikator Sparsity Struktural': 'Negara dengan <= 2 atlet', 'Jumlah': int((df_country['n_players'] <= 2).sum()), 'Persentase (%)': round((df_country['n_players'] <= 2).mean() * 100, 2)}, {'Indikator Sparsity Struktural': 'Negara tidak pernah jadi tuan rumah (0 HOSTED_IN)', 'Jumlah': int((df_country['n_hosted'] == 0).sum()), 'Persentase (%)': round((df_country['n_hosted'] == 0).mean() * 100, 2)}])
    df_match['n_h2h_prev'] = np.rint(np.expm1(df_match['h2h_log_n'])).astype(int)
    df_h2h_tier = df_match.groupby('tier').agg(TotalLaga=('uid', 'count'), TanpaH2H_Pct=('n_h2h_prev', lambda s: round((s == 0).mean() * 100, 2)), H2H_Terlihat_Pct=('h2h_known', lambda s: round(s.mean() * 100, 2)), Rematch_3Plus_Pct=('n_h2h_prev', lambda s: round((s >= 3).mean() * 100, 2)), DurasiKosong_PadaBerlabel_Pct=('duration_known', lambda s: round((1 - s[df_match.loc[s.index, 'label_known'] == 1].mean()) * 100, 2) if (df_match.loc[s.index, 'label_known'] == 1).any() else np.nan)).sort_values('TotalLaga', ascending=False).reset_index()
    print('=== 1. SPARSITY STRUKTURAL (LONG-TAIL & GINI) ===')
    display(df_struct_sparsity)
    print('\n=== 2. SPARSITY RELASIONAL (H2H) & DURASI KOSONG PER TIER ===')
    display(df_h2h_tier)
    return df_match, df_pm


@app.cell
def _(df_match, df_pm, display, np, pd):
    df_pm['n_prev'] = np.rint(np.expm1(df_pm['log_n_prev'])).astype(int)
    df_pm_1 = df_pm.sort_values(['player', 'match_time', 'uid']).reset_index(drop=True)
    df_pm_1['rest_days'] = df_pm_1.groupby('player')['match_time'].diff().dt.total_seconds() / 86400.0
    cs_match = df_pm_1.groupby(['uid', 'split'])['has_history'].sum().reset_index(name='n_exp_players')
    df_cs_match = cs_match.groupby('split')['n_exp_players'].agg(TotalLaga='count', KeduanyaDebutan_Pct=lambda s: round((s == 0).mean() * 100, 2), SatuDebutan_Pct=lambda s: round((s == 1).mean() * 100, 2), KeduanyaBerpengalaman_Pct=lambda s: round((s == 2).mean() * 100, 2)).reindex(['train', 'val', 'test']).reset_index()
    p_train = set(df_pm_1.loc[df_pm_1['split'] == 'train', 'player'])
    p_train_val = set(df_pm_1.loc[df_pm_1['split'].isin(['train', 'val']), 'player'])
    unseen_rows = []
    for sp, ref_name, ref_set in [('val', 'train', p_train), ('test', 'train', p_train), ('test', 'train + val', p_train_val)]:
        sub = df_pm_1[df_pm_1['split'] == sp]
        sp_players = set(sub['player'])
        unseen_p = sp_players - ref_set
        match_has_unseen = sub.groupby('uid')['player'].apply(lambda s: any((p in unseen_p for p in s)))
        unseen_rows.append({'Split Evaluasi': sp, 'Referensi Riwayat': ref_name, 'Total Pemain Aktif': len(sp_players), 'Pemain Baru (Unseen)': len(unseen_p), 'Pemain Baru (%)': round(len(unseen_p) / len(sp_players) * 100, 2), 'Laga dgn >=1 Pemain Baru (%)': round(match_has_unseen.mean() * 100, 2)})
    df_unseen = pd.DataFrame(unseen_rows)
    df_obs = df_pm_1.groupby('split').agg(RataRata_known_frac=('known_frac', lambda s: round(s.mean(), 4)), RiwayatTutupTotal_Pct=('known_frac', lambda s: round(((s == 0) & (df_pm_1.loc[s.index, 'has_history'] == 1)).mean() * 100, 2)), Hiatus_Lebih90Hari_Pct=('rest_days', lambda s: round((s > 90).mean() * 100, 2)), Hiatus_Lebih180Hari_Pct=('rest_days', lambda s: round((s > 180).mean() * 100, 2))).reindex(['train', 'val', 'test']).reset_index()
    df_match['n_prev_tourney'] = (df_match.groupby('tournament_id')['match_time'].rank(method='min') - 1).astype(int)
    df_fanout = pd.DataFrame([{'Target Sampling': 'Player -> Match lampau (Fanout = 10)', 'Kosong (= 0) %': round((df_pm_1['n_prev'] == 0).mean() * 100, 2), 'Under-Saturated (1..9) %': round(((df_pm_1['n_prev'] >= 1) & (df_pm_1['n_prev'] < 10)).mean() * 100, 2), 'Tepat Penuh (= 10) %': round((df_pm_1['n_prev'] == 10).mean() * 100, 2), 'Terpotong / Truncated (> 10) %': round((df_pm_1['n_prev'] > 10).mean() * 100, 2)}, {'Target Sampling': 'Tournament -> Match lampau (Fanout = 20)', 'Kosong (= 0) %': round((df_match['n_prev_tourney'] == 0).mean() * 100, 2), 'Under-Saturated (1..19) %': round(((df_match['n_prev_tourney'] >= 1) & (df_match['n_prev_tourney'] < 20)).mean() * 100, 2), 'Tepat Penuh (= 20) %': round((df_match['n_prev_tourney'] == 20).mean() * 100, 2), 'Terpotong / Truncated (> 20) %': round((df_match['n_prev_tourney'] > 20).mean() * 100, 2)}])
    print('=== 3. COLD-START LEVEL PERTANDINGAN PER SPLIT ===')
    display(df_cs_match)
    print('\n=== 4. COLD-START INDUKTIF (UNSEEN PLAYERS) ===')
    display(df_unseen)
    print('\n=== 5. SPARSITY OBSERVASI (MASKING & LONG HIATUS) ===')
    display(df_obs)
    print('\n=== 6. SATURASI VS PEMOTONGAN FANOUT SAMPLING ===')
    display(df_fanout)


if __name__ == "__main__":
    app.run()
