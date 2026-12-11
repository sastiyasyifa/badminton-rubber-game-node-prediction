from __future__ import annotations

import os

import pandas as pd

from .data import PHASES
from .features import MATCH_PROPS, PLAYED_PROPS


def default_database() -> str:
    return os.getenv("NEO4J_DATABASE", "neo4j")


def connect():
    from dotenv import load_dotenv
    from neo4j import GraphDatabase

    load_dotenv()
    driver = GraphDatabase.driver(os.environ["NEO4J_URI"],
                                  auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]))
    driver.verify_connectivity()
    return driver


CONSTRAINTS = [
    f"CREATE CONSTRAINT {label.lower()}_key IF NOT EXISTS "
    f"FOR (n:{label}) REQUIRE n.{key} IS UNIQUE"
    for label, key in [
        ("Player", "key"), ("Match", "uid"), ("Tournament", "id"),
        ("Tier", "name"), ("Country", "code"),
    ]
]

IMPORT_QUERY = """
UNWIND $batch AS row

MERGE (t:Tournament {id: row.tournament_id})
  SET t.name = row.tournament, t.year = row.year,
      t.log_draw_size = row.log_draw_size, t.has_group = row.has_group,
      t.time = localdatetime(row.tournament_time)
MERGE (tier:Tier {name: row.tier})
MERGE (host:Country {code: row.country_host})
MERGE (t)-[:HAS_TIER]->(tier)
MERGE (t)-[:HOSTED_IN]->(host)

MERGE (m:Match {uid: row.match_uid})
  SET m += row.match_props, m.time = localdatetime(row.time)
MERGE (m)-[:PART_OF]->(t)

WITH row, m
UNWIND row.players AS pl
MERGE (p:Player {key: pl.key})
  ON CREATE SET p.name = pl.name, p.is_female = row.match_props.is_female,
                p.country = pl.country
MERGE (p)-[e:PLAYED {side: pl.side}]->(m)
  SET e += pl.props
"""

REPRESENTS_QUERY = """
MATCH (p:Player)
MERGE (c:Country {code: p.country})
MERGE (p)-[:REPRESENTS]->(c)
"""

RESET_QUERY = """
MATCH (n) WHERE n:Player OR n:Match OR n:Tournament OR n:Tier OR n:Country
CALL (n) { DETACH DELETE n } IN TRANSACTIONS OF 5000 ROWS
"""

READ_QUERY = """
MATCH (m:Match)-[:PART_OF]->(t:Tournament)-[:HAS_TIER]->(tr:Tier),
      (t)-[:HOSTED_IN]->(h:Country),
      (p1:Player)-[e1:PLAYED {side: 1}]->(m)<-[e2:PLAYED {side: 2}]-(p2:Player)
RETURN m.uid AS match_uid, toString(m.time) AS t, properties(m) AS m,
       t.id AS tournament_id, t.has_group AS has_group, t.log_draw_size AS log_draw_size,
       tr.name AS tier, h.code AS country_host,
       p1.key AS p1, p2.key AS p2, properties(e1) AS e1, properties(e2) AS e2
"""


def to_records(chunk):
    records = []
    for r in chunk.to_dict(orient="records"):
        players = [{
            "side": i, "key": r[f"p{i}"], "name": r[f"player{i}"],
            "country": r[f"country{i}"],
            "props": {k: r[f"p{i}_{k}"] for k in PLAYED_PROPS},
        } for i in (1, 2)]
        records.append({
            **{k: r[k] for k in [
                "match_uid", "tournament_id", "tournament", "year",
                "tier", "country_host", "log_draw_size", "has_group",
            ]},
            "time": r["t"].isoformat(),
            "tournament_time": r["tournament_time"].isoformat(),
            "match_props": {k: r[k] for k in MATCH_PROPS},
            "players": players,
        })
    return records


def import_graph(df, driver, database=None, reset=False, batch_size=1000):
    from tqdm import tqdm

    with driver.session(database=database or default_database()) as session:
        write_tx = (
            session.execute_write
            if hasattr(session, "execute_write")
            else session.write_transaction
        )

        if reset:
            try:
                session.run(RESET_QUERY).consume()
            except Exception:
                session.run(
                    "MATCH (n) WHERE n:Player OR n:Match OR n:Tournament "
                    "OR n:Tier OR n:Country DETACH DELETE n"
                ).consume()

        for q in CONSTRAINTS:
            session.run(q).consume()

        for start in tqdm(range(0, len(df), batch_size), desc="Impor batch"):
            batch = to_records(df.iloc[start:start + batch_size])
            write_tx(lambda tx, b=batch: tx.run(IMPORT_QUERY, batch=b).consume())

        write_tx(lambda tx: tx.run(REPRESENTS_QUERY).consume())


def read_graph(driver, phase: str, database: str | None = None) -> pd.DataFrame:
    with driver.session(database=database or default_database()) as session:
        rows = session.run(READ_QUERY).data()
    out = []
    for r in rows:
        row = {k: r[k] for k in ("match_uid", "t", "tournament_id", "has_group", "log_draw_size",
                                 "tier", "country_host", "p1", "p2")}
        row |= {k: r["m"][k] for k in MATCH_PROPS}
        for i, e in ((1, r["e1"]), (2, r["e2"])):
            row |= {f"p{i}_{k}": e[k] for k in PLAYED_PROPS}
        out.append(row)
    df = pd.DataFrame(out)
    df["t"] = pd.to_datetime(df["t"])
    df = df.sort_values(["t", "match_uid"]).reset_index(drop=True)

    in_graph, visible = PHASES[phase]
    if set(df["split"]) != set(in_graph):
        raise ValueError(f"Neo4j holds splits {sorted(set(df['split']))}, phase {phase!r} needs {in_graph}")
    if not (df["label_known"] == df["split"].isin(visible).astype(int)).all():
        raise ValueError(f"Neo4j outcome visibility does not match phase {phase!r}; re-import that phase")
    return df
