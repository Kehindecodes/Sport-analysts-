"""
SQLite-backed raw data store. Replaces src/data/raw/<LEAGUE>/*.csv.

Canonical schema for fbref match dimensions, team-perspective stats, and
player-perspective stats. Populated by fetchers; consumed by preprocessing.
"""
import os
import sqlite3
from contextlib import contextmanager

DB_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data",
    "raw.db",
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS matches (
  game_id      TEXT PRIMARY KEY,
  league       TEXT NOT NULL,
  season       TEXT,
  week         INTEGER,
  round        TEXT,
  date         DATE NOT NULL,
  time         TEXT,
  day          TEXT,
  home_team    TEXT NOT NULL,
  away_team    TEXT NOT NULL,
  home_score   INTEGER,
  away_score   INTEGER,
  home_xg      REAL,
  away_xg      REAL,
  attendance   INTEGER,
  venue_name   TEXT,
  referee      TEXT,
  match_report TEXT,
  notes        TEXT
);
CREATE INDEX IF NOT EXISTS idx_matches_date   ON matches(date);
CREATE INDEX IF NOT EXISTS idx_matches_league ON matches(league, season);
CREATE INDEX IF NOT EXISTS idx_matches_teams  ON matches(home_team, away_team);

CREATE TABLE IF NOT EXISTS team_shooting (
  game_id        TEXT NOT NULL,
  team           TEXT NOT NULL,
  venue          TEXT NOT NULL CHECK(venue IN ('Home','Away','Neutral')),
  gls            REAL, sh REAL, sot REAL, sot_pct REAL,
  g_per_sh       REAL, g_per_sot REAL, dist REAL,
  fk             REAL, pk REAL, pk_att REAL,
  xg             REAL, npxg REAL, npxg_per_sh REAL,
  g_minus_xg     REAL, np_g_minus_xg REAL,
  PRIMARY KEY (game_id, team)
);

CREATE TABLE IF NOT EXISTS team_passing (
  game_id        TEXT NOT NULL,
  team           TEXT NOT NULL,
  venue          TEXT NOT NULL CHECK(venue IN ('Home','Away','Neutral')),
  total_cmp      REAL, total_att REAL, total_cmp_pct REAL,
  total_tot_dist REAL, total_prg_dist REAL,
  short_cmp      REAL, short_att REAL, short_cmp_pct REAL,
  medium_cmp     REAL, medium_att REAL, medium_cmp_pct REAL,
  long_cmp       REAL, long_att REAL, long_cmp_pct REAL,
  ast            REAL, xag REAL, xa REAL, kp REAL,
  final_third    REAL, ppa REAL, crs_pa REAL, prg_p REAL,
  PRIMARY KEY (game_id, team)
);

CREATE TABLE IF NOT EXISTS team_passing_types (
  game_id         TEXT NOT NULL,
  team            TEXT NOT NULL,
  venue           TEXT NOT NULL CHECK(venue IN ('Home','Away','Neutral')),
  att             REAL,
  live            REAL, dead REAL, fk REAL, tb REAL, sw REAL,
  crs             REAL, ti REAL, ck REAL,
  ck_in           REAL, ck_out REAL, ck_str REAL,
  outcomes_cmp    REAL, outcomes_off REAL, outcomes_blocks REAL,
  PRIMARY KEY (game_id, team)
);

CREATE TABLE IF NOT EXISTS team_possession (
  game_id             TEXT NOT NULL,
  team                TEXT NOT NULL,
  venue               TEXT NOT NULL CHECK(venue IN ('Home','Away','Neutral')),
  poss                REAL,
  touches             REAL, touches_def_pen REAL, touches_def_3rd REAL,
  touches_mid_3rd     REAL, touches_att_3rd REAL, touches_att_pen REAL, touches_live REAL,
  take_ons_att        REAL, take_ons_succ REAL, take_ons_succ_pct REAL,
  take_ons_tkld       REAL, take_ons_tkld_pct REAL,
  carries             REAL, carries_tot_dist REAL, carries_prg_dist REAL,
  carries_prg_c       REAL, carries_final_third REAL, carries_cpa REAL,
  carries_mis         REAL, carries_dis REAL,
  receiving_rec       REAL, receiving_prg_r REAL,
  PRIMARY KEY (game_id, team)
);

CREATE TABLE IF NOT EXISTS player_summary (
  game_id         TEXT NOT NULL,
  team            TEXT NOT NULL,
  player          TEXT NOT NULL,
  pos             TEXT, age TEXT, nation TEXT,
  jersey_number   INTEGER, minutes INTEGER,
  perf_gls        REAL, perf_ast REAL, perf_sh REAL, perf_sot REAL,
  perf_crd_y      REAL, perf_crd_r REAL,
  perf_tkl        REAL, perf_int REAL, perf_blocks REAL,
  perf_pk         REAL, perf_pk_att REAL, perf_touches REAL,
  passes_att      REAL, passes_cmp REAL, passes_cmp_pct REAL, passes_prg_p REAL,
  carries         REAL, carries_prg_c REAL,
  take_ons_att    REAL, take_ons_succ REAL,
  expected_xg     REAL, expected_npxg REAL, expected_xag REAL,
  sca             REAL, gca REAL,
  PRIMARY KEY (game_id, player)
);
CREATE INDEX IF NOT EXISTS idx_player_summary_player ON player_summary(player);
CREATE INDEX IF NOT EXISTS idx_player_summary_team   ON player_summary(team);

CREATE INDEX IF NOT EXISTS idx_team_shooting_gid ON team_shooting(game_id);
CREATE INDEX IF NOT EXISTS idx_team_passing_gid  ON team_passing(game_id);
CREATE INDEX IF NOT EXISTS idx_team_ptypes_gid   ON team_passing_types(game_id);
CREATE INDEX IF NOT EXISTS idx_team_poss_gid     ON team_possession(game_id);
"""


@contextmanager
def get_connection(db_path: str = DB_PATH):
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_schema(db_path: str = DB_PATH):
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    with get_connection(db_path) as conn:
        conn.executescript(SCHEMA)


if __name__ == "__main__":
    init_schema()
    print(f"Initialized schema at {DB_PATH}")
