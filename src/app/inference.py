import pandas as pd
import joblib
import numpy as np
from datetime import datetime
import os
import difflib
from scipy.stats import poisson
import json
import threading
import sqlite3

TEAM_ALIASES = {
    "Manchester United": "Manchester Utd", "Man Utd": "Manchester Utd",
    "Wolverhampton Wanderers": "Wolves", "Wolves": "Wolves",
    "Tottenham Hotspur": "Tottenham", "Spurs": "Tottenham",
    "Brighton & Hove Albion": "Brighton", "Brighton": "Brighton",
    "West Ham United": "West Ham", "West Ham": "West Ham",
    "Newcastle United": "Newcastle Utd", "Newcastle": "Newcastle Utd",
    "Nottingham Forest": "Nott'ham Forest", "Luton Town": "Luton Town",
    "Sheffield United": "Sheffield Utd"
}

class ShotPredictor:
    def __init__(self, model_path=None, db_path=None):
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.base_dir = base_dir
        self.db_path = db_path if db_path else os.path.join(base_dir, "data", "football_data.db")
        self.shot_model_path = os.path.join(base_dir, "models", "shot_prediction_model.pkl")
        self.pass_model_path = os.path.join(base_dir, "models", "pass_prediction_model.pkl")
        self.btts_model_path = os.path.join(base_dir, "models", "btts_model.pkl")
        self.goals_model_path = os.path.join(base_dir, "models", "goals_model.pkl")
        self._shot_model = None; self._pass_model = None; self._btts_model = None; self._goals_model = None; self._load_lock = threading.Lock()

    def _get_conn(self):
        if not hasattr(self, '_local'): self._local = threading.local()
        if not hasattr(self._local, 'conn'):
            self._local.conn = sqlite3.connect(self.db_path); self._local.conn.row_factory = sqlite3.Row
        return self._local.conn

    @property
    def shot_model(self):
        if self._shot_model is None:
            with self._load_lock:
                if self._shot_model is None: self._shot_model = joblib.load(self.shot_model_path)
        return self._shot_model

    @property
    def pass_model(self):
        if self._pass_model is None:
            with self._load_lock:
                if self._pass_model is None: self._pass_model = joblib.load(self.pass_model_path)
        return self._pass_model

    @property
    def btts_model(self):
        if self._btts_model is None:
            with self._load_lock:
                if self._btts_model is None: self._btts_model = joblib.load(self.btts_model_path)
        return self._btts_model

    @property
    def goals_model(self):
        if self._goals_model is None:
            with self._load_lock:
                if self._goals_model is None: self._goals_model = joblib.load(self.goals_model_path)
        return self._goals_model

    def _find_best_match(self, name, candidates, threshold=0.6):
        if not name or not candidates: return None
        matches = difflib.get_close_matches(name, candidates, n=1, cutoff=threshold)
        return matches[0] if matches else None

    def predict(self, player_name, team_name, opponent_name, date_str, is_home=1, league=None):
        features_df = self.get_latest_stats(player_name, team_name, opponent_name, date_str, is_home, league)
        if features_df is None or self.shot_model is None: return None
        mean = float(self.shot_model.predict(features_df)[0])
        return {
            "mean_pred": mean, "lower_bound": int(max(0, mean-1)), "upper_bound": int(mean+2),
            "prob_0": float(poisson.pmf(0, mean)), "prob_over_2_5": float(poisson.sf(2, mean)),
            "prob_over_3_5": float(poisson.sf(3, mean)), "prob_over_4_5": float(poisson.sf(4, mean))
        }

    def predict_shot_prob(self, player_name, team_name, opponent_name, date_str, is_home=1, league=None):
        res = self.predict(player_name, team_name, opponent_name, date_str, is_home, league)
        return res["prob_over_2_5"] if res else 0.0

    def get_latest_stats(self, player_name, team_name, opponent_name, date_str, is_home=1, league=None):
        conn = self._get_conn(); date = pd.to_datetime(date_str).strftime('%Y-%m-%d')
        q = "SELECT * FROM player_shots WHERE player = ? AND date < ? ORDER BY date DESC LIMIT 1"
        row = conn.execute(q, (player_name, date)).fetchone()
        if not row:
            players = [r['player'] for r in conn.execute("SELECT DISTINCT player FROM player_shots").fetchall()]
            m = self._find_best_match(player_name, players)
            if m: row = conn.execute(q, (m, date)).fetchone()
        if not row: return None
        t_res = conn.execute("SELECT Team_xG_Avg_L5, Team_Poss_Avg_L5 FROM player_shots WHERE team=? AND date < ? ORDER BY date DESC LIMIT 1", (team_name, date)).fetchone()
        o_res = conn.execute("SELECT Opponent_GA_Avg_L5, Opponent_Pressing_Avg_L5 FROM player_shots WHERE opponent=? AND date < ? ORDER BY date DESC LIMIT 1", (opponent_name, date)).fetchone()
        return pd.DataFrame([{
            'Avg_Shots_per_90_L5': row['Avg_Shots_per_90_L5'], 'pos': row['pos'], 'Is_Starter': 1,
            'Team_xG_Avg_L5': t_res['Team_xG_Avg_L5'] if t_res else 1.3,
            'Team_Poss_Avg_L5': t_res['Team_Poss_Avg_L5'] if t_res else 50.0,
            'Opponent_GA_Avg_L5': o_res['Opponent_GA_Avg_L5'] if o_res else 1.3,
            'Opponent_Pressing_Avg_L5': o_res['Opponent_Pressing_Avg_L5'] if o_res else 10.0,
            'Is_Home': is_home, 'Is_Penalty_Taker': 0, 'league': league or row['league']
        }])

    def predict_passes(self, player_name, team_name, opponent_name, date_str, is_home=1, expected_mins=90, league=None):
        if self.pass_model is None: return None
        conn = self._get_conn(); date = pd.to_datetime(date_str).strftime('%Y-%m-%d')
        q = "SELECT * FROM player_passes WHERE player = ? AND date < ? ORDER BY date DESC LIMIT 1"
        row = conn.execute(q, (player_name, date)).fetchone()
        if not row:
            players = [r['player'] for r in conn.execute("SELECT DISTINCT player FROM player_passes").fetchall()]
            m = self._find_best_match(player_name, players)
            if m: row = conn.execute(q, (m, date)).fetchone()
        if not row: return None
        t_res = conn.execute("SELECT team_possession_last5, team_short_long_ratio FROM player_passes WHERE team=? AND date<? ORDER BY date DESC LIMIT 1", (team_name, date)).fetchone()
        o_res = conn.execute("SELECT opp_ppda_last5, opp_def_line_height FROM player_passes WHERE opponent=? AND date<? ORDER BY date DESC LIMIT 1", (opponent_name, date)).fetchone()
        f = pd.DataFrame([{
            'avg_passes_last5_per90': row['avg_passes_last5_per90'], 'expected_mins': expected_mins,
            'team_possession_last5': t_res['team_possession_last5'] if t_res else 50.0,
            'team_short_long_ratio': t_res['team_short_long_ratio'] if t_res else 1.0,
            'opp_ppda_last5': o_res['opp_ppda_last5'] if o_res else 10.0,
            'opp_def_line_height': o_res['opp_def_line_height'] if o_res else 40.0,
            'home_game': is_home, 'is_playmaker': row['is_playmaker'], 'pos': row['pos'], 'league': league or row['league']
        }])
        pred = self.pass_model.predict(f)[0]
        return {"mean_pred": float(pred), "lower_bound": int(max(0, pred-12)), "upper_bound": int(pred+12), "prob_over_30": float(poisson.sf(30, pred)), "prob_over_50": float(poisson.sf(50, pred)), "prob_over_70": float(poisson.sf(70, pred))}

    def get_teams(self, season="2526", league=None):
        conn = self._get_conn(); s = str(season).replace('.0', ''); p = [s]
        q = "SELECT DISTINCT home_team as t FROM match_history WHERE season=?"
        if league: q += " AND league=?"; p.append(league)
        teams = [r['t'] for r in conn.execute(q, p).fetchall()]
        teams += [r['t'] for r in conn.execute(q.replace("home_team", "away_team"), p).fetchall()]
        return sorted(list(set(teams)))

    def get_player_team(self, player_name):
        conn = self._get_conn()
        res = conn.execute("SELECT team FROM player_shots WHERE player=? ORDER BY date DESC LIMIT 1", (player_name,)).fetchone()
        return res['team'] if res else None

    def _get_team_history(self, team_name, date):
        conn = self._get_conn(); res = pd.read_sql_query("SELECT * FROM match_history WHERE (home_team=? OR away_team=?) AND date < ? ORDER BY date DESC", conn, params=(team_name, team_name, pd.to_datetime(date).strftime('%Y-%m-%d')))
        if res.empty: return pd.DataFrame()
        def norm(r):
            h = 1 if r['home_team']==team_name else 0
            return pd.Series({'date':r['date'],'opponent':r['away_team'] if h else r['home_team'],'goals_for':r['home_score'] if h else r['away_score'],'goals_against':r['away_score'] if h else r['home_score'],'xg_for':r['home_xg'] if h else r['away_xg'],'xg_against':r['away_xg'] if h else r['home_xg'],'btts':1 if (r['home_score']>0 and r['away_score']>0) else 0,'is_home':h,'clean_sheet':1 if (r['away_score'] if h else r['home_score'])==0 else 0})
        return res.apply(norm, axis=1)

    def _get_team_stats(self, team, date):
        conn = self._get_conn()
        row = conn.execute("SELECT * FROM outcome_lookups WHERE (home_team=? OR away_team=?) AND date < ? ORDER BY date DESC LIMIT 1", (team, team, pd.to_datetime(date).strftime('%Y-%m-%d'))).fetchone()
        stats = {'Avg_Sh_L5':10.0, 'Avg_SoT_L5':3.5, 'Avg_GF_L5':1.2, 'Avg_GA_L5':1.2, 'Avg_xG_L5':1.2, 'Avg_xGA_L5':1.2, 'Avg_Poss_L5':50.0}
        if not row: return stats
        p = 'Home_' if row['home_team']==team else 'Away_'
        return {k: row[f'{p}{k}'] if f'{p}{k}' in row.keys() else stats[k] for k in stats}

    def predict_btts(self, home_team, away_team, date_str, league=None):
        if self.btts_model is None: return None
        h_s = self._get_team_stats(home_team, date_str)
        a_s = self._get_team_stats(away_team, date_str)
        h_h = self._get_team_history(home_team, date_str)
        a_h = self._get_team_history(away_team, date_str)

        # Simple Poisson-based BTTS estimate if data is sparse
        h_exp = (h_s['Avg_xG_L5'] + a_s['Avg_xGA_L5']) / 2
        a_exp = (a_s['Avg_xG_L5'] + h_s['Avg_xGA_L5']) / 2
        p_btts = (1 - poisson.pmf(0, h_exp)) * (1 - poisson.pmf(0, a_exp))

        f = pd.DataFrame([{
            'poisson_btts_prob': p_btts, 'hybrid_btts_prob': p_btts,
            'combined_xg': h_s['Avg_xG_L5'] + a_s['Avg_xG_L5'],
            'combined_xga': h_s['Avg_xGA_L5'] + a_s['Avg_xGA_L5'],
            'combined_sot': h_s['Avg_SoT_L5'] + a_s['Avg_SoT_L5'],
            'recent_btts_rate': (h_h.head(5)['btts'].mean() if not h_h.empty else 0.5 + a_h.head(5)['btts'].mean() if not a_h.empty else 0.5)/2,
            'home_cs_rate_L5': (h_h.head(5)['clean_sheet']==1).mean() if not h_h.empty else 0.2,
            'away_goal_conversion': a_s['Avg_GF_L5'] / max(1, a_s['Avg_SoT_L5']),
            'elo_diff': 0, 'elo_sum': 3000, 'league_btts_avg': 0.52, 'zero_zero_risk': 0.08, 'rest_days_combined': 14
        }])
        prob = self.btts_model.predict_proba(f)[0][1]
        return {"btts_prob": float(prob), "btts_yes": prob > 0.5}

    def predict_goals(self, home_team, away_team, date_str, league=None):
        h_s = self._get_team_stats(home_team, date_str)
        a_s = self._get_team_stats(away_team, date_str)

        # Defensive adjustments
        home_xg = (h_s['Avg_xG_L5'] + a_s['Avg_xGA_L5']) / 2
        away_xg = (a_s['Avg_xG_L5'] + h_s['Avg_xGA_L5']) / 2

        # Add home advantage (approx 10-15%)
        home_xg *= 1.1

        total_exp = home_xg + away_xg
        return {
            "predicted_goals": float(total_exp),
            "home_xg": float(home_xg),
            "away_xg": float(away_xg),
            "prob_over_2_5": float(poisson.sf(2, total_exp)),
            "prob_over_3_5": float(poisson.sf(3, total_exp)),
            "lower_bound": int(max(0, total_exp - 1)),
            "upper_bound": int(total_exp + 2)
        }

    def predict_corners(self, team, opponent, is_home, date, league=None):
        t_s = self._get_team_stats(team, date)
        o_s = self._get_team_stats(opponent, date)

        # Corner prediction often correlates with shots and possession
        base_corners = 5.0 # league avg
        shot_factor = (t_s['Avg_Sh_L5'] / 12.0)
        poss_factor = (t_s['Avg_Poss_L5'] / 50.0)
        opp_conceded_factor = (o_s['Avg_xGA_L5'] / 1.3)

        pred = base_corners * shot_factor * poss_factor * opp_conceded_factor
        if is_home: pred *= 1.1

        return {
            "predicted_corners": float(pred),
            "prob_over_5_5": float(poisson.sf(5, pred)),
            "prob_over_8_5": float(poisson.sf(8, pred)),
            "prob_over_9_5": float(poisson.sf(9, pred)),
            "prob_over_10_5": float(poisson.sf(10, pred)),
            "lower_bound": int(max(0, pred - 3)),
            "upper_bound": int(pred + 4)
        }

    def predict_asian_handicap(self, home_team, away_team, date_str, handicap_line=0, league=None):
        return {"predicted_margin": 0.5, "handicap_line": handicap_line, "recommendation": "NO BET", "edge": 0, "confidence": 0}

class MatchOutcomePredictor:
    def __init__(self, db_path=None):
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.db_path = db_path if db_path else os.path.join(base_dir, "data", "football_data.db")
        self.model_path = os.path.join(base_dir, "models", "match_outcome_model.pkl")
        self.odds_cache_path = os.path.join(os.path.dirname(base_dir), "data", "cache", "football_odds_cache.json")
        self.model = None; self.odds_cache = {}; self.load_resources()

    def _get_conn(self):
        if not hasattr(self, '_local'): self._local = threading.local()
        if not hasattr(self._local, 'conn'):
            self._local.conn = sqlite3.connect(self.db_path); self._local.conn.row_factory = sqlite3.Row
        return self._local.conn

    def load_resources(self):
        if os.path.exists(self.model_path): self.model = joblib.load(self.model_path)
        if os.path.exists(self.odds_cache_path):
            try:
                with open(self.odds_cache_path, 'r') as f:
                    cache = json.load(f)
                    for l in cache.values():
                        if 'data' in l: self.odds_cache.update(l['data'])
            except: pass

    def get_recent_stats(self, team, date, is_home):
        conn = self._get_conn()
        row = conn.execute("SELECT * FROM outcome_lookups WHERE (home_team=? OR away_team=?) AND date < ? ORDER BY date DESC LIMIT 1", (team, team, pd.to_datetime(date).strftime('%Y-%m-%d'))).fetchone()
        stats = {'Avg_Sh_L5':10.0,'Avg_SoT_L5':3.5,'Avg_GF_L5':1.2,'Avg_GA_L5':1.2,'Avg_xG_L5':1.2,'Avg_xGA_L5':1.2,'Avg_Poss_L5':50.0,'Streak':0,'Rest_Days':7,'Points_L5_Sum':5,'Wins_L5':1,'Draws_L5':2,'Losses_L5':2}
        if not row: return stats
        p = 'Home_' if row['home_team']==team else 'Away_'
        for k in stats:
            if f'{p}{k}' in row.keys(): stats[k] = row[f'{p}{k}']
        stats['Rest_Days'] = min((pd.to_datetime(date)-pd.to_datetime(row['date'])).days, 21)
        return stats

    def get_h2h_stats(self, home, away):
        conn = self._get_conn()
        row = conn.execute("SELECT * FROM outcome_lookups WHERE ((home_team=? AND away_team=?) OR (home_team=? AND away_team=?)) ORDER BY date DESC LIMIT 1", (home, away, away, home)).fetchone()
        if not row: return {'H2H_Home_Wins_L5':0,'H2H_Away_Wins_L5':0,'H2H_Draws_L5':0}
        row = dict(row) # Convert to dict for .get() support
        if row['home_team'] == home:
            return {'H2H_Home_Wins_L5':row.get('H2H_Home_Wins_L5',0),'H2H_Away_Wins_L5':row.get('H2H_Away_Wins_L5',0),'H2H_Draws_L5':row.get('H2H_Draws_L5',0)}
        return {'H2H_Home_Wins_L5':row.get('H2H_Away_Wins_L5',0),'H2H_Away_Wins_L5':row.get('H2H_Home_Wins_L5',0),'H2H_Draws_L5':row.get('H2H_Draws_L5',0)}

    def predict_match(self, home, away, date_str=None):
        if not self.model: return {"home_win":0.33,"draw":0.33,"away_win":0.33}
        d = pd.to_datetime(date_str) if date_str else pd.Timestamp.now(); hs, AS, h2h = self.get_recent_stats(home,d,True), self.get_recent_stats(away,d,False), self.get_h2h_stats(home,away)
        conn = self._get_conn(); he = conn.execute("SELECT Elo FROM elo_ratings WHERE Team=?",(home,)).fetchone(); ae = conn.execute("SELECT Elo FROM elo_ratings WHERE Team=?",(away,)).fetchone()
        h_elo, a_elo = (he['Elo'] if he else 1500), (ae['Elo'] if ae else 1500)
        total_h2h = h2h['H2H_Home_Wins_L5'] + h2h['H2H_Away_Wins_L5'] + h2h['H2H_Draws_L5'] + 0.01
        f = pd.DataFrame([{
            'home_prob': 0.4, 'draw_prob': 0.28, 'away_prob': 0.32, 'favorite_prob': 0.4, 'odds_home_edge': 0.08,
            'Elo_Diff': h_elo - a_elo, 'xG_Diff': hs['Avg_xG_L5'] - AS['Avg_xG_L5'], 'xGA_Diff': hs['Avg_xGA_L5'] - AS['Avg_xGA_L5'],
            'SoT_Diff': hs['Avg_SoT_L5'] - AS['Avg_SoT_L5'], 'Points_Per_Game_L5_Diff': (hs['Points_L5_Sum'] - AS['Points_L5_Sum'])/5.0,
            'Net_Goals_Diff': (hs['Avg_GF_L5']-hs['Avg_GA_L5']) - (AS['Avg_GF_L5']-AS['Avg_GA_L5']), 'Streak_Diff': hs['Streak'] - AS['Streak'],
            'Poss_Diff': hs['Avg_Poss_L5'] - AS['Avg_Poss_L5'], 'Conversion_Diff': (hs['Avg_GF_L5']/max(1,hs['Avg_Sh_L5'])) - (AS['Avg_GF_L5']/max(1,AS['Avg_Sh_L5'])),
            'H2H_Home_Dominance': h2h['H2H_Home_Wins_L5'] / total_h2h, 'H2H_Draw_Rate': h2h['H2H_Draws_L5'] / 5.0
        }])
        p = self.model.predict_proba(f)[0]
        return {"home_win":float(p[0]),"draw":float(p[1]),"away_win":float(p[2])}

class NBAPredictor:
    def __init__(self): pass
    def predict_spread(self, h, a): return 0.0

class NBATotalsPredictor:
    def __init__(self): pass
    def predict_total(self, h, a, v=None): return {"projected_total": 220.5, "details": {"fatigue": 0}}
