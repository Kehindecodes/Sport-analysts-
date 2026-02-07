"""
Dixon-Coles Correct Score Model

This model predicts the probability of each possible scoreline (0-0 to 5-5)
using the Dixon-Coles adjustment to the bivariate Poisson distribution.

From the score matrix, we can derive:
- BTTS probability
- Over/Under probabilities
- Match Outcome (1X2) probabilities
"""

import numpy as np
import pandas as pd
from scipy.stats import poisson
from scipy.optimize import minimize
from typing import Dict, Tuple, List, Optional
import os


class DixonColesModel:
    """
    Dixon-Coles Correct Score Prediction Model.

    Uses expected goals (xG) and a low-score correlation parameter (rho)
    to generate probability matrices for match outcomes.
    """

    def __init__(self, max_goals: int = 6):
        self.max_goals = max_goals
        self.league_rho = {}  # League-specific rho values
        self.default_rho = -0.13  # Average across leagues

    def dc_tau(self, h: int, a: int, h_exp: float, a_exp: float, rho: float) -> float:
        """
        Dixon-Coles adjustment factor for low-scoring outcomes.

        This corrects the independence assumption of Poisson for
        0-0, 0-1, 1-0, and 1-1 scorelines.
        """
        if h == 0 and a == 0:
            return 1 - (h_exp * a_exp * rho)
        elif h == 0 and a == 1:
            return 1 + (h_exp * rho)
        elif h == 1 and a == 0:
            return 1 + (a_exp * rho)
        elif h == 1 and a == 1:
            return 1 - rho
        else:
            return 1.0

    def estimate_rho_from_history(
        self,
        historical_results: pd.DataFrame,
        home_xg_col: str = 'home_xg',
        away_xg_col: str = 'away_xg',
        home_goals_col: str = 'home_goals',
        away_goals_col: str = 'away_goals'
    ) -> float:
        """
        Estimate rho from historical match data using MLE.

        Rho adjusts for the negative correlation between home and away
        goals at low-scoring games.
        """
        if len(historical_results) < 50:
            return self.default_rho

        def neg_log_likelihood(rho_val):
            rho = rho_val[0]
            log_lik = 0

            for _, row in historical_results.iterrows():
                h_exp = row[home_xg_col] if pd.notna(row[home_xg_col]) else 1.3
                a_exp = row[away_xg_col] if pd.notna(row[away_xg_col]) else 1.1
                h_actual = int(row[home_goals_col])
                a_actual = int(row[away_goals_col])

                # Poisson probability
                prob = poisson.pmf(h_actual, h_exp) * poisson.pmf(a_actual, a_exp)

                # Dixon-Coles adjustment
                tau = self.dc_tau(h_actual, a_actual, h_exp, a_exp, rho)
                prob *= tau

                if prob > 0:
                    log_lik += np.log(prob)

            return -log_lik

        # Optimize to find best rho
        result = minimize(
            neg_log_likelihood,
            x0=[self.default_rho],
            bounds=[(-0.3, 0.1)],
            method='L-BFGS-B'
        )

        return result.x[0]

    def estimate_league_rhos(self, df: pd.DataFrame, league_col: str = 'league') -> Dict[str, float]:
        """
        Estimate rho for each league separately.
        """
        print("Estimating league-specific rho values...")

        for league in df[league_col].unique():
            league_data = df[df[league_col] == league]
            if len(league_data) >= 100:
                rho = self.estimate_rho_from_history(league_data)
                self.league_rho[league] = rho
                print(f"  {league}: rho = {rho:.4f}")
            else:
                self.league_rho[league] = self.default_rho
                print(f"  {league}: rho = {self.default_rho:.4f} (default, insufficient data)")

        return self.league_rho

    def generate_score_matrix(
        self,
        home_xg: float,
        away_xg: float,
        rho: Optional[float] = None,
        league: Optional[str] = None
    ) -> np.ndarray:
        """
        Generate probability matrix for all scorelines.

        Returns a max_goals x max_goals matrix where matrix[h, a]
        is the probability of home scoring h and away scoring a.
        """
        if rho is None:
            if league and league in self.league_rho:
                rho = self.league_rho[league]
            else:
                rho = self.default_rho

        # Ensure xG values are reasonable
        home_xg = max(0.3, min(home_xg, 4.0))
        away_xg = max(0.3, min(away_xg, 4.0))

        matrix = np.zeros((self.max_goals, self.max_goals))

        for h in range(self.max_goals):
            for a in range(self.max_goals):
                prob = poisson.pmf(h, home_xg) * poisson.pmf(a, away_xg)
                tau = self.dc_tau(h, a, home_xg, away_xg, rho)
                matrix[h, a] = prob * tau

        # Normalize to ensure probabilities sum to 1
        matrix = matrix / matrix.sum()

        return matrix

    def get_top_scorelines(self, matrix: np.ndarray, top_n: int = 5) -> List[Tuple[str, float]]:
        """
        Get the most likely scorelines from the matrix.
        """
        scorelines = []
        for h in range(self.max_goals):
            for a in range(self.max_goals):
                scorelines.append((f"{h}-{a}", matrix[h, a]))

        scorelines.sort(key=lambda x: x[1], reverse=True)
        return scorelines[:top_n]

    def derive_btts_probability(self, matrix: np.ndarray) -> float:
        """
        Calculate BTTS (Both Teams To Score) probability from matrix.
        BTTS = P(home >= 1 AND away >= 1)
        """
        return np.sum(matrix[1:, 1:])

    def derive_over_under_probabilities(self, matrix: np.ndarray) -> Dict[str, float]:
        """
        Calculate Over/Under probabilities from matrix.
        """
        total_goals_probs = {}

        for total in range(self.max_goals * 2 - 1):
            prob = 0
            for h in range(min(total + 1, self.max_goals)):
                a = total - h
                if 0 <= a < self.max_goals:
                    prob += matrix[h, a]
            total_goals_probs[total] = prob

        # Calculate common over/under lines
        over_15 = sum(v for k, v in total_goals_probs.items() if k >= 2)
        over_25 = sum(v for k, v in total_goals_probs.items() if k >= 3)
        over_35 = sum(v for k, v in total_goals_probs.items() if k >= 4)

        return {
            'over_1.5': over_15,
            'under_1.5': 1 - over_15,
            'over_2.5': over_25,
            'under_2.5': 1 - over_25,
            'over_3.5': over_35,
            'under_3.5': 1 - over_35,
            'expected_total_goals': sum(k * v for k, v in total_goals_probs.items())
        }

    def derive_match_outcome_probabilities(self, matrix: np.ndarray) -> Dict[str, float]:
        """
        Calculate 1X2 (Home/Draw/Away) probabilities from matrix.
        """
        home_win = 0
        draw = 0
        away_win = 0

        for h in range(self.max_goals):
            for a in range(self.max_goals):
                if h > a:
                    home_win += matrix[h, a]
                elif h == a:
                    draw += matrix[h, a]
                else:
                    away_win += matrix[h, a]

        return {
            'home_win': home_win,
            'draw': draw,
            'away_win': away_win
        }

    def predict_match(
        self,
        home_xg: float,
        away_xg: float,
        league: Optional[str] = None,
        rho: Optional[float] = None
    ) -> Dict:
        """
        Full match prediction with all derived probabilities.
        """
        matrix = self.generate_score_matrix(home_xg, away_xg, rho, league)

        return {
            'score_matrix': matrix,
            'top_scorelines': self.get_top_scorelines(matrix),
            'btts': self.derive_btts_probability(matrix),
            'goals': self.derive_over_under_probabilities(matrix),
            'outcome': self.derive_match_outcome_probabilities(matrix),
            'home_xg': home_xg,
            'away_xg': away_xg,
            'rho': rho if rho else self.league_rho.get(league, self.default_rho)
        }

    def evaluate_predictions(
        self,
        test_df: pd.DataFrame,
        home_xg_col: str = 'home_xg',
        away_xg_col: str = 'away_xg',
        home_goals_col: str = 'home_goals',
        away_goals_col: str = 'away_goals',
        league_col: str = 'league'
    ) -> Dict:
        """
        Evaluate model predictions against actual results.
        """
        results = {
            'correct_score_matches': 0,
            'btts_correct': 0,
            'outcome_correct': 0,
            'over_25_correct': 0,
            'total': len(test_df)
        }

        for _, row in test_df.iterrows():
            home_xg = row[home_xg_col] if pd.notna(row[home_xg_col]) else 1.3
            away_xg = row[away_xg_col] if pd.notna(row[away_xg_col]) else 1.1
            home_actual = int(row[home_goals_col])
            away_actual = int(row[away_goals_col])
            league = row[league_col] if league_col in row else None

            pred = self.predict_match(home_xg, away_xg, league)

            # Most likely scoreline
            top_score = pred['top_scorelines'][0][0]
            pred_h, pred_a = map(int, top_score.split('-'))

            if pred_h == home_actual and pred_a == away_actual:
                results['correct_score_matches'] += 1

            # BTTS
            actual_btts = (home_actual >= 1) and (away_actual >= 1)
            pred_btts = pred['btts'] >= 0.5
            if actual_btts == pred_btts:
                results['btts_correct'] += 1

            # Outcome
            if home_actual > away_actual:
                actual_outcome = 'home_win'
            elif home_actual == away_actual:
                actual_outcome = 'draw'
            else:
                actual_outcome = 'away_win'

            pred_outcome = max(pred['outcome'], key=pred['outcome'].get)
            if actual_outcome == pred_outcome:
                results['outcome_correct'] += 1

            # Over 2.5
            actual_over = (home_actual + away_actual) > 2.5
            pred_over = pred['goals']['over_2.5'] >= 0.5
            if actual_over == pred_over:
                results['over_25_correct'] += 1

        # Calculate accuracies
        n = results['total']
        return {
            'correct_score_accuracy': results['correct_score_matches'] / n,
            'btts_accuracy': results['btts_correct'] / n,
            'match_outcome_accuracy': results['outcome_correct'] / n,
            'over_25_accuracy': results['over_25_correct'] / n,
            'total_matches': n
        }


def analyze_value(matrix: np.ndarray, bookie_odds: Dict[str, float], min_edge: float = 0.02) -> pd.DataFrame:
    """
    Compare model probabilities against bookmaker odds to find value bets.

    Args:
        matrix: Score probability matrix from Dixon-Coles
        bookie_odds: Dict with keys like 'score_1_1', 'BTTS_Yes', 'Over_2.5'
        min_edge: Minimum edge to consider a bet valuable

    Returns:
        DataFrame with value opportunities
    """
    model = DixonColesModel()
    results = []

    # Check Correct Scores
    for h in range(4):
        for a in range(4):
            score_key = f"score_{h}_{a}"
            if score_key in bookie_odds:
                prob = matrix[h, a]
                implied = 1 / bookie_odds[score_key]
                edge = prob - implied
                if edge > min_edge:
                    results.append({
                        "Bet": f"Score {h}-{a}",
                        "Model_Prob": prob,
                        "Implied_Prob": implied,
                        "Edge": edge,
                        "Odds": bookie_odds[score_key]
                    })

    # Check BTTS
    prob_btts = model.derive_btts_probability(matrix)
    if 'BTTS_Yes' in bookie_odds:
        implied = 1 / bookie_odds['BTTS_Yes']
        edge = prob_btts - implied
        if edge > min_edge:
            results.append({
                "Bet": "BTTS: Yes",
                "Model_Prob": prob_btts,
                "Implied_Prob": implied,
                "Edge": edge,
                "Odds": bookie_odds['BTTS_Yes']
            })

    if 'BTTS_No' in bookie_odds:
        implied = 1 / bookie_odds['BTTS_No']
        edge = (1 - prob_btts) - implied
        if edge > min_edge:
            results.append({
                "Bet": "BTTS: No",
                "Model_Prob": 1 - prob_btts,
                "Implied_Prob": implied,
                "Edge": edge,
                "Odds": bookie_odds['BTTS_No']
            })

    # Check Over/Under 2.5
    goals = model.derive_over_under_probabilities(matrix)
    if 'Over_2.5' in bookie_odds:
        implied = 1 / bookie_odds['Over_2.5']
        edge = goals['over_2.5'] - implied
        if edge > min_edge:
            results.append({
                "Bet": "Over 2.5",
                "Model_Prob": goals['over_2.5'],
                "Implied_Prob": implied,
                "Edge": edge,
                "Odds": bookie_odds['Over_2.5']
            })

    if 'Under_2.5' in bookie_odds:
        implied = 1 / bookie_odds['Under_2.5']
        edge = goals['under_2.5'] - implied
        if edge > min_edge:
            results.append({
                "Bet": "Under 2.5",
                "Model_Prob": goals['under_2.5'],
                "Implied_Prob": implied,
                "Edge": edge,
                "Odds": bookie_odds['Under_2.5']
            })

    return pd.DataFrame(results).sort_values(by="Edge", ascending=False) if results else pd.DataFrame()


if __name__ == "__main__":
    # Example usage
    model = DixonColesModel()

    # Predict a match
    home_xg, away_xg = 1.79, 1.10

    prediction = model.predict_match(home_xg, away_xg)

    print("=" * 60)
    print("DIXON-COLES CORRECT SCORE MODEL")
    print("=" * 60)
    print(f"\nMatch: Home (xG: {home_xg}) vs Away (xG: {away_xg})")
    print(f"Rho: {prediction['rho']:.4f}")

    print("\n--- Top 5 Most Likely Scorelines ---")
    for score, prob in prediction['top_scorelines']:
        print(f"  {score}: {prob:.1%}")

    print("\n--- Derived Probabilities ---")
    print(f"BTTS: {prediction['btts']:.1%}")
    print(f"Over 2.5: {prediction['goals']['over_2.5']:.1%}")
    print(f"Expected Goals: {prediction['goals']['expected_total_goals']:.2f}")

    print("\n--- Match Outcome ---")
    for outcome, prob in prediction['outcome'].items():
        print(f"  {outcome}: {prob:.1%}")
