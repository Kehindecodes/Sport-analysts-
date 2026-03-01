import React, { useEffect, useState } from 'react';
import { useParams, useNavigate, useLocation } from 'react-router-dom';
import type { Match } from './MatchCard';
import './MatchDetails.css';

// Simple fetch function - use /api to go through Vite proxy
async function fetchMatchByTeams(homeTeam: string, awayTeam: string, date: string): Promise<Match | null> {
  try {
    const response = await fetch(`/api/matches?date=${date}`);
    if (!response.ok) {
      console.error('API error:', response.status, response.statusText);
      return null;
    }
    const data = await response.json();
    const matches = data.matches as Match[];
    return matches.find(m =>
      m.home_team === decodeURIComponent(homeTeam) &&
      m.away_team === decodeURIComponent(awayTeam)
    ) || null;
  } catch (error) {
    console.error('Failed to fetch match:', error);
    return null;
  }
}

const MatchDetails: React.FC = () => {
  const { homeTeam, awayTeam, date } = useParams<{ homeTeam: string; awayTeam: string; date: string }>();
  const navigate = useNavigate();
  const location = useLocation();

  // Try to get match from navigation state, or fetch it
  const [match, setMatch] = useState<Match | null>(location.state?.match || null);
  const [loading, setLoading] = useState(!location.state?.match);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!match && homeTeam && awayTeam && date) {
      setLoading(true);
      fetchMatchByTeams(homeTeam, awayTeam, date)
        .then(fetchedMatch => {
          if (fetchedMatch) {
            setMatch(fetchedMatch);
          } else {
            setError('Match not found');
          }
          setLoading(false);
        })
        .catch(() => {
          setError('Failed to load match data');
          setLoading(false);
        });
    }
  }, [homeTeam, awayTeam, date, match]);

  if (loading) {
    return (
      <div className="match-details">
        <div className="details-header">
          <button className="back-btn" onClick={() => navigate('/')}>← Back</button>
        </div>
        <div className="loading-state">Loading match data...</div>
      </div>
    );
  }

  if (error || !match) {
    return (
      <div className="match-details">
        <div className="details-header">
          <button className="back-btn" onClick={() => navigate('/')}>← Back to Matches</button>
        </div>
        <div className="error-state">{error || 'Match data not available.'}</div>
      </div>
    );
  }

  // Safely access predictions with defaults
  const predictions = match.predictions;
  const scoreMatrix = predictions?.score_matrix;
  const ensemble = scoreMatrix?.ensemble_probabilities;
  const matchOutcome = predictions?.match_outcome;
  const goals = predictions?.goals;
  const cornersHome = predictions?.corners_home;
  const cornersAway = predictions?.corners_away;
  const valueBets = matchOutcome?.value_bets || [];

  return (
    <div className="match-details">
      {/* Header */}
      <div className="details-header">
        <button className="back-btn" onClick={() => navigate('/')}>← Back to Matches</button>
        <span className="league-tag">{match.league?.replace(/_/g, ' ') || 'Unknown League'}</span>
      </div>

      {/* Match Hero */}
      <div className="match-hero">
        <div className="hero-teams">
          <span className="hero-team">{match.home_team}</span>
          <div className="hero-vs">
            {scoreMatrix?.top_score ? (
              <span className="predicted-score">{scoreMatrix.top_score}</span>
            ) : (
              <span className="vs-text">VS</span>
            )}
          </div>
          <span className="hero-team">{match.away_team}</span>
        </div>
      </div>

      {/* Quick Picks from Score Matrix */}
      {scoreMatrix?.picks && (
        <div className="section picks-section">
          <h3 className="section-title">📊 Score Matrix Picks</h3>
          <div className="picks-grid">
            <div className="pick-card">
              <span className="pick-label">Outcome</span>
              <span className="pick-value">{scoreMatrix.picks.outcome}</span>
              <span className="pick-prob">
                {((scoreMatrix.picks.outcome === 'Home' ? scoreMatrix.home_win_prob :
                  scoreMatrix.picks.outcome === 'Away' ? scoreMatrix.away_win_prob :
                  scoreMatrix.draw_prob) * 100).toFixed(0)}%
              </span>
            </div>
            <div className="pick-card">
              <span className="pick-label">Goals</span>
              <span className="pick-value">{scoreMatrix.picks.goals}</span>
              <span className="pick-prob">
                {scoreMatrix.picks.goals === 'Over 2.5'
                  ? (scoreMatrix.over_25_prob * 100).toFixed(0)
                  : ((1 - scoreMatrix.over_25_prob) * 100).toFixed(0)}%
              </span>
            </div>
            <div className="pick-card">
              <span className="pick-label">BTTS</span>
              <span className="pick-value">{scoreMatrix.picks.btts}</span>
              <span className="pick-prob">
                {scoreMatrix.picks.btts === 'Yes'
                  ? (scoreMatrix.btts_prob * 100).toFixed(0)
                  : ((1 - scoreMatrix.btts_prob) * 100).toFixed(0)}%
              </span>
            </div>
          </div>
        </div>
      )}

      {/* Top Scorelines */}
      {scoreMatrix?.top_scorelines && scoreMatrix.top_scorelines.length > 0 && (
        <div className="section">
          <h3 className="section-title">🎯 Top Predicted Scorelines</h3>
          <div className="scorelines-list">
            {scoreMatrix.top_scorelines.map(([score, prob], idx) => (
              <div key={idx} className={`scoreline-item ${idx === 0 ? 'top' : ''}`}>
                <span className="scoreline-rank">#{idx + 1}</span>
                <span className="scoreline-score">{score}</span>
                <span className="scoreline-prob">{(prob * 100).toFixed(1)}%</span>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Ensemble Model Predictions */}
      {ensemble && (
        <div className="section">
          <h3 className="section-title">🔮 Final Ensemble Predictions</h3>
          <div className="models-grid">
            {/* Match Outcome */}
            {ensemble.match_outcome && (
            <div className="model-card">
              <h4>Match Outcome Recommendation</h4>
              <div className="outcome-bars">
                <div className="stat-display">
                  <span className="big-stat positive">
                    {ensemble.match_outcome === 'home_win' ? `${match.home_team} Win` :
                     ensemble.match_outcome === 'away_win' ? `${match.away_team} Win` : 'Draw'}
                  </span>
                </div>
              </div>
            </div>
            )}

            {/* BTTS */}
            {ensemble.btts !== undefined && (
              <div className="model-card">
                <h4>Both Teams to Score</h4>
                <div className="stat-display">
                  <span className={`big-stat ${ensemble.btts >= 0.5 ? 'positive' : ''}`}>
                    {ensemble.btts >= 0.5 ? 'Yes' : 'No'}
                  </span>
                  <span className="stat-prob">{(ensemble.btts * 100).toFixed(0)}%</span>
                </div>
              </div>
            )}

            {/* Goals */}
            {ensemble.over_2_5 !== undefined && (
              <div className="model-card">
                <h4>Over 2.5 Goals</h4>
                <div className="stat-display">
                  <span className={`big-stat ${ensemble.over_2_5 >= 0.5 ? 'positive' : ''}`}>
                    {ensemble.over_2_5 >= 0.5 ? 'Over' : 'Under'}
                  </span>
                  <span className="stat-prob">{(ensemble.over_2_5 * 100).toFixed(0)}%</span>
                </div>
              </div>
            )}

            {/* Goals */}
            {goals && (
              <div className="model-card">
                <h4>Goals</h4>
                <div className="goals-stats">
                  <div className="goal-stat">
                    <span className="label">Predicted</span>
                    <span className="value">{(goals.predicted_goals || 0).toFixed(1)}</span>
                  </div>
                  <div className="goal-stat">
                    <span className="label">Over 2.5</span>
                    <span className="value">{((goals.prob_over_2_5 || 0) * 100).toFixed(0)}%</span>
                  </div>
                  <div className="goal-stat">
                    <span className="label">Over 3.5</span>
                    <span className="value">{((goals.prob_over_3_5 || 0) * 100).toFixed(0)}%</span>
                  </div>
                </div>
              </div>
            )}

            {/* Corners */}
            {cornersHome && cornersAway && (
              <div className="model-card">
                <h4>Corners</h4>
                <div className="goals-stats">
                  <div className="goal-stat">
                    <span className="label">Home</span>
                    <span className="value">{(cornersHome.predicted_corners || 0).toFixed(1)}</span>
                  </div>
                  <div className="goal-stat">
                    <span className="label">Away</span>
                    <span className="value">{(cornersAway.predicted_corners || 0).toFixed(1)}</span>
                  </div>
                  <div className="goal-stat">
                    <span className="label">Total</span>
                    <span className="value">{((cornersHome.predicted_corners || 0) + (cornersAway.predicted_corners || 0)).toFixed(1)}</span>
                  </div>
                </div>
              </div>
            )}
          </div>
        </div>
      )}


      {/* Edge Bets */}
      {valueBets.length > 0 && (
        <div className="section">
          <h3 className="section-title">💰 Value Bets (Edge &gt; 5%)</h3>
          <div className="value-bets-list">
            {valueBets.map((bet, idx) => (
              <div key={idx} className="value-bet-item">
                <div className="bet-info">
                  <span className="bet-market">{bet.market}</span>
                  <span className="bet-selection">{bet.selection}</span>
                </div>
                <div className="bet-numbers">
                  <span className="bet-odds">@ {bet.odds?.toFixed(2) || 'N/A'}</span>
                  <span className="bet-edge">+{bet.edge || 0}% edge</span>
                  <span className="bet-prob">({bet.model_prob || 0}% model)</span>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {valueBets.length === 0 && (
        <div className="section">
          <h3 className="section-title">💰 Value Bets</h3>
          <p className="no-value">No value bets found for this match (edge &lt; 5%)</p>
        </div>
      )}
    </div>
  );
};

export default MatchDetails;
