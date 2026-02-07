import React from 'react';
import { useNavigate } from 'react-router-dom';
import './MatchCard.css';

// Type definitions
interface MatchOutcomePredictionResponse {
  home_win: number;
  draw: number;
  away_win: number;
  value_bets?: Array<{
    market: string;
    selection: string;
    odds: number;
    edge: number;
    model_prob: number;
  }>;
}

interface BTTSPredictionResponse {
  btts_prob: number;
  btts_yes: boolean;
}

interface GoalsPredictionResponse {
  predicted_goals: number;
  home_xg: number;
  away_xg: number;
  prob_over_2_5: number;
  prob_over_3_5: number;
}

interface CornersPredictionResponse {
  predicted_corners: number;
  prob_over_9_5: number;
  prob_over_10_5: number;
}

interface ScoreMatrixPicks {
  outcome: string;
  goals: string;
  btts: string;
}

interface ScoreMatrixPrediction {
  top_score: string;
  top_score_prob: number;
  home_win_prob: number;
  draw_prob: number;
  away_win_prob: number;
  btts_prob: number;
  over_25_prob: number;
  top_scorelines: [string, number][];
  picks: ScoreMatrixPicks;
}

interface MatchPredictions {
  match_outcome: MatchOutcomePredictionResponse;
  btts: BTTSPredictionResponse;
  goals: GoalsPredictionResponse;
  corners_home: CornersPredictionResponse;
  corners_away: CornersPredictionResponse;
  score_matrix?: ScoreMatrixPrediction | null;
}

export interface Match {
  home_team: string;
  away_team: string;
  league: string;
  date?: string;
  time?: string;
  status?: string;
  score: string | null;  // API returns single score field like "1-0" or null
  predictions: MatchPredictions;
}

interface MatchCardProps {
  match: Match;
}

const MatchCard: React.FC<MatchCardProps> = ({ match }) => {
  const navigate = useNavigate();
  const { home_win, draw, away_win } = match.predictions.match_outcome;
  const scoreMatrix = match.predictions.score_matrix;

  // Calculate confidence badge based on model agreement
  const getConfidenceBadge = (): { level: 'high' | 'medium' | 'low'; label: string; emoji: string } => {
    if (!scoreMatrix) {
      return { level: 'low', label: 'N/A', emoji: '⚪' };
    }
    const homeWinDiff = Math.abs(home_win - scoreMatrix.home_win_prob);
    const drawDiff = Math.abs(draw - scoreMatrix.draw_prob);
    const awayWinDiff = Math.abs(away_win - scoreMatrix.away_win_prob);
    const avgDiff = (homeWinDiff + drawDiff + awayWinDiff) / 3;

    if (avgDiff <= 0.05) {
      return { level: 'high', label: 'High', emoji: '🟢' };
    } else if (avgDiff <= 0.12) {
      return { level: 'medium', label: 'Medium', emoji: '🟡' };
    } else {
      return { level: 'low', label: 'Low', emoji: '🔴' };
    }
  };

  const confidence = getConfidenceBadge();

  // Navigate to details page
  const handleClick = () => {
    const dateStr = match.date || new Date().toISOString().split('T')[0];
    navigate(`/match/${encodeURIComponent(match.home_team)}/${encodeURIComponent(match.away_team)}/${dateStr}`, {
      state: { match }
    });
  };

  // Determine winner probability for display
  const getWinnerProb = () => {
    if (home_win > draw && home_win > away_win) return { label: 'Home', prob: home_win };
    if (away_win > draw && away_win > home_win) return { label: 'Away', prob: away_win };
    return { label: 'Draw', prob: draw };
  };

  const winner = getWinnerProb();

  return (
    <div className="match-card" onClick={handleClick}>
      {/* Confidence Badge */}
      <div className={`confidence-badge confidence-${confidence.level}`} title={`Model Agreement: ${confidence.label}`}>
        <span className="confidence-emoji">{confidence.emoji}</span>
        <span className="confidence-label">{confidence.label}</span>
      </div>

      {/* Teams Row */}
      <div className="card-teams">
        <div className="team home-team">
          <span className="team-name">{match.home_team}</span>
        </div>
        <div className="score-badge">
          {match.score ? (
            <span className="final-score">{match.score}</span>
          ) : scoreMatrix?.top_score ? (
            <span className="predicted-score">{scoreMatrix.top_score}</span>
          ) : (
            <span className="vs-text">VS</span>
          )}
        </div>
        <div className="team away-team">
          <span className="team-name">{match.away_team}</span>
        </div>
      </div>

      {/* Winner Row */}
      <div className="winner-row">
        <span className="winner-label">Predicted:</span>
        <span className="winner-value">{winner.label} ({(winner.prob * 100).toFixed(0)}%)</span>
      </div>

      {/* Quick Picks from Score Matrix */}
      {scoreMatrix && (
        <div className="quick-picks">
          <span className="pick-item">{scoreMatrix.picks.goals}</span>
          <span className="pick-divider">•</span>
          <span className="pick-item">BTTS {scoreMatrix.picks.btts}</span>
          <span className="pick-divider">•</span>
          <span className="pick-item">{scoreMatrix.picks.outcome}</span>
        </div>
      )}

      {/* Click hint */}
      <div className="click-hint">Tap for full analysis →</div>
    </div>
  );
};

export default MatchCard;
