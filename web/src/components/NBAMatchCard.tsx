import React, { useState } from 'react';
import type { NBAMatch } from '../api';
import './MatchCard.css'; // Reuse MatchCard styles

interface NBAMatchCardProps {
  match: NBAMatch;
}

const NBAMatchCard: React.FC<NBAMatchCardProps> = ({ match }) => {
  const [showDetails, setShowDetails] = useState(false);

  const prediction = match.prediction;
  const margin = prediction?.predicted_margin ?? 0;
  const projectedTotal = prediction?.projected_total ?? 0;
  const vegasSpread = prediction?.vegas_spread;
  const vegasTotals = prediction?.vegas_totals_line;

  // Determine winner prediction
  const homeWins = margin > 0;
  const spreadEdge = prediction?.edge;
  const totalsEdge = prediction?.totals_edge;

  return (
    <div className="match-card" onClick={() => setShowDetails(!showDetails)}>
      <div className="match-header">
        <span className="league-badge">NBA</span>
        <span className="match-time">{match.time || 'TBD'}</span>
      </div>

      <div className="match-teams">
        <div className={`team home ${homeWins ? 'predicted-winner' : ''}`}>
          <span className="team-name">{match.home_team}</span>
        </div>
        <div className="versus">VS</div>
        <div className={`team away ${!homeWins ? 'predicted-winner' : ''}`}>
          <span className="team-name">{match.away_team}</span>
        </div>
      </div>

      {prediction && (
        <div className="predictions-summary">
          <div className="prediction-row">
            <span className="label">Predicted Margin:</span>
            <span className={`value ${margin > 0 ? 'positive' : 'negative'}`}>
              {margin > 0 ? `${match.home_team} -${Math.abs(margin).toFixed(1)}` : `${match.away_team} -${Math.abs(margin).toFixed(1)}`}
            </span>
          </div>

          {projectedTotal > 0 && (
            <div className="prediction-row">
              <span className="label">Projected Total:</span>
              <span className="value">{projectedTotal.toFixed(1)} pts</span>
            </div>
          )}

          {vegasSpread !== undefined && vegasSpread !== null && (
            <div className="prediction-row">
              <span className="label">Vegas Spread:</span>
              <span className="value">{match.home_team} {vegasSpread > 0 ? '+' : ''}{vegasSpread}</span>
              {spreadEdge !== undefined && (
                <span className={`edge ${spreadEdge > 0 ? 'positive' : 'negative'}`}>
                  Edge: {spreadEdge > 0 ? '+' : ''}{spreadEdge.toFixed(1)}
                </span>
              )}
            </div>
          )}

          {vegasTotals !== undefined && vegasTotals !== null && (
            <div className="prediction-row">
              <span className="label">Vegas Total:</span>
              <span className="value">{vegasTotals}</span>
              {totalsEdge !== undefined && (
                <span className={`edge ${totalsEdge > 0 ? 'positive' : 'negative'}`}>
                  Edge: {totalsEdge > 0 ? '+' : ''}{totalsEdge.toFixed(1)}
                </span>
              )}
            </div>
          )}

          {prediction.recommendation && (
            <div className="recommendation">
              {prediction.recommendation}
            </div>
          )}
        </div>
      )}

      {showDetails && prediction?.totals_details && (
        <div className="prediction-details">
          <h4>Model Factors</h4>
          <div className="details-grid">
            {prediction.totals_details.pace_proj && (
              <div className="detail-item">
                <span className="detail-label">Pace Projection</span>
                <span className="detail-value">{prediction.totals_details.pace_proj.toFixed(1)}</span>
              </div>
            )}
            {prediction.totals_details.eff_proj && (
              <div className="detail-item">
                <span className="detail-label">Efficiency Projection</span>
                <span className="detail-value">{prediction.totals_details.eff_proj.toFixed(1)}</span>
              </div>
            )}
            {prediction.totals_details.fatigue !== undefined && (
              <div className="detail-item">
                <span className="detail-label">Fatigue Factor</span>
                <span className="detail-value">{prediction.totals_details.fatigue.toFixed(2)}</span>
              </div>
            )}
            {prediction.totals_details.recent_combined && (
              <div className="detail-item">
                <span className="detail-label">Recent Form</span>
                <span className="detail-value">{prediction.totals_details.recent_combined.toFixed(1)}</span>
              </div>
            )}
          </div>
        </div>
      )}

      <div className="click-hint">
        {showDetails ? 'Click to collapse' : 'Click for details'}
      </div>
    </div>
  );
};

export default NBAMatchCard;
