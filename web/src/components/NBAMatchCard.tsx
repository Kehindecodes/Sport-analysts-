import React, { useState } from 'react';
import type { NBAMatch } from '../api';
import './MatchCard.css'; // Reuse MatchCard styles

interface NBAMatchCardProps {
  match: NBAMatch;
}

const NBAMatchCard: React.FC<NBAMatchCardProps> = ({ match }) => {
  const [showModal, setShowModal] = useState(false);

  const prediction = match.prediction;
  const margin = prediction?.predicted_margin ?? 0;
  const projectedTotal = prediction?.projected_total ?? 0;
  const vegasSpread = prediction?.vegas_spread;
  const vegasTotals = prediction?.vegas_totals_line;

  // Determine winner prediction
  const homeWins = margin > 0;
  const spreadEdge = prediction?.edge;
  const totalsEdge = prediction?.totals_edge;

  const handleViewDetails = (e: React.MouseEvent) => {
    e.stopPropagation();
    setShowModal(true);
  };

  const closeModal = () => {
    setShowModal(false);
  };

  return (
    <>
      <div className="match-card nba-card">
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
                {margin > 0 ? '+' : ''}{margin.toFixed(1)}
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
                <span className="value">{vegasSpread > 0 ? '+' : ''}{vegasSpread}</span>
                {spreadEdge != null && (
                  <span className={`edge ${spreadEdge > 0 ? 'positive' : 'negative'}`}>
                    Edge: {spreadEdge > 0 ? '+' : ''}{spreadEdge.toFixed(1)}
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

        <button className="view-details-btn" onClick={handleViewDetails}>
          View Details
        </button>
      </div>

      {/* Modal */}
      {showModal && (
        <div className="modal-overlay" onClick={closeModal}>
          <div className="modal-container" onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <span className="modal-teams">
                {match.home_team} <span className="modal-vs">vs</span> {match.away_team}
              </span>
              <button className="modal-close" onClick={closeModal}>×</button>
            </div>

            <div className="modal-body">
              {/* Spread Prediction */}
              <div className="stat-card">
                <div className="stat-title">Predicted Margin</div>
                <div className={`stat-main-value ${margin > 0 ? 'positive' : 'negative'}`}>
                  {margin > 0 ? '+' : ''}{margin.toFixed(1)}
                </div>
                <div className="stat-sub-text">
                  {homeWins ? match.home_team : match.away_team} favored to win
                </div>
              </div>

              {/* Totals Prediction */}
              {projectedTotal > 0 && (
                <div className="stat-card">
                  <div className="stat-title">Projected Total</div>
                  <div className="stat-main-value">{projectedTotal.toFixed(1)}</div>
                  <div className="stat-sub-text">Combined points</div>
                  {vegasTotals && (
                    <div className="stat-row" style={{ marginTop: '10px' }}>
                      <span>Vegas Line:</span>
                      <span>{vegasTotals}</span>
                    </div>
                  )}
                  {totalsEdge != null && (
                    <div className={`edge-result ${totalsEdge > 0 ? 'positive' : 'negative'}`}>
                      Edge: {totalsEdge > 0 ? '+' : ''}{totalsEdge.toFixed(1)} pts
                      {totalsEdge > 0 ? ' (Over)' : ' (Under)'}
                    </div>
                  )}
                </div>
              )}

              {/* Model Factors */}
              {prediction?.totals_details && (
                <div className="stat-card">
                  <div className="stat-title">Model Factors</div>
                  <div className="stat-list">
                    {prediction.totals_details.pace_proj && (
                      <div className="stat-row">
                        <span>Pace Projection</span>
                        <span className="stat-value">{prediction.totals_details.pace_proj.toFixed(1)}</span>
                      </div>
                    )}
                    {prediction.totals_details.eff_proj && (
                      <div className="stat-row">
                        <span>Efficiency Projection</span>
                        <span className="stat-value">{prediction.totals_details.eff_proj.toFixed(1)}</span>
                      </div>
                    )}
                    {prediction.totals_details.fatigue !== undefined && (
                      <div className="stat-row">
                        <span>Fatigue Factor</span>
                        <span className="stat-value">{prediction.totals_details.fatigue.toFixed(2)}</span>
                      </div>
                    )}
                    {prediction.totals_details.recent_combined && (
                      <div className="stat-row">
                        <span>Recent Form</span>
                        <span className="stat-value">{prediction.totals_details.recent_combined.toFixed(1)}</span>
                      </div>
                    )}
                  </div>
                </div>
              )}

              {/* Vegas Spread Comparison */}
              {vegasSpread !== undefined && vegasSpread !== null && (
                <div className="stat-card">
                  <div className="stat-title">Spread Comparison</div>
                  <div className="stat-list">
                    <div className="stat-row">
                      <span>Vegas Spread</span>
                      <span className="stat-value">{vegasSpread > 0 ? '+' : ''}{vegasSpread}</span>
                    </div>
                    <div className="stat-row">
                      <span>Model Prediction</span>
                      <span className={`stat-value ${margin > 0 ? 'positive' : 'negative'}`}>
                        {margin > 0 ? '+' : ''}{margin.toFixed(1)}
                      </span>
                    </div>
                    {spreadEdge != null && (
                      <div className={`edge-result ${spreadEdge > 0 ? 'positive' : 'negative'}`}>
                        Edge: {spreadEdge > 0 ? '+' : ''}{spreadEdge.toFixed(1)} pts
                      </div>
                    )}
                  </div>
                </div>
              )}

              {prediction?.recommendation && (
                <div className="recommendation">
                  {prediction.recommendation}
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </>
  );
};

export default NBAMatchCard;

