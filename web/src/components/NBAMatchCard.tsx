import React, { useState } from 'react';
import type { NBAMatch } from '../api';
import './NBAMatchCard.css'; // Use new NBA styles

interface NBAMatchCardProps {
  match: NBAMatch;
}

const NBAMatchCard: React.FC<NBAMatchCardProps> = ({ match }) => {
  const [showModal, setShowModal] = useState(false);

  const prediction = match.prediction;
  const margin = prediction?.predicted_margin ?? 0;
  const projectedTotal = prediction?.projected_total ?? 0;
  const vegasSpread = prediction?.vegas_spread;
  const vegasTotalsLine = prediction?.vegas_totals_line;

  // Derived variables for Modal usage
  const homeWins = margin > 0;
  const spreadEdge = prediction?.edge;
  const totalsEdge = prediction?.totals_edge;

  // Format Gametime
  const displayTime = match.time || match.date;

  // Determine Status (Simple approximation since status field is missing)
  // If we had scores, we could determine if live/final. Without scores, assume scheduled.
  const isLive = false;

  const closeModal = () => {
    setShowModal(false);
  };

  return (
    <>
      <div className={`nba-match-card ${isLive ? 'live' : ''}`} onClick={() => setShowModal(true)}>

        {/* Header: Time & Status */}
        <div className="nba-card-header">
          <span className="nba-time">{displayTime}</span>
          <span className={`nba-status-badge`}>
            SCHEDULED
          </span>
        </div>

        {/* Prediction Confidence Pill (if high confidence) */}
        {Math.abs(margin) > 5 && (
            <div className="nba-confidence">
                {margin > 0 ? "HOME LOCK" : "AWAY LOCK"}
            </div>
        )}

        {/* Teams & Scores */}
        <div className="nba-teams">
          <div className="nba-team-row">
            <span className={`nba-team-name ${margin < 0 ? 'winner' : ''}`}>{match.away_team}</span>
            <span className="nba-team-score">-</span>
          </div>
          <div className="nba-team-row">
            <span className={`nba-team-name ${margin > 0 ? 'winner' : ''}`}>{match.home_team}</span>
            <span className="nba-team-score">-</span>
          </div>
        </div>

        {/* Betting Insights */}
        <div className="nba-insights">
            <div className="nba-stat-box">
                <span className="nba-stat-label">Model Spread</span>
                <span className={`nba-stat-value ${Math.abs(margin - (vegasSpread || 0)) > 3 ? 'highlight' : ''}`}>
                    {margin > 0 ? `Home +${margin.toFixed(1)}` : `Away ${margin.toFixed(1)}`}
                </span>
                {vegasSpread && <span className="nba-sub-stat">Vegas: {vegasSpread}</span>}
            </div>

            <div className="nba-stat-box">
                <span className="nba-stat-label">Total Proj</span>
                <span className={`nba-stat-value ${Math.abs(projectedTotal - (vegasTotalsLine || 0)) > 5 ? 'highlight' : ''}`}>
                    {projectedTotal.toFixed(1)}
                </span>
                {vegasTotalsLine && <span className="nba-sub-stat">Vegas: {vegasTotalsLine}</span>}
            </div>
        </div>
      </div>

      {/* Modal - Keeping minimal logic but using NBA styling classes where possible */}
      {showModal && (
        <div className="modal-overlay" onClick={closeModal}>
          <div className="modal-container no-padding" onClick={(e) => e.stopPropagation()}>
            <div className="modal-header nba-modal-header">
              <span className="modal-teams">
                {match.away_team} @ {match.home_team}
              </span>
              <button className="modal-close" onClick={closeModal}>×</button>
            </div>

            <div className="modal-body nba-modal-body">
              {/* Spread Prediction Detail */}
              <div className="nba-stat-card">
                <div className="nba-stat-title">Spread Edge</div>
                <div className="nba-stat-grid">
                    <div className="nba-stat-row">
                        <span>Model</span>
                        <span className={margin > 0 ? 'positive' : 'negative'}>
                            {margin > 0 ? `Home +${margin.toFixed(1)}` : `Away ${margin.toFixed(1)}`}
                        </span>
                    </div>
                    {vegasSpread !== undefined && (
                    <div className="nba-stat-row">
                        <span>Vegas</span>
                        <span>{vegasSpread}</span>
                    </div>
                    )}
                    {spreadEdge != null && (
                        <div className={`nba-edge-result ${spreadEdge > 0 ? 'positive' : 'negative'}`}>
                            Edge: {spreadEdge.toFixed(1)} pts
                        </div>
                    )}
                </div>
              </div>

              {/* Totals Prediction Detail */}
              {projectedTotal > 0 && (
                <div className="nba-stat-card">
                  <div className="nba-stat-title">Totals Edge</div>
                  <div className="nba-stat-grid">
                    <div className="nba-stat-row">
                        <span>Projected</span>
                        <span>{projectedTotal.toFixed(1)}</span>
                    </div>
                    {vegasTotalsLine !== undefined && (
                    <div className="nba-stat-row">
                        <span>Vegas Line</span>
                        <span>{vegasTotalsLine}</span>
                    </div>
                    )}
                    {totalsEdge != null && (
                        <div className={`nba-edge-result ${totalsEdge > 0 ? 'positive' : 'negative'}`}>
                            Edge: {totalsEdge.toFixed(1)} pts ({totalsEdge > 0 ? 'Over' : 'Under'})
                        </div>
                    )}
                  </div>
                </div>
              )}

              {prediction?.recommendation && (
                <div className="nba-recommendation">
                  <strong>Pick:</strong> {prediction.recommendation}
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
