import React, { useState } from 'react';
import type { NBAMatch } from '../api';
import './MatchCard.css'; // Reuse MatchCard styles where possible

interface NBAMatchCardProps {
  match: NBAMatch;
}

// Add a specific style for handicap if needed
// Inline style or new class in css file.
// For now, let's keep it simple.

const AnalysisModal: React.FC<{ match: NBAMatch; onClose: () => void }> = ({ match, onClose }) => {
    const pred = match.prediction;
    if (!pred) return null;



    return (
        <div className="modal-overlay" onClick={onClose}>
            <div className="modal-container" onClick={e => e.stopPropagation()}>
                <div className="modal-header">
                    <div className="modal-teams">
                        <span>{match.home_team}</span>
                        <span className="modal-vs">vs</span>
                        <span>{match.away_team}</span>
                    </div>
                    <button className="modal-close" onClick={onClose}>&times;</button>
                </div>
                <div className="modal-body">
                    <div className="modal-content-panel">
                        <div className="stat-card">
                            <div className="stat-title">Projected Outcome</div>
                            <div className="stat-main-value">
                                {pred.predicted_margin > 0 ?
                                    `${match.home_team} to win by ${pred.predicted_margin.toFixed(1)}` :
                                    `${match.away_team} to win by ${Math.abs(pred.predicted_margin).toFixed(1)}`
                                }
                            </div>
                        </div>


                    </div>
                </div>
            </div>
        </div>
    );
};

const NBAMatchCard: React.FC<NBAMatchCardProps> = ({ match }) => {
  const [showModal, setShowModal] = useState(false);
  const pred = match.prediction;

  return (
    <>
        <div className="match-card">
            <div className="match-body">
                <div className="team home">
                    <div className="team-name">{match.home_team}</div>
                </div>

                <div className="score-display">
                    {match.time && <div className="match-time">{match.time}</div>}
                    <span className="vs">VS</span>
                </div>

                <div className="team away">
                    <div className="team-name">{match.away_team}</div>
                </div>
            </div>

            {pred ? (
                <div className="prediction-summary">
                    <div className="stats-container">
                        <div className="summary-item">
                            <span className="summary-label">Forecast</span>
                            <span className="summary-value">
                           {pred.predicted_margin > 0 ?
                                `${match.home_team} by ${pred.predicted_margin.toFixed(1)}` :
                                `${match.away_team} by ${Math.abs(pred.predicted_margin).toFixed(1)}`
                            }
                        </span>
                        </div>
                        <div className="summary-item">
                            <span className="summary-label">Handicap</span>
                            <div className="handicap-lines">
                                <span className="summary-value handicap favorite">
                                {pred.predicted_margin > 0 ?
                                    `${match.home_team} -${pred.predicted_margin.toFixed(1)}` :
                                    `${match.away_team} -${Math.abs(pred.predicted_margin).toFixed(1)}`
                                }
                                </span>
                            </div>
                        </div>

                        {/* VEGAS SPREAD & EDGE */}
                         {pred.vegas_spread !== undefined && (
                            <div className="summary-item">
                                <span className="summary-label">Vegas Line</span>
                                <span className="summary-value" style={{ color: "#d63384", fontWeight: "bold" }}>
                                    {pred.vegas_spread < 0 ?
                                        `Home ${pred.vegas_spread}` :
                                        `Away -${pred.vegas_spread}`
                                    }
                                </span>
                            </div>
                        )}
                    </div>

                    {/* RECOMMENDATION BANNER */}
                    {pred.recommendation && (
                        <div className="recommendation-banner">
                            {pred.recommendation}
                        </div>
                    )}

                     <button className="view-details-btn" onClick={() => setShowModal(true)}>
                        View Analysis
                    </button>
                </div>
            ) : (
                <div className="prediction-summary">
                    <span>No prediction available (Missing stats)</span>
                </div>
            )}
        </div>
        {showModal && <AnalysisModal match={match} onClose={() => setShowModal(false)} />}
    </>
  );
};

export default NBAMatchCard;
