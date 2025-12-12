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

    const totalsDetails = pred.totals_details;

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
                    {/* SPREAD PREDICTION */}
                    <div className="stat-card">
                        <div className="stat-title">📊 Spread Prediction</div>
                        <div className="stat-main-value">
                            {pred.predicted_margin > 0 ?
                                `${match.home_team} to win by ${pred.predicted_margin.toFixed(1)}` :
                                `${match.away_team} to win by ${Math.abs(pred.predicted_margin).toFixed(1)}`
                            }
                        </div>
                        {pred.vegas_spread && (
                            <div className="stat-sub-text" style={{color: '#d63384'}}>
                                Vegas Line: {pred.vegas_spread < 0 ? `Home ${pred.vegas_spread}` : `Away -${pred.vegas_spread}`}
                            </div>
                        )}
                    </div>

                    {/* TOTALS PREDICTION */}
                    {pred.projected_total && (
                        <div className="stat-card" style={{ background: 'linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%)' }}>
                            <div className="stat-title">🎯 Total Points Projection</div>

                            {/* Main Stats Row */}
                            <div style={{ display: 'flex', justifyContent: 'space-around', alignItems: 'center', margin: '15px 0' }}>
                                <div style={{ textAlign: 'center' }}>
                                    <div style={{ fontSize: '0.75em', color: '#666', textTransform: 'uppercase' }}>Model Prediction</div>
                                    <div style={{ fontSize: '2em', fontWeight: 'bold', color: '#0056b3' }}>
                                        {pred.projected_total.toFixed(1)}
                                    </div>
                                </div>

                                {pred.vegas_totals_line && (
                                    <div style={{ textAlign: 'center' }}>
                                        <div style={{ fontSize: '0.75em', color: '#666', textTransform: 'uppercase' }}>Vegas Line</div>
                                        <div style={{ fontSize: '2em', fontWeight: 'bold', color: '#d63384' }}>
                                            {pred.vegas_totals_line}
                                        </div>
                                    </div>
                                )}

                                {pred.totals_edge !== undefined && pred.totals_edge !== null && (
                                    <div style={{ textAlign: 'center' }}>
                                        <div style={{ fontSize: '0.75em', color: '#666', textTransform: 'uppercase' }}>Edge</div>
                                        <div style={{
                                            fontSize: '1.8em',
                                            fontWeight: 'bold',
                                            color: pred.totals_edge > 0 ? '#28a745' :
                                                   pred.totals_edge < 0 ? '#dc3545' : '#666'
                                        }}>
                                            {pred.totals_edge > 0 ? '+' : ''}{pred.totals_edge.toFixed(1)}
                                        </div>
                                    </div>
                                )}
                            </div>

                            {/* Recommendation Badge */}
                            {pred.total_recommendation && (
                                <div className="stat-badge" style={{
                                    background: pred.total_recommendation.includes("OVER") ? '#d4edda' :
                                               pred.total_recommendation.includes("UNDER") ? '#f8d7da' : '#fff3cd',
                                    color: pred.total_recommendation.includes("OVER") ? '#155724' :
                                           pred.total_recommendation.includes("UNDER") ? '#721c24' : '#856404',
                                    padding: '10px 20px',
                                    fontSize: '1em'
                                }}>
                                    {pred.total_recommendation.includes("OVER") ? '✅ ' :
                                     pred.total_recommendation.includes("UNDER") ? '✅ ' : '⛔ '}
                                    {pred.total_recommendation}
                                </div>
                            )}

                            {/* TOTALS BREAKDOWN */}
                            {totalsDetails && (
                                <div className="totals-breakdown" style={{ marginTop: '20px', borderTop: '1px dashed #ccc', paddingTop: '15px' }}>
                                    <div className="stat-title" style={{ fontSize: '0.85em', marginBottom: '10px' }}>Model Factors</div>
                                    <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '10px' }}>
                                        <div className="factor-item" style={{ textAlign: 'center', padding: '8px', background: '#fff', borderRadius: '8px' }}>
                                            <div style={{ fontSize: '0.75em', color: '#666', textTransform: 'uppercase' }}>Pace</div>
                                            <div style={{ fontSize: '1.2em', fontWeight: 'bold', color: '#333' }}>
                                                {totalsDetails.pace_proj?.toFixed(1) || '-'}
                                            </div>
                                        </div>
                                        <div className="factor-item" style={{ textAlign: 'center', padding: '8px', background: '#fff', borderRadius: '8px' }}>
                                            <div style={{ fontSize: '0.75em', color: '#666', textTransform: 'uppercase' }}>Efficiency</div>
                                            <div style={{ fontSize: '1.2em', fontWeight: 'bold', color: '#333' }}>
                                                {totalsDetails.eff_proj?.toFixed(1) || '-'}
                                            </div>
                                        </div>
                                        <div className="factor-item" style={{ textAlign: 'center', padding: '8px', background: '#fff', borderRadius: '8px' }}>
                                            <div style={{ fontSize: '0.75em', color: '#666', textTransform: 'uppercase' }}>Fatigue Index</div>
                                            <div style={{ fontSize: '1.2em', fontWeight: 'bold', color: totalsDetails.fatigue && totalsDetails.fatigue > 2 ? '#dc3545' : '#28a745' }}>
                                                {totalsDetails.fatigue ?? '-'}
                                            </div>
                                        </div>
                                        <div className="factor-item" style={{ textAlign: 'center', padding: '8px', background: '#fff', borderRadius: '8px' }}>
                                            <div style={{ fontSize: '0.75em', color: '#666', textTransform: 'uppercase' }}>Recent Form</div>
                                            <div style={{ fontSize: '1.2em', fontWeight: 'bold', color: '#333' }}>
                                                {totalsDetails.recent_combined?.toFixed(1) || '-'}
                                            </div>
                                        </div>
                                    </div>
                                </div>
                            )}
                        </div>
                    )}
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

                        {/* PROJECTED TOTAL */}
                        {pred.projected_total && (
                             <div className="summary-item">
                                <span className="summary-label">Total Points</span>
                                <div className="total-lines">
                                    <span className="summary-value" style={{ borderBottom: "1px dashed #666" }}>
                                        {pred.projected_total.toFixed(1)}
                                    </span>
                                    {pred.total_recommendation && (
                                         <span className="summary-value" style={{
                                            marginLeft: "8px",
                                            color: pred.total_recommendation.includes("OVER") ? "#28a745" :
                                                   pred.total_recommendation.includes("UNDER") ? "#ff4d4f" : "#888",
                                            fontWeight: "bold",
                                            fontSize: "0.9em"
                                         }}>
                                            {pred.total_recommendation.replace("BET ", "")}
                                        </span>
                                    )}
                                </div>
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
