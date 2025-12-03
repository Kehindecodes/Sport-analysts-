import React, { useState } from 'react';
import type { Match } from '../api';
import './MatchCard.css';

interface MatchCardProps {
  match: Match;
}

const PredictionModal: React.FC<{ match: Match; onClose: () => void }> = ({ match, onClose }) => {
    const [activeTab, setActiveTab] = useState<'winner' | 'btts' | 'goals' | 'corners'>('winner');

    const calculatePoissonProbability = (k: number, lambda: number): number => {
        let sum = 0;
        let factorial = 1;
        const expLambda = Math.exp(-lambda);
        for (let i = 0; i <= k; i++) {
            if (i > 0) factorial *= i;
            sum += (Math.pow(lambda, i) / factorial);
        }
        return 1 - (sum * expLambda);
    };

    const renderContent = () => {
        switch (activeTab) {
            case 'winner':
                const outcome = match.predictions.match_outcome;
                const maxProb = Math.max(outcome.home_win, outcome.draw, outcome.away_win);
                let predictionText = "Draw";
                if (outcome.home_win === maxProb) predictionText = "Home Win";
                if (outcome.away_win === maxProb) predictionText = "Away Win";

                return (
                    <div className="modal-content-panel">
                        <div className="stat-card">
                            <div className="stat-title">Predicted Outcome</div>
                            <div className="stat-main-value">{predictionText}</div>
                            <div className="stat-sub-text">
                                Confidence: {(maxProb * 100).toFixed(0)}%
                            </div>
                        </div>
                        <div className="stat-list">
                            <div className="stat-row">
                                <span>{match.home_team} Win</span>
                                <span className="stat-value">{(outcome.home_win * 100).toFixed(1)}%</span>
                            </div>
                            <div className="stat-row">
                                <span>Draw</span>
                                <span className="stat-value">{(outcome.draw * 100).toFixed(1)}%</span>
                            </div>
                            <div className="stat-row">
                                <span>{match.away_team} Win</span>
                                <span className="stat-value">{(outcome.away_win * 100).toFixed(1)}%</span>
                            </div>
                        </div>
                    </div>
                );
            case 'btts':
                return (
                    <div className="modal-content-panel">
                        <div className="stat-card">
                            <div className="stat-title">Both Teams To Score</div>
                            <div className="stat-main-value">{(match.predictions.btts.btts_prob * 100).toFixed(0)}%</div>
                            <div className={`stat-badge ${match.predictions.btts.btts_yes ? 'yes' : 'no'}`}>
                                {match.predictions.btts.btts_yes ? 'YES' : 'NO'}
                            </div>
                        </div>
                    </div>
                );
            case 'goals':
                return (
                    <div className="modal-content-panel">
                        <div className="stat-card">
                            <div className="stat-title">Predicted Goals</div>
                            <div className="stat-main-value">{match.predictions.goals.predicted_goals.toFixed(2)}</div>
                            <div className="stat-sub-text">
                                80% Likely Range: {match.predictions.goals.lower_bound} - {match.predictions.goals.upper_bound}
                            </div>
                        </div>
                        <div className="stat-list">
                            <div className="stat-row">
                                <span>Over 2.5 Goals</span>
                                <span className="stat-value">{(match.predictions.goals.prob_over_2_5 * 100).toFixed(0)}%</span>
                            </div>
                            <div className="stat-row">
                                <span>Over 3.5 Goals</span>
                                <span className="stat-value">{(match.predictions.goals.prob_over_3_5 * 100).toFixed(0)}%</span>
                            </div>
                        </div>
                    </div>
                );
            case 'corners':
                const homeCorners = match.predictions.corners_home;
                const awayCorners = match.predictions.corners_away;
                const totalCorners = homeCorners.predicted_corners + awayCorners.predicted_corners;

                return (
                    <div className="modal-content-panel">
                         <div className="stat-card">
                            <div className="stat-title">Predicted Corners</div>
                            <div className="stat-main-value">{totalCorners.toFixed(1)}</div>
                        </div>

                        <div className="stat-group">
                            <div className="stat-label">Team Predictions</div>
                            <div className="stat-row">
                                <div className="team-stat-info">
                                    <span className="team-stat-name">{match.home_team}</span>
                                    <span className="team-stat-range">({homeCorners.lower_bound} - {homeCorners.upper_bound})</span>
                                </div>
                                <span className="stat-value">{homeCorners.predicted_corners.toFixed(1)}</span>
                            </div>
                            <div className="stat-row">
                                <div className="team-stat-info">
                                    <span className="team-stat-name">{match.away_team}</span>
                                    <span className="team-stat-range">({awayCorners.lower_bound} - {awayCorners.upper_bound})</span>
                                </div>
                                <span className="stat-value">{awayCorners.predicted_corners.toFixed(1)}</span>
                            </div>
                        </div>

                        <div className="stat-divider"></div>

                        <div className="stat-group">
                            <div className="stat-label">Match Probabilities</div>
                            <div className="stat-row">
                                <span>Over 8.5</span>
                                <span className="stat-value">{(calculatePoissonProbability(8, totalCorners) * 100).toFixed(0)}%</span>
                            </div>
                            <div className="stat-row">
                                <span>Over 9.5</span>
                                <span className="stat-value">{(calculatePoissonProbability(9, totalCorners) * 100).toFixed(0)}%</span>
                            </div>
                            <div className="stat-row">
                                <span>Over 10.5</span>
                                <span className="stat-value">{(calculatePoissonProbability(10, totalCorners) * 100).toFixed(0)}%</span>
                            </div>
                        </div>
                    </div>
                );
            default:
                return null;
        }
    };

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
                <div className="modal-tabs">
                    <button className={activeTab === 'winner' ? 'active' : ''} onClick={() => setActiveTab('winner')}>Winner</button>
                    <button className={activeTab === 'btts' ? 'active' : ''} onClick={() => setActiveTab('btts')}>BTTS</button>
                    <button className={activeTab === 'goals' ? 'active' : ''} onClick={() => setActiveTab('goals')}>Goals</button>
                    <button className={activeTab === 'corners' ? 'active' : ''} onClick={() => setActiveTab('corners')}>Corners</button>
                </div>
                <div className="modal-body">
                    {renderContent()}
                </div>
            </div>
        </div>
    );
};

const MatchCard: React.FC<MatchCardProps> = ({ match }) => {
  const [showModal, setShowModal] = useState(false);

  return (
    <>
        <div className="match-card">
        <div className="match-header">
            <span className="league-name">{match.league}</span>
        </div>

        <div className="match-body">
            <div className="team home">
                <div className="team-name">{match.home_team}</div>
            </div>

            <div className="score-display">
                {match.home_score !== null && match.away_score !== null ? (
                    <span className="score">{match.home_score} - {match.away_score}</span>
                ) : (
                    <span className="vs">VS</span>
                )}
            </div>

            <div className="team away">
                <div className="team-name">{match.away_team}</div>
            </div>
        </div>

        <div className="prediction-summary">
            <div className="summary-item">
                <span className="summary-label">Winner</span>
                <span className="summary-value">
                    {match.predictions.match_outcome.home_win > match.predictions.match_outcome.away_win && match.predictions.match_outcome.home_win > match.predictions.match_outcome.draw ? 'Home' :
                     match.predictions.match_outcome.away_win > match.predictions.match_outcome.home_win && match.predictions.match_outcome.away_win > match.predictions.match_outcome.draw ? 'Away' : 'Draw'}
                </span>
            </div>
            <div className="summary-item">
                <span className="summary-label">BTTS</span>
                <span className={`summary-value ${match.predictions.btts.btts_yes ? 'yes-text' : 'no-text'}`}>
                    {match.predictions.btts.btts_prob >= 0.6 ? 'High Prob' : (match.predictions.btts.btts_prob * 100).toFixed(0) + '%'}
                </span>
            </div>
             <button className="view-details-btn" onClick={() => setShowModal(true)}>
                View Analysis
            </button>
        </div>
        </div>
        {showModal && <PredictionModal match={match} onClose={() => setShowModal(false)} />}
    </>
  );
};

export default MatchCard;
