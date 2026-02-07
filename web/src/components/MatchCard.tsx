import React, { useState, useEffect } from 'react';
import type { Match, CorrectScoreResponse } from '../api';
import { predictCorrectScore } from '../api';
import './MatchCard.css';

interface MatchCardProps {
  match: Match;
}

const PredictionModal: React.FC<{ match: Match; onClose: () => void }> = ({ match, onClose }) => {
    const [activeTab, setActiveTab] = useState<'winner' | 'btts' | 'goals' | 'corners' | 'handicap' | 'scores'>('winner');
    const [manualOdds, setManualOdds] = useState<string>('');
    const [manualEdge, setManualEdge] = useState<{edge: number, isValue: boolean} | null>(null);
    const [cornerLine, setCornerLine] = useState<string>('9.5');
    const [bttsSelection, setBttsSelection] = useState<'yes' | 'no'>('yes');
    const [goalsSelection, setGoalsSelection] = useState<'over' | 'under'>('over');
    const [cornersSelection, setCornersSelection] = useState<'over' | 'under'>('over');
    const [correctScoreData, setCorrectScoreData] = useState<CorrectScoreResponse | null>(null);
    const [loadingScores, setLoadingScores] = useState(false);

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

    const calculateEdge = (prob: number, oddsStr: string) => {
        const odds = parseFloat(oddsStr);
        if (isNaN(odds) || odds <= 1) {
            setManualEdge(null);
            return;
        }
        const impliedProb = 1 / odds;
        const edge = prob - impliedProb;
        setManualEdge({
            edge: parseFloat((edge * 100).toFixed(1)),
            isValue: edge > 0
        });
    };



    // Reset manual odds when changing tabs
    React.useEffect(() => {
        setManualOdds('');
        setManualEdge(null);
    }, [activeTab]);

    // Fetch correct score data when scores tab is selected
    useEffect(() => {
        if (activeTab === 'scores' && !correctScoreData && !loadingScores) {
            setLoadingScores(true);
            predictCorrectScore({
                home_team: match.home_team,
                away_team: match.away_team,
                home_xg: match.predictions.goals.home_xg,
                away_xg: match.predictions.goals.away_xg,
                league: match.league
            })
            .then(data => {
                setCorrectScoreData(data);
                setLoadingScores(false);
            })
            .catch(() => setLoadingScores(false));
        }
    }, [activeTab, match, correctScoreData, loadingScores]);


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

                         {/* VALUE BET SECTION */}
                         {outcome.value_bets && outcome.value_bets.length > 0 && (
                            <div className="value-bet-section">
                                <div className="value-bet-header">🔥 Value Bet Found!</div>
                                {outcome.value_bets.map((vb, idx) => (
                                    <div key={idx} className="value-bet-card">
                                        <div className="vb-market">{vb.market}</div>
                                        <div className="vb-selection">{vb.selection}</div>
                                        <div className="vb-details">
                                            <span>Odds: <strong>{vb.odds}</strong></span>
                                            <span>Edge: <strong>{vb.edge}%</strong></span>
                                        </div>
                                         <div className="vb-prob">Model Prob: {vb.model_prob}% using Fair Odds {(100/vb.model_prob).toFixed(2)}</div>
                                    </div>
                                ))}
                            </div>
                        )}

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

                        {/* MANUAL ODDS CALCULATOR */}
                        <div className="manual-calc-section">
                            <div className="manual-calc-title">Check Value (Enter Odds)</div>

                            {/* Yes/No Toggle */}
                            <div className="calc-controls" style={{ marginBottom: '8px' }}>
                                <label className="calc-toggle-label">
                                    <input
                                        type="radio"
                                        name="btts_toggle"
                                        value="yes"
                                        checked={bttsSelection === 'yes'}
                                        onChange={() => {
                                            setBttsSelection('yes');
                                            if(manualOdds) calculateEdge(match.predictions.btts.btts_prob, manualOdds);
                                        }}
                                    /> YES
                                </label>
                                <label className="calc-toggle-label">
                                    <input
                                        type="radio"
                                        name="btts_toggle"
                                        value="no"
                                        checked={bttsSelection === 'no'}
                                        onChange={() => {
                                            setBttsSelection('no');
                                            // Prob of NO is 1 - YES
                                            if(manualOdds) calculateEdge(1 - match.predictions.btts.btts_prob, manualOdds);
                                        }}
                                    /> NO
                                </label>
                            </div>

                            <input
                                type="number"
                                placeholder="e.g. 1.90"
                                value={manualOdds}
                                onChange={(e) => {
                                    setManualOdds(e.target.value);
                                    const prob = bttsSelection === 'yes'
                                        ? match.predictions.btts.btts_prob
                                        : (1 - match.predictions.btts.btts_prob);
                                    calculateEdge(prob, e.target.value);
                                }}
                                className="odds-input"
                            />
                            {manualEdge && (
                                <div className={`edge-result ${manualEdge.isValue ? 'positive' : 'negative'}`}>
                                    Edge ({bttsSelection.toUpperCase()}): {manualEdge.edge > 0 ? '+' : ''}{manualEdge.edge}%
                                    {manualEdge.isValue ? ' (VALUE BET)' : ' (NO VALUE)'}
                                </div>
                            )}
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


                        {/* MANUAL ODDS CALCULATOR FOR OVER/UNDER 2.5 */}
                        <div className="manual-calc-section">
                            <div className="manual-calc-title">Check Value (Over/Under 2.5)</div>

                            {/* Over/Under Toggle */}
                            <div className="calc-controls" style={{ marginBottom: '8px' }}>
                                <label className="calc-toggle-label">
                                    <input
                                        type="radio"
                                        name="goals_toggle"
                                        value="over"
                                        checked={goalsSelection === 'over'}
                                        onChange={() => {
                                            setGoalsSelection('over');
                                            if(manualOdds) calculateEdge(match.predictions.goals.prob_over_2_5, manualOdds);
                                        }}
                                    /> OVER
                                </label>
                                <label className="calc-toggle-label">
                                    <input
                                        type="radio"
                                        name="goals_toggle"
                                        value="under"
                                        checked={goalsSelection === 'under'}
                                        onChange={() => {
                                            setGoalsSelection('under');
                                            // Prob Under = 1 - Prob Over
                                            if(manualOdds) calculateEdge(1 - match.predictions.goals.prob_over_2_5, manualOdds);
                                        }}
                                    /> UNDER
                                </label>
                            </div>

                            <input
                                type="number"
                                placeholder="Odd"
                                value={manualOdds}
                                onChange={(e) => {
                                    setManualOdds(e.target.value);
                                    const prob = goalsSelection === 'over'
                                        ? match.predictions.goals.prob_over_2_5
                                        : (1 - match.predictions.goals.prob_over_2_5);
                                    calculateEdge(prob, e.target.value);
                                }}
                                className="odds-input"
                            />
                            {manualEdge && (
                                <div className={`edge-result ${manualEdge.isValue ? 'positive' : 'negative'}`}>
                                    Edge ({goalsSelection.toUpperCase()}): {manualEdge.edge > 0 ? '+' : ''}{manualEdge.edge}%
                                    {manualEdge.isValue ? ' (VALUE)' : ' (NO VALUE)'}
                                </div>
                            )}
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

                         {/* MANUAL ODDS CALCULATOR */}
                         <div className="manual-calc-section">
                            <div className="manual-calc-title">Check Value</div>

                             {/* Over/Under Toggle */}
                            <div className="calc-controls" style={{ marginBottom: '8px' }}>
                                <label className="calc-toggle-label">
                                    <input
                                        type="radio"
                                        name="corners_toggle"
                                        value="over"
                                        checked={cornersSelection === 'over'}
                                        onChange={() => {
                                            setCornersSelection('over');
                                            // Recalc
                                            const k = parseInt(cornerLine.split('.')[0]);
                                            const probOver = calculatePoissonProbability(k, totalCorners);
                                            if(manualOdds) calculateEdge(probOver, manualOdds);
                                        }}
                                    /> OVER
                                </label>
                                <label className="calc-toggle-label">
                                    <input
                                        type="radio"
                                        name="corners_toggle"
                                        value="under"
                                        checked={cornersSelection === 'under'}
                                        onChange={() => {
                                            setCornersSelection('under');
                                            const k = parseInt(cornerLine.split('.')[0]);
                                            const probOver = calculatePoissonProbability(k, totalCorners);
                                            // Prob Under = 1 - Prob Over
                                            if(manualOdds) calculateEdge(1 - probOver, manualOdds);
                                        }}
                                    /> UNDER
                                </label>
                            </div>

                            <div className="calc-controls">
                                <select
                                    value={cornerLine}
                                    onChange={(e) => {
                                        setCornerLine(e.target.value);
                                        if(manualOdds) {
                                             const k = parseInt(e.target.value.split('.')[0]);
                                             const probOver = calculatePoissonProbability(k, totalCorners);
                                             const finalProb = cornersSelection === 'over' ? probOver : (1 - probOver);
                                             calculateEdge(finalProb, manualOdds);
                                        }
                                    }}
                                    className="line-select"
                                >
                                    <option value="8.5">8.5</option>
                                    <option value="9.5">9.5</option>
                                    <option value="10.5">10.5</option>
                                    <option value="11.5">11.5</option>
                                </select>
                                <input
                                    type="number"
                                    placeholder="Odds"
                                    value={manualOdds}
                                    onChange={(e) => {
                                        setManualOdds(e.target.value);
                                        const k = parseInt(cornerLine.split('.')[0]);
                                        const probOver = calculatePoissonProbability(k, totalCorners);
                                        const finalProb = cornersSelection === 'over' ? probOver : (1 - probOver);
                                        calculateEdge(finalProb, e.target.value);
                                    }}
                                    className="odds-input"
                                />
                            </div>
                             {manualEdge && (
                                <div className={`edge-result ${manualEdge.isValue ? 'positive' : 'negative'}`}>
                                    Edge ({cornersSelection.toUpperCase()} {cornerLine}): {manualEdge.edge > 0 ? '+' : ''}{manualEdge.edge}%
                                    {manualEdge.isValue ? ' (VALUE)' : ' (NO VALUE)'}
                                </div>
                            )}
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
            case 'handicap':
                const handicap = match.predictions.asian_handicap;
                if (!handicap) {
                    return (
                        <div className="modal-content-panel">
                            <div className="stat-card">
                                <div className="stat-title">Asian Handicap</div>
                                <div className="stat-main-value">N/A</div>
                            </div>
                        </div>
                    );
                }

                const marginColor = handicap.predicted_margin > 0 ? '#00c853' :
                                   handicap.predicted_margin < 0 ? '#ff5252' : '#888';
                const recColor = handicap.recommendation.includes('HOME') ? '#00c853' :
                                handicap.recommendation.includes('AWAY') ? '#ff5252' : '#888';

                return (
                    <div className="modal-content-panel">
                        <div className="stat-card">
                            <div className="stat-title">Predicted Margin (Home - Away)</div>
                            <div className="stat-main-value" style={{ color: marginColor }}>
                                {handicap.predicted_margin > 0 ? '+' : ''}{handicap.predicted_margin.toFixed(2)}
                            </div>
                            <div className="stat-sub-text">
                                Home team expected to {handicap.predicted_margin > 0 ? 'win by ' + Math.abs(handicap.predicted_margin).toFixed(1) : handicap.predicted_margin < 0 ? 'lose by ' + Math.abs(handicap.predicted_margin).toFixed(1) : 'draw'}
                            </div>
                        </div>

                        <div className="stat-card" style={{ marginTop: '16px' }}>
                            <div className="stat-title">Recommendation (Line: {handicap.handicap_line})</div>
                            <div className="stat-main-value" style={{ color: recColor, fontSize: '1.2rem' }}>
                                {handicap.recommendation === 'NO BET' ? '⛔ NO BET' :
                                 handicap.recommendation.includes('HOME') ? '✅ ' + match.home_team + ' (Cover)' :
                                 '✅ ' + match.away_team + ' (+Spread)'}
                            </div>
                            {handicap.confidence > 0 && (
                                <div className="stat-sub-text">
                                    Confidence: {(handicap.confidence * 100).toFixed(0)}%
                                </div>
                            )}
                        </div>

                        <div className="stat-list" style={{ marginTop: '16px' }}>
                            <div className="stat-row">
                                <span>Predicted Margin</span>
                                <span className="stat-value" style={{ color: marginColor }}>
                                    {handicap.predicted_margin > 0 ? '+' : ''}{handicap.predicted_margin.toFixed(2)} goals
                                </span>
                            </div>
                            <div className="stat-row">
                                <span>Edge vs Line</span>
                                <span className="stat-value" style={{ color: handicap.edge > 0 ? '#00c853' : '#ff5252' }}>
                                    {handicap.edge > 0 ? '+' : ''}{handicap.edge.toFixed(2)}
                                </span>
                            </div>
                        </div>
                    </div>
                );
            case 'scores':
                if (loadingScores) {
                    return (
                        <div className="modal-content-panel">
                            <div className="stat-card">
                                <div className="stat-title">Loading Scorelines...</div>
                            </div>
                        </div>
                    );
                }
                if (!correctScoreData) {
                    return (
                        <div className="modal-content-panel">
                            <div className="stat-card">
                                <div className="stat-title">Correct Score Prediction</div>
                                <div className="stat-main-value">Loading...</div>
                            </div>
                        </div>
                    );
                }
                return (
                    <div className="modal-content-panel">
                        <div className="stat-card">
                            <div className="stat-title">🎯 Top Predicted Scorelines</div>
                            <div className="stat-sub-text">Dixon-Coles Model</div>
                        </div>

                        <div className="stat-list">
                            {correctScoreData.top_scorelines.map(([score, prob], idx) => (
                                <div key={score} className="stat-row">
                                    <span style={{ fontWeight: idx === 0 ? 'bold' : 'normal' }}>
                                        {idx === 0 ? '🥇' : idx === 1 ? '🥈' : idx === 2 ? '🥉' : ''} {score}
                                    </span>
                                    <span className="stat-value">{(prob * 100).toFixed(1)}%</span>
                                </div>
                            ))}
                        </div>

                        <div className="stat-divider"></div>

                        <div className="stat-group">
                            <div className="stat-label">Derived Probabilities</div>
                            <div className="stat-row">
                                <span>BTTS</span>
                                <span className="stat-value">{(correctScoreData.btts_prob * 100).toFixed(0)}%</span>
                            </div>
                            <div className="stat-row">
                                <span>Over 2.5 Goals</span>
                                <span className="stat-value">{(correctScoreData.over_25_prob * 100).toFixed(0)}%</span>
                            </div>
                            <div className="stat-row">
                                <span>Expected Goals</span>
                                <span className="stat-value">{correctScoreData.expected_goals.toFixed(2)}</span>
                            </div>
                        </div>

                        <div className="stat-divider"></div>

                        <div className="stat-group">
                            <div className="stat-label">1X2 from Score Matrix</div>
                            <div className="stat-row">
                                <span>Home Win</span>
                                <span className="stat-value">{(correctScoreData.home_win_prob * 100).toFixed(1)}%</span>
                            </div>
                            <div className="stat-row">
                                <span>Draw</span>
                                <span className="stat-value">{(correctScoreData.draw_prob * 100).toFixed(1)}%</span>
                            </div>
                            <div className="stat-row">
                                <span>Away Win</span>
                                <span className="stat-value">{(correctScoreData.away_win_prob * 100).toFixed(1)}%</span>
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
                    <button className={activeTab === 'scores' ? 'active' : ''} onClick={() => setActiveTab('scores')}>Scores</button>
                    <button className={activeTab === 'handicap' ? 'active' : ''} onClick={() => setActiveTab('handicap')}>AH</button>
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
