import React from 'react';
import type { PredictionResponse, PassPredictionResponse, BTTSPredictionResponse, GoalsPredictionResponse } from '../api';

interface ResultDisplayProps {
    result: PredictionResponse | PassPredictionResponse | BTTSPredictionResponse | GoalsPredictionResponse | null;
    error: string | null;
    type: 'shots' | 'passes' | 'btts' | 'goals';
}

const ResultDisplay: React.FC<ResultDisplayProps> = ({ result, error, type }) => {
    if (error) {
        return <div className="result-display error">{error}</div>;
    }

    if (!result) {
        return null;
    }

    if (type === 'shots') {
        const shotResult = result as PredictionResponse;
        return (
            <div className="result-display success">
                <h2>{shotResult.player}</h2>

                <div className="main-stat">
                    <p className="label">Expected Shots</p>
                    <p className="value">{shotResult.predicted_shots.toFixed(2)}</p>
                    <p className="sub-label">80% likely range: {shotResult.lower_bound} – {shotResult.upper_bound} shots</p>
                </div>

                <div className="stats-grid">
                    <div className="stat-item">
                        <span className="stat-label">0 Shots</span>
                        <span className="stat-value">{(shotResult.prob_0 * 100).toFixed(1)}%</span>
                    </div>
                    <div className="stat-item">
                        <span className="stat-label">Over 2.5</span>
                        <span className="stat-value">{(shotResult.prob_over_2_5 * 100).toFixed(1)}%</span>
                    </div>
                    <div className="stat-item">
                        <span className="stat-label">Over 3.5</span>
                        <span className="stat-value">{(shotResult.prob_over_3_5 * 100).toFixed(1)}%</span>
                    </div>
                    <div className="stat-item">
                        <span className="stat-label">Over 4.5</span>
                        <span className="stat-value">{(shotResult.prob_over_4_5 * 100).toFixed(1)}%</span>
                    </div>
                </div>
            </div>
        );
    } else if (type === 'passes') {
        const passResult = result as PassPredictionResponse;
        return (
            <div className="result-display success">
                <h2>{passResult.player}</h2>

                <div className="main-stat">
                    <p className="label">Expected Passes</p>
                    <p className="value">{passResult.predicted_passes.toFixed(1)}</p>
                    <p className="sub-label">80% likely range: {passResult.lower_bound} – {passResult.upper_bound} passes</p>
                </div>

                <div className="stats-grid">
                    <div className="stat-item">
                        <span className="stat-label">Over 30</span>
                        <span className="stat-value">{(passResult.prob_over_30 * 100).toFixed(1)}%</span>
                    </div>
                    <div className="stat-item">
                        <span className="stat-label">Over 50</span>
                        <span className="stat-value">{(passResult.prob_over_50 * 100).toFixed(1)}%</span>
                    </div>
                    <div className="stat-item">
                        <span className="stat-label">Over 70</span>
                        <span className="stat-value">{(passResult.prob_over_70 * 100).toFixed(1)}%</span>
                    </div>
                </div>
            </div>
        );
    } else if (type === 'btts') {
        const bttsResult = result as BTTSPredictionResponse;
        return (
            <div className="result-display success">
                <h2>{bttsResult.home_team} vs {bttsResult.away_team}</h2>
                <div className="main-stat">
                    <p className="label">Both Teams To Score?</p>
                    <p className="value">{bttsResult.btts_yes ? "YES" : "NO"}</p>
                    <p className="sub-label">Probability: {(bttsResult.btts_prob * 100).toFixed(1)}%</p>
                </div>
            </div>
        );
    } else {
        const goalsResult = result as GoalsPredictionResponse;
        return (
            <div className="result-display success">
                <h2>Total Goals Prediction</h2>
                <div className="main-stat">
                    <p className="label">Expected Goals</p>
                    <p className="value">{goalsResult.predicted_goals.toFixed(2)}</p>
                    <p className="sub-label">80% likely range: {goalsResult.lower_bound} – {goalsResult.upper_bound} goals</p>
                </div>

                <div className="stats-grid">
                    <div className="stat-item">
                        <span className="stat-label">Over 2.5</span>
                        <span className="stat-value">{(goalsResult.prob_over_2_5 * 100).toFixed(1)}%</span>
                    </div>
                    <div className="stat-item">
                        <span className="stat-label">Over 3.5</span>
                        <span className="stat-value">{(goalsResult.prob_over_3_5 * 100).toFixed(1)}%</span>
                    </div>
                </div>
            </div>
        );
    }
};

export default ResultDisplay;
