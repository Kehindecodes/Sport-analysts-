import React from 'react';
import type { PredictionResponse } from '../api';

interface ResultDisplayProps {
    result: PredictionResponse | null;
    error: string | null;
}

const ResultDisplay: React.FC<ResultDisplayProps> = ({ result, error }) => {
    if (error) {
        return <div className="result-display error">{error}</div>;
    }

    if (!result) {
        return null;
    }

    return (
        <div className="result-display success">
            <h2>Prediction Result</h2>
            <p><strong>Player:</strong> {result.player}</p>
            <p className="prediction-value">
                Expected Shots: <span>{result.predicted_shots.toFixed(2)}</span>
            </p>
        </div>
    );
};

export default ResultDisplay;
