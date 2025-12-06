import React, { useState } from 'react';
import PredictionForm from './PredictionForm';
import ResultDisplay from './ResultDisplay';
import { predictShots, predictPasses } from '../api';
import type { PredictionRequest, PredictionResponse, PassPredictionResponse } from '../api';
import './PlayerPredictions.css';

const PlayerPredictions: React.FC = () => {
    const [predictionType, setPredictionType] = useState<'shots' | 'passes'>('shots');
    const [isLoading, setIsLoading] = useState(false);
    const [result, setResult] = useState<PredictionResponse | PassPredictionResponse | null>(null);
    const [error, setError] = useState<string | null>(null);

    const handlePrediction = async (data: PredictionRequest) => {
        setIsLoading(true);
        setError(null);
        setResult(null);

        try {
            if (predictionType === 'shots') {
                const prediction = await predictShots(data);
                setResult(prediction);
            } else {
                const prediction = await predictPasses(data);
                setResult(prediction);
            }
        } catch (err: any) {
            setError(err.response?.data?.error || err.message || 'Failed to get prediction');
        } finally {
            setIsLoading(false);
        }
    };

    return (
        <div className="player-predictions">
            <div className="prediction-type-selector">
                <button
                    className={predictionType === 'shots' ? 'active' : ''}
                    onClick={() => {
                        setPredictionType('shots');
                        setResult(null);
                        setError(null);
                    }}
                >
                    🎯 Shot Predictions
                </button>
                <button
                    className={predictionType === 'passes' ? 'active' : ''}
                    onClick={() => {
                        setPredictionType('passes');
                        setResult(null);
                        setError(null);
                    }}
                >
                    ⚽ Pass Predictions
                </button>
            </div>

            <div className="prediction-content">
                <div className="form-section">
                    <h2>{predictionType === 'shots' ? 'Predict Player Shots' : 'Predict Player Passes'}</h2>
                    <PredictionForm
                        onSubmit={handlePrediction}
                        isLoading={isLoading}
                        type={predictionType}
                    />
                </div>

                {(result || error) && (
                    <div className="result-section">
                        <ResultDisplay
                            result={result}
                            error={error}
                            type={predictionType}
                        />
                    </div>
                )}
            </div>
        </div>
    );
};

export default PlayerPredictions;
