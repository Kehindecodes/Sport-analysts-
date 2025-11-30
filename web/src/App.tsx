import { useState } from 'react'
import './App.css'
import PredictionForm from './components/PredictionForm'
import ResultDisplay from './components/ResultDisplay'
import { predictShots, predictPasses, predictBTTS, predictGoals, predictCorners } from './api'
import type { PredictionRequest, PredictionResponse, PassPredictionResponse, BTTSPredictionResponse, GoalsPredictionResponse, CornersPredictionResponse } from './api'

function App() {
  const [result, setResult] = useState<PredictionResponse | PassPredictionResponse | BTTSPredictionResponse | GoalsPredictionResponse | CornersPredictionResponse | null>(null);
  const [predictionType, setPredictionType] = useState<'shots' | 'passes' | 'btts' | 'goals' | 'corners'>('shots');
  const [error, setError] = useState<string | null>(null);
  const [isLoading, setIsLoading] = useState(false);

  const handlePrediction = async (data: PredictionRequest) => {
    setIsLoading(true);
    setError(null);
    setResult(null);
    try {
      let response;
      if (predictionType === 'shots') {
        response = await predictShots(data);
      } else if (predictionType === 'passes') {
        response = await predictPasses(data);
      } else if (predictionType === 'btts') {
        response = await predictBTTS(data);
      } else if (predictionType === 'goals') {
        response = await predictGoals(data);
      } else {
        response = await predictCorners(data);
      }
      setResult(response);
    } catch (err: any) {
      setError(err.response?.data?.detail || 'Failed to get prediction. Please check your input.');
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="app-container">
      <header>
        <h1>Football Predictor</h1>
        <p>Predict player performance for upcoming matches</p>
      </header>
      <main>
        <div className="type-selector">
            <button
                className={predictionType === 'shots' ? 'active' : ''}
                onClick={() => setPredictionType('shots')}
            >
                Shots
            </button>
            <button
                className={predictionType === 'passes' ? 'active' : ''}
                onClick={() => setPredictionType('passes')}
            >
                Passes
            </button>
            <button
                className={predictionType === 'btts' ? 'active' : ''}
                onClick={() => setPredictionType('btts')}
            >
                BTTS
            </button>
            <button
                className={predictionType === 'goals' ? 'active' : ''}
                onClick={() => setPredictionType('goals')}
            >
                Goals
            </button>
            <button
                className={predictionType === 'corners' ? 'active' : ''}
                onClick={() => setPredictionType('corners')}
            >
                Corners
            </button>
        </div>
        <PredictionForm onSubmit={handlePrediction} isLoading={isLoading} type={predictionType} />
        <ResultDisplay result={result} error={error} type={predictionType} />
      </main>
    </div>
  )
}

export default App
