import { useState } from 'react'
import './App.css'
import PredictionForm from './components/PredictionForm'
import ResultDisplay from './components/ResultDisplay'
import { predictShots, predictPasses, predictBTTS } from './api'
import type { PredictionRequest, PredictionResponse, PassPredictionResponse, BTTSPredictionResponse } from './api'

function App() {
  const [result, setResult] = useState<PredictionResponse | PassPredictionResponse | BTTSPredictionResponse | null>(null);
  const [predictionType, setPredictionType] = useState<'shots' | 'passes' | 'btts'>('shots');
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
      } else {
        response = await predictBTTS(data);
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
        </div>
        <PredictionForm onSubmit={handlePrediction} isLoading={isLoading} type={predictionType} />
        <ResultDisplay result={result} error={error} type={predictionType} />
      </main>
    </div>
  )
}

export default App
