import { useState } from 'react'
import './App.css'
import PredictionForm from './components/PredictionForm'
import ResultDisplay from './components/ResultDisplay'
import { predictShots } from './api'
import type { PredictionRequest, PredictionResponse } from './api'

function App() {
  const [result, setResult] = useState<PredictionResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [isLoading, setIsLoading] = useState(false);

  const handlePrediction = async (data: PredictionRequest) => {
    setIsLoading(true);
    setError(null);
    setResult(null);
    try {
      const response = await predictShots(data);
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
        <h1>Football Shot Predictor</h1>
        <p>Predict player shots for upcoming matches</p>
      </header>
      <main>
        <PredictionForm onSubmit={handlePrediction} isLoading={isLoading} />
        <ResultDisplay result={result} error={error} />
      </main>
    </div>
  )
}

export default App
