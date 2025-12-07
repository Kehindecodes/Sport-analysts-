import './App.css'
import Dashboard from './components/Dashboard'
import NBADashboard from './components/NBADashboard'
import { useState } from 'react'

type Sport = 'football' | 'nba';

function App() {
  const [selectedSport, setSelectedSport] = useState<Sport>('football');

  return (
    <div className="app-container">
      <header>
        <h1>Sports Predictor</h1>
        <p>Predict outcomes for upcoming matches</p>

        <div className="sport-selector">
          <button
            className={selectedSport === 'football' ? 'active' : ''}
            onClick={() => setSelectedSport('football')}
          >
            ⚽ Football
          </button>
          <button
            className={selectedSport === 'nba' ? 'active' : ''}
            onClick={() => setSelectedSport('nba')}
          >
            🏀 NBA
          </button>
        </div>
      </header>
      <main>
        {selectedSport === 'football' ? (
          <Dashboard />
        ) : (
          <NBADashboard />
        )}
      </main>
    </div>
  )
}

export default App
