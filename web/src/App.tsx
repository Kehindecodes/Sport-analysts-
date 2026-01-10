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
        <div className="hero-section">
          <h1>Sports Predictor</h1>
          <p className="hero-subtitle">Advanced AI-powered predictions for sports matches</p>
          <p className="hero-description">Get data-driven insights and predictions for football and basketball games</p>
        </div>

        <div className="sport-selector">
          <button
            className={selectedSport === 'football' ? 'active' : ''}
            onClick={() => setSelectedSport('football')}
          >
            <span>⚽</span> Football
          </button>
          <button
            className={selectedSport === 'nba' ? 'active' : ''}
            onClick={() => setSelectedSport('nba')}
          >
            <span>🏀</span> NBA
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
