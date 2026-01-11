import './App.css'
import Navbar from './components/Navbar'
import DateSelector from './components/DateSelector'
import Dashboard from './components/Dashboard'
import NBADashboard from './components/NBADashboard'
import Footer from './components/Footer'
import { useState } from 'react'

type Sport = 'football' | 'nba';

function App() {
  const [selectedSport, setSelectedSport] = useState<Sport>('football');
  const [selectedDate, setSelectedDate] = useState<string>(new Date().toISOString().split('T')[0]);

  return (
    <div className="app-container">
      <Navbar selectedSport={selectedSport} onSportChange={setSelectedSport} />

      <main>
        <DateSelector selectedDate={selectedDate} onDateChange={setSelectedDate} />

        <div className="matches-section">
          {selectedSport === 'football' ? (
            <Dashboard selectedDate={selectedDate} />
          ) : (
            <NBADashboard selectedDate={selectedDate} />
          )}
        </div>
      </main>

      <Footer />
    </div>
  )
}

export default App
