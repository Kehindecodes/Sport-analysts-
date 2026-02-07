import './App.css'
import { BrowserRouter, Routes, Route } from 'react-router-dom'
import Navbar from './components/Navbar'
import DateSelector from './components/DateSelector'
import Dashboard from './components/Dashboard'
import NBADashboard from './components/NBADashboard'
import MatchDetails from './components/MatchDetails'
import Footer from './components/Footer'
import { useState } from 'react'

type Sport = 'football' | 'nba';

function HomePage() {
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

function MatchDetailsPage() {
  return (
    <div className="app-container">
      <MatchDetails />
    </div>
  )
}

function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route path="/" element={<HomePage />} />
        <Route path="/match/:homeTeam/:awayTeam/:date" element={<MatchDetailsPage />} />
      </Routes>
    </BrowserRouter>
  )
}

export default App
