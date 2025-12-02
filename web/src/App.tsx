import './App.css'
import Dashboard from './components/Dashboard'

function App() {
  return (
    <div className="app-container">
      <header>
        <h1>Football Predictor</h1>
        <p>Predict player performance for upcoming matches</p>
      </header>
      <main>
        <Dashboard />
      </main>
    </div>
  )
}

export default App
