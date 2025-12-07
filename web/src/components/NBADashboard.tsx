import React, { useState, useEffect } from 'react';
import DatePicker from './DatePicker';
import NBAMatchCard from './NBAMatchCard';
import { getNBAMatches } from '../api';
import type { NBAMatch } from '../api';
import './Dashboard.css'; // Reuse Dashboard styles

const NBADashboard: React.FC = () => {
  const [selectedDate, setSelectedDate] = useState<Date>(new Date());
  const [matches, setMatches] = useState<NBAMatch[]>([]);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetchMatches();
  }, [selectedDate]);

  const fetchMatches = async () => {
    setLoading(true);
    setError(null);
    try {
      // Format date as YYYY-MM-DD
      const dateStr = selectedDate.toISOString().split('T')[0];
      const response = await getNBAMatches(dateStr);

      if (response.status === 'no_matches') {
          setMatches([]);
          setError(response.message || "No matches found.");
      } else {
          setMatches(response.matches);
      }
    } catch (err) {
      console.error("Error fetching NBA matches:", err);
      setError("Failed to load matches. Ensure backend is running and data is available.");
      setMatches([]);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="dashboard-container">
      <div className="dashboard-header">
        <h2>NBA Schedule & Predictions</h2>
        <div className="controls">
          <DatePicker selectedDate={selectedDate.toISOString().split('T')[0]} onChange={(d) => setSelectedDate(new Date(d))} />
          <button className="refresh-btn" onClick={fetchMatches} disabled={loading}>
            {loading ? 'Refreshing...' : 'Refresh'}
          </button>
        </div>
      </div>

      {error && <div className="error-message">{error}</div>}

      <div className="matches-grid">
        {matches.map((match, index) => (
          <NBAMatchCard key={`${match.home_team}-${match.away_team}-${index}`} match={match} />
        ))}
        {!loading && matches.length === 0 && !error && (
            <div className="no-matches">No matches scheduled for this date.</div>
        )}
      </div>
    </div>
  );
};

export default NBADashboard;
