import React, { useState, useEffect, useCallback } from 'react';
import NBAMatchCard from './NBAMatchCard';
import { getNBAMatches } from '../api';
import type { NBAMatch } from '../api';
import './NBADashboard.css';

interface NBADashboardProps {
  selectedDate: string;
}

const NBADashboard: React.FC<NBADashboardProps> = ({ selectedDate }) => {
  const [matches, setMatches] = useState<NBAMatch[]>([]);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const fetchMatches = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const response = await getNBAMatches(selectedDate);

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
  }, [selectedDate]);

  useEffect(() => {
    fetchMatches();
  }, [fetchMatches]);

  return (
    <div className="dashboard nba-dashboard">
      {error && <div className="error-message">{error}</div>}

      {loading ? (
        <div className="nba-loading">
          <div className="loader"></div>
          <span>Loading NBA Action...</span>
        </div>
      ) : (
        <div className="matches-container">
          {matches.length === 0 && !error ? (
            <div className="no-matches">No matches scheduled for this date.</div>
          ) : (
            <div className="matches-grid">
              {matches.map((match, index) => (
                <NBAMatchCard key={`${match.home_team}-${match.away_team}-${index}`} match={match} />
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
};

export default NBADashboard;
