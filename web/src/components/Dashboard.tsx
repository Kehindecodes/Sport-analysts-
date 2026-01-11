import React, { useState, useEffect, useCallback } from 'react';
import { getMatches } from '../api';
import type { Match } from '../api';
import MatchCard from './MatchCard';
import './Dashboard.css';

interface DashboardProps {
  selectedDate: string;
}

const Dashboard: React.FC<DashboardProps> = ({ selectedDate }) => {
  const [matches, setMatches] = useState<Match[]>([]);
  const [loading, setLoading] = useState<boolean>(false);
  const [status, setStatus] = useState<string>('');
  const [message, setMessage] = useState<string>('');

  const fetchMatches = useCallback(async () => {
    setLoading(true);
    try {
      console.log("Fetching matches for date:", selectedDate);
      const data = await getMatches(selectedDate);
      console.log("Matches data:", data);
      setMatches(data.matches);
      setStatus(data.status || '');
      setMessage(data.message || '');
    } catch (error) {
      console.error("Error fetching matches:", error);
    } finally {
      setLoading(false);
    }
  }, [selectedDate]);

  useEffect(() => {
    fetchMatches();
  }, [fetchMatches]);

  const [selectedLeague, setSelectedLeague] = useState<string>('All');

  // ... (existing useEffect and fetchMatches)

  // ... (existing handleDateChange and handleTabChange)

  // Group matches by league
  const groupedMatches = matches.reduce((acc, match) => {
    if (!acc[match.league]) {
      acc[match.league] = [];
    }
    acc[match.league].push(match);
    return acc;
  }, {} as Record<string, Match[]>);

  // Get unique leagues for the filter
  const leagues = ['All', ...Object.keys(groupedMatches).sort()];

  // Filter grouped matches based on selection
  const filteredGroupedMatches = selectedLeague === 'All'
    ? groupedMatches
    : { [selectedLeague]: groupedMatches[selectedLeague] };

  return (
    <div className="dashboard">
      <div className="controls">
        <div className="league-filter">
            <label htmlFor="league-select">League:</label>
            <select
                id="league-select"
                value={selectedLeague}
                onChange={(e) => setSelectedLeague(e.target.value)}
            >
                {leagues.map(league => (
                    <option key={league} value={league}>{league}</option>
                ))}
            </select>
        </div>
      </div>

      {loading ? (
        <div className="loading">
          <div className="spinner"></div>
          Loading matches...
        </div>
      ) : (
        <div className="matches-container">
            {/* Status Message */}
            {status === 'processing' && (
                <div className="status-message processing">
                    <div className="spinner"></div>
                    {message || "Predictions are being generated. Please wait..."}
                </div>
            )}

            {status === 'no_matches' && (
                <div className="no-matches">
                    {message || "No matches scheduled for this date."}
                </div>
            )}

            {status === 'no_data' && (
                  <div className="no-matches">
                     No data available for this date.
                 </div>
            )}

            {Object.keys(filteredGroupedMatches).length === 0 && status !== 'processing' && status !== 'no_matches' && status !== 'no_data' ? (
                  <div className="no-matches">No matches found.</div>
            ) : (
                Object.entries(filteredGroupedMatches).map(([league, leagueMatches]) => (
                    leagueMatches && (
                        <div key={league} className="league-group">
                            <h2 className="league-title">{league}</h2>
                            <div className="matches-grid">
                                {leagueMatches.map((match, index) => (
                                    <MatchCard key={index} match={match} />
                                ))}
                            </div>
                        </div>
                    )
                ))
            )}
        </div>
      )}
    </div>
  );
};

export default Dashboard;
