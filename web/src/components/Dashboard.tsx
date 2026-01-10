import React, { useState, useEffect } from 'react';
import { getMatches } from '../api';
import type { Match } from '../api';
import MatchCard from './MatchCard';
import DatePicker from './DatePicker';
import PlayerPredictions from './PlayerPredictions';
import './Dashboard.css';

const Dashboard: React.FC = () => {
  const [matches, setMatches] = useState<Match[]>([]);
  const [date, setDate] = useState<string>(new Date().toISOString().split('T')[0]);
  const [loading, setLoading] = useState<boolean>(false);
  const [status, setStatus] = useState<string>('');
  const [message, setMessage] = useState<string>('');
  const [activeTab, setActiveTab] = useState<'upcoming' | 'history' | 'player'>('upcoming');

  useEffect(() => {
    fetchMatches();
  }, [date]);

  const fetchMatches = async () => {
    setLoading(true);
    try {
      console.log("Fetching matches for date:", date);
      const data = await getMatches(date);
      console.log("Matches data:", data);
      setMatches(data.matches);
      setStatus(data.status || '');
      setMessage(data.message || '');
    } catch (error) {
      console.error("Error fetching matches:", error);
    } finally {
      setLoading(false);
    }
  };

  const handleDateChange = (newDate: string) => {
    setDate(newDate);
  };

  const handleTabChange = (tab: 'upcoming' | 'history' | 'player') => {
    setActiveTab(tab);
    // Reset date based on tab? Or keep current logic.
    // For now, let's default to today for upcoming, and yesterday for history if switching
    if (tab === 'upcoming') {
        setDate(new Date().toISOString().split('T')[0]);
    } else if (tab === 'history') {
        const yesterday = new Date();
        yesterday.setDate(yesterday.getDate() - 1);
        setDate(yesterday.toISOString().split('T')[0]);
    }
    // For player tab, we don't need to change date
  };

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
      <div className="tabs">
        <button
            className={activeTab === 'upcoming' ? 'active' : ''}
            onClick={() => handleTabChange('upcoming')}
        >
            Upcoming / Today
        </button>
        <button
            className={activeTab === 'history' ? 'active' : ''}
            onClick={() => handleTabChange('history')}
        >
            History / Results
        </button>
        <button
            className={activeTab === 'player' ? 'active' : ''}
            onClick={() => handleTabChange('player')}
        >
            Player Predictions
        </button>
      </div>

      {activeTab === 'player' ? (
        <PlayerPredictions />
      ) : (
        <>
          <div className="controls">
        <DatePicker
            selectedDate={date}
            onChange={handleDateChange}
            maxDate={activeTab === 'history' ? new Date().toISOString().split('T')[0] : undefined}
            minDate={activeTab === 'upcoming' ? new Date().toISOString().split('T')[0] : undefined}
        />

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
        </>
      )}
    </div>
  );
};

export default Dashboard;
