import React, { useState, useEffect, useCallback } from 'react';
import MatchCard from './MatchCard';
import type { Match } from './MatchCard';
import { useMatchContext } from '../context/MatchContext';
import './Dashboard.css';

interface DashboardProps {
  selectedDate: string;
}

const Dashboard: React.FC<DashboardProps> = ({ selectedDate }) => {
  const { getMatchesForDate, loading } = useMatchContext();
  const [matches, setMatches] = useState<Match[]>([]);
  const [selectedLeague, setSelectedLeague] = useState<string>('All');

  const fetchMatches = useCallback(async () => {
    try {
      const data = await getMatchesForDate(selectedDate);
      setMatches(data);
    } catch (error) {
      console.error("Error fetching matches:", error);
    }
  }, [selectedDate, getMatchesForDate]);

  useEffect(() => {
    fetchMatches();
  }, [fetchMatches]);

  // Group matches by league
  const groupedMatches = matches.reduce((acc, match) => {
    if (!acc[match.league]) {
      acc[match.league] = [];
    }
    acc[match.league].push(match);
    return acc;
  }, {} as Record<string, Match[]>);

  const leagues = ['All', ...Object.keys(groupedMatches).sort()];
  const filteredGroupedMatches = selectedLeague === 'All'
    ? groupedMatches
    : { [selectedLeague]: groupedMatches[selectedLeague] };

  const matchCount = Object.values(filteredGroupedMatches).flat().length;

  return (
    <div className="dashboard">
      {/* League Filter Pills */}
      <div className="league-pills">
        {leagues.map(league => (
          <button
            key={league}
            className={`league-pill ${selectedLeague === league ? 'active' : ''}`}
            onClick={() => setSelectedLeague(league)}
          >
            {league === 'All' ? 'All Leagues' : league.replace(/_/g, ' ')}
          </button>
        ))}
      </div>

      {/* Match Count */}
      {!loading && matchCount > 0 && (
        <div className="match-count">
          {matchCount} {matchCount === 1 ? 'match' : 'matches'}
        </div>
      )}

      {/* Loading State */}
      {loading && (
        <div className="loading-state">
          <div className="loader"></div>
          <span>Loading predictions...</span>
        </div>
      )}

      {/* Empty State */}
      {!loading && matchCount === 0 && (
        <div className="empty-state">
          <span className="empty-icon">📋</span>
          <p>No matches scheduled for this date</p>
        </div>
      )}

      {/* Matches */}
      {!loading && matchCount > 0 && (
        <div className="matches-list">
          {Object.entries(filteredGroupedMatches).map(([league, leagueMatches]) => (
            leagueMatches && (
              <div key={league} className="league-section">
                <h2 className="league-header">{league.replace(/_/g, ' ')}</h2>
                <div className="matches-grid">
                  {leagueMatches.map((match, index) => (
                    <MatchCard key={`${match.home_team}-${match.away_team}-${index}`} match={match} />
                  ))}
                </div>
              </div>
            )
          ))}
        </div>
      )}
    </div>
  );
};

export default Dashboard;
