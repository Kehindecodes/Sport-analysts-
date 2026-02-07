import React, { createContext, useContext, useState, useCallback } from 'react';
import axios from 'axios';
import type { Match } from '../components/MatchCard';

interface MatchesResponse {
  matches: Match[];
}

interface MatchContextType {
  getMatchesForDate: (date: string) => Promise<Match[]>;
  loading: boolean;
}

const MatchContext = createContext<MatchContextType | undefined>(undefined);

const API_URL = import.meta.env.VITE_API_URL || "/api";

export const MatchProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [cache, setCache] = useState<Record<string, Match[]>>({});
  const [loading, setLoading] = useState(false);

  const getMatchesForDate = useCallback(async (date: string) => {
    // Check cache first
    if (cache[date]) {
      // console.log(`[MatchContext] Returning cached matches for ${date}`);
      return cache[date];
    }

    setLoading(true);
    try {
      // console.log(`[MatchContext] Fetching matches for ${date}`);
      const response = await axios.get<MatchesResponse>(`${API_URL}/matches`, { params: { date } });
      const data = response.data.matches;

      setCache(prev => ({ ...prev, [date]: data }));
      return data;
    } catch (error) {
        console.error("Error fetching matches:", error);
        throw error;
    } finally {
      setLoading(false);
    }
  }, [cache]);

  return (
    <MatchContext.Provider value={{ getMatchesForDate, loading }}>
      {children}
    </MatchContext.Provider>
  );
};

export const useMatchContext = () => {
  const context = useContext(MatchContext);
  if (!context) throw new Error('useMatchContext must be used within MatchProvider');
  return context;
};
