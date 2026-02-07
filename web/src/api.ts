import axios from "axios";

const API_URL = import.meta.env.VITE_API_URL || "/api";

export interface PredictionRequest {
  player: string;
  team: string;
  opponent: string;
  date: string;
  is_home: number;
  league?: string;
}

export interface PredictionResponse {
  player: string;
  predicted_shots: number;
  lower_bound: number;
  upper_bound: number;
  prob_0: number;
  prob_over_2_5: number;
  prob_over_3_5: number;
  prob_over_4_5: number;
}

export const predictShots = async (
  data: PredictionRequest,
): Promise<PredictionResponse> => {
  const response = await axios.post<PredictionResponse>(
    `${API_URL}/predict`,
    data,
  );
  return response.data;
};

export interface PassPredictionResponse {
  player: string;
  predicted_passes: number;
  lower_bound: number;
  upper_bound: number;
  prob_over_30: number;
  prob_over_50: number;
  prob_over_70: number;
}

export const predictPasses = async (
  data: PredictionRequest,
): Promise<PassPredictionResponse> => {
  const response = await axios.post<PassPredictionResponse>(
    `${API_URL}/predict_passes`,
    data,
  );
  return response.data;
};

export interface TeamsResponse {
  teams: string[];
}

export const getTeams = async (league?: string): Promise<string[]> => {
  const response = await axios.get<TeamsResponse>(`${API_URL}/teams`, {
    params: { league },
  });
  return response.data.teams;
};

export interface PlayerTeamResponse {
  team: string;
}

export const getPlayerTeam = async (player: string): Promise<string | null> => {
  try {
    const response = await axios.get<PlayerTeamResponse>(
      `${API_URL}/player_team`,
      {
        params: { player },
      },
    );
    return response.data.team;
  } catch (error) {
    return null;
  }
};
export interface BTTSPredictionResponse {
  home_team: string;
  away_team: string;
  btts_prob: number;
  btts_yes: boolean;
}

export const predictBTTS = async (
  data: PredictionRequest,
): Promise<BTTSPredictionResponse> => {
  const response = await axios.post<BTTSPredictionResponse>(
    `${API_URL}/predict_btts`,
    data,
  );
  return response.data;
};
export interface GoalsPredictionResponse {
  predicted_goals: number;
  home_xg: number;
  away_xg: number;
  prob_over_2_5: number;
  prob_over_3_5: number;
  lower_bound: number;
  upper_bound: number;
}

export const predictGoals = async (
  data: PredictionRequest,
): Promise<GoalsPredictionResponse> => {
  const response = await axios.post<GoalsPredictionResponse>(
    `${API_URL}/predict_goals`,
    data,
  );
  return response.data;
};

export interface CornersPredictionResponse {
  predicted_corners: number;
  prob_over_5_5: number;
  prob_over_8_5: number;
  prob_over_9_5: number;
  prob_over_10_5: number;
  lower_bound: number;
  upper_bound: number;
}

export const predictCorners = async (
  data: PredictionRequest,
): Promise<CornersPredictionResponse> => {
  const response = await axios.post<CornersPredictionResponse>(
    `${API_URL}/predict_corners`,
    data,
  );
  return response.data;
};

export interface MatchOutcomePredictionResponse {
  home_win: number;
  draw: number;
  away_win: number;
  odds?: Record<string, number>;
  value_bets?: Array<{
    market: string;
    selection: string;
    odds: number;
    edge: number;
    model_prob: number;
  }>;
}

export interface AsianHandicapPredictionResponse {
  predicted_margin: number;
  handicap_line: number;
  edge: number;
  recommendation: string;
  confidence: number;
}

export interface MatchPredictions {
  match_outcome: MatchOutcomePredictionResponse;
  btts: BTTSPredictionResponse;
  goals: GoalsPredictionResponse;
  corners_home: CornersPredictionResponse;
  corners_away: CornersPredictionResponse;
  asian_handicap?: AsianHandicapPredictionResponse;
}

export interface Match {
  home_team: string;
  away_team: string;
  league: string;
  home_score: number | null;
  away_score: number | null;
  predictions: MatchPredictions;
}

export interface MatchesResponse {
  matches: Match[];
  source: string;
  status?: string;
  message?: string;
}

export const getMatches = async (date: string): Promise<MatchesResponse> => {
  const response = await axios.get<MatchesResponse>(`${API_URL}/matches`, {
    params: { date },
  });
  return response.data;
};

export const updateResults = async (date: string): Promise<any> => {
  const response = await axios.post(`${API_URL}/update-results`, null, {
    params: { date },
  });
  return response.data;
};

// NBA API Types and Functions
export interface NBAMatchRequest {
  home_team: string;
  away_team: string;
  date: string;
  home_pace?: number;
  away_pace?: number;
  home_off_rtg?: number;
  away_off_rtg?: number;
  home_def_rtg?: number;
  away_def_rtg?: number;
  home_tov?: number;
  away_tov?: number;
  home_reb?: number;
  away_reb?: number;
  home_rest?: number;
  away_rest?: number;
}

export interface NBASpreadPrediction {
  home_team: string;
  away_team: string;
  predicted_margin: number;
  home_stats: any;
  away_stats: any;
  differentials: any;
  vegas_spread?: number;
  edge?: number;
  recommendation?: string;
  projected_total?: number;
  total_recommendation?: string;
  vegas_totals_line?: number;
  totals_edge?: number;
  totals_details?: {
    pace_proj?: number;
    eff_proj?: number;
    fatigue?: number;
    recent_combined?: number;
  };
}

export interface NBAMatch {
  home_team: string;
  away_team: string;
  date: string;
  time?: string;
  prediction?: NBASpreadPrediction;
}

export interface NBAMatchesResponse {
  matches: NBAMatch[];
  status: string;
  message?: string;
}

export const predictNBASpread = async (
  data: NBAMatchRequest,
): Promise<NBASpreadPrediction> => {
  const response = await axios.post<NBASpreadPrediction>(
    `${API_URL}/nba/predict`,
    data,
  );
  return response.data;
};

export const getNBAMatches = async (
  date: string,
): Promise<NBAMatchesResponse> => {
  const response = await axios.get<NBAMatchesResponse>(
    `${API_URL}/nba/matches`,
    {
      params: { date },
    },
  );
  return response.data;
};

// Correct Score (Dixon-Coles) API Types and Functions
export interface CorrectScoreRequest {
  home_team: string;
  away_team: string;
  home_xg: number;
  away_xg: number;
  league?: string;
}

export interface CorrectScoreResponse {
  home_team: string;
  away_team: string;
  top_scorelines: [string, number][];
  btts_prob: number;
  over_25_prob: number;
  under_25_prob: number;
  expected_goals: number;
  home_win_prob: number;
  draw_prob: number;
  away_win_prob: number;
}

export const predictCorrectScore = async (
  data: CorrectScoreRequest,
): Promise<CorrectScoreResponse> => {
  const response = await axios.post<CorrectScoreResponse>(
    `${API_URL}/predict/correct-score`,
    data,
  );
  return response.data;
};
