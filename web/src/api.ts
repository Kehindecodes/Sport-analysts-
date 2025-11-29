import axios from "axios";

const API_URL = import.meta.env.VITE_API_URL || "http://localhost:8000";

export interface PredictionRequest {
  player: string;
  team: string;
  opponent: string;
  date: string;
  is_home: number;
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
  data: PredictionRequest
): Promise<PredictionResponse> => {
  const response = await axios.post<PredictionResponse>(
    `${API_URL}/predict`,
    data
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
  data: PredictionRequest
): Promise<PassPredictionResponse> => {
  const response = await axios.post<PassPredictionResponse>(
    `${API_URL}/predict_passes`,
    data
  );
  return response.data;
};

export interface TeamsResponse {
  teams: string[];
}

export const getTeams = async (): Promise<string[]> => {
  const response = await axios.get<TeamsResponse>(`${API_URL}/teams`);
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
      }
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
  data: PredictionRequest
): Promise<BTTSPredictionResponse> => {
  const response = await axios.post<BTTSPredictionResponse>(
    `${API_URL}/predict_btts`,
    data
  );
  return response.data;
};
export interface GoalsPredictionResponse {
  predicted_goals: number;
  prob_over_2_5: number;
  prob_over_3_5: number;
  lower_bound: number;
  upper_bound: number;
}

export const predictGoals = async (
  data: PredictionRequest
): Promise<GoalsPredictionResponse> => {
  const response = await axios.post<GoalsPredictionResponse>(
    `${API_URL}/predict_goals`,
    data
  );
  return response.data;
};
