import axios from "axios";

const API_URL = "http://localhost:8000";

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

export interface TeamsResponse {
  teams: string[];
}

export const getTeams = async (): Promise<string[]> => {
  const response = await axios.get<TeamsResponse>(`${API_URL}/teams`);
  return response.data.teams;
};
