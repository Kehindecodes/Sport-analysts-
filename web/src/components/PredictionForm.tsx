import React, { useState, useEffect } from 'react';
import type { PredictionRequest } from '../api';
import { getTeams } from '../api';

interface PredictionFormProps {
    onSubmit: (data: PredictionRequest) => void;
    isLoading: boolean;
}

const PredictionForm: React.FC<PredictionFormProps> = ({ onSubmit, isLoading }) => {
    const [player, setPlayer] = useState('');
    const [team, setTeam] = useState('');
    const [opponent, setOpponent] = useState('');
    const [date, setDate] = useState('');
    const [isHome, setIsHome] = useState(1);
    const [teams, setTeams] = useState<string[]>([]);

    useEffect(() => {
        const fetchTeams = async () => {
            try {
                const teamList = await getTeams();
                setTeams(teamList);
                if (teamList.length > 0) {
                    setTeam(teamList[0]);
                    // Set opponent to second team if available, else first (but logic will handle equality)
                    setOpponent(teamList.length > 1 ? teamList[1] : teamList[0]);
                }
            } catch (error) {
                console.error("Failed to fetch teams:", error);
            }
        };
        fetchTeams();
    }, []);

    const handleSubmit = (e: React.FormEvent) => {
        e.preventDefault();
        onSubmit({ player, team, opponent, date, is_home: isHome });
    };

    return (
        <form onSubmit={handleSubmit} className="prediction-form">
            <div className="form-group">
                <label>Player Name:</label>
                <input
                    type="text"
                    value={player}
                    onChange={(e) => setPlayer(e.target.value)}
                    required
                    placeholder="e.g. Erling Haaland"
                />
            </div>
            <div className="form-group">
                <label>Team:</label>
                <select
                    value={team}
                    onChange={(e) => setTeam(e.target.value)}
                    required
                >
                    <option value="" disabled>Select Team</option>
                    {teams.map(t => (
                        <option key={t} value={t}>{t}</option>
                    ))}
                </select>
            </div>
            <div className="form-group">
                <label>Opponent:</label>
                <select
                    value={opponent}
                    onChange={(e) => setOpponent(e.target.value)}
                    required
                >
                    <option value="" disabled>Select Opponent</option>
                    {teams.filter(t => t !== team).map(t => (
                        <option key={t} value={t}>{t}</option>
                    ))}
                </select>
            </div>
            <div className="form-group">
                <label>Date:</label>
                <input
                    type="date"
                    value={date}
                    onChange={(e) => setDate(e.target.value)}
                    required
                />
            </div>
            <div className="form-group">
                <label>Venue:</label>
                <select value={isHome} onChange={(e) => setIsHome(Number(e.target.value))}>
                    <option value={1}>Home</option>
                    <option value={0}>Away</option>
                </select>
            </div>
            <button type="submit" disabled={isLoading}>
                {isLoading ? 'Predicting...' : 'Predict Shots'}
            </button>
        </form>
    );
};

export default PredictionForm;
