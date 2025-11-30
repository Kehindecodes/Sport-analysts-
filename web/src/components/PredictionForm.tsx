import React, { useState, useEffect } from 'react';
import type { PredictionRequest } from '../api';
import { getTeams, getPlayerTeam } from '../api';

interface PredictionFormProps {
    onSubmit: (data: PredictionRequest) => void;
    isLoading: boolean;
    type: 'shots' | 'passes' | 'btts' | 'goals' | 'corners';
}

const PredictionForm: React.FC<PredictionFormProps> = ({ onSubmit, isLoading, type }) => {
    const [player, setPlayer] = useState('');
    const [team, setTeam] = useState('');
    const [opponent, setOpponent] = useState('');
    const [date, setDate] = useState('');
    const [isHome, setIsHome] = useState(1);
    const [league, setLeague] = useState('ENG_Premier_League');
    const [teams, setTeams] = useState<string[]>([]);
    const [isSearchingTeam, setIsSearchingTeam] = useState(false);

    const leagues = [
        { name: "Premier League", value: "ENG_Premier_League" },
        { name: "La Liga", value: "ESP_La_Liga" },
        { name: "Serie A", value: "ITA_Serie_A" },
        { name: "Bundesliga", value: "GER_Bundesliga" },
        { name: "Ligue 1", value: "FRA_Ligue_1" }
    ];

    useEffect(() => {
        const fetchTeams = async () => {
            try {
                const teamList = await getTeams(league);
                setTeams(teamList);
                if (teamList.length > 0) {
                    setTeam(teamList[0]);
                    setOpponent(teamList.length > 1 ? teamList[1] : teamList[0]);
                } else {
                    setTeam('');
                    setOpponent('');
                }
            } catch (error) {
                console.error("Failed to fetch teams:", error);
            }
        };
        fetchTeams();
    }, [league]);

    const handlePlayerBlur = async () => {
        if (player.trim().length > 2) {
            setIsSearchingTeam(true);
            const foundTeam = await getPlayerTeam(player);
            if (foundTeam) {
                setTeam(foundTeam);
                if (opponent === foundTeam && teams.length > 1) {
                    const newOpponent = teams.find(t => t !== foundTeam);
                    if (newOpponent) setOpponent(newOpponent);
                }
            }
            setIsSearchingTeam(false);
        }
    };

    const handleSubmit = (e: React.FormEvent) => {
        e.preventDefault();
        const playerToSend = (type === 'btts' || type === 'goals' || type === 'corners') ? 'Match' : player;
        onSubmit({ player: playerToSend, team, opponent, date, is_home: isHome, league });
    };

    return (
        <form onSubmit={handleSubmit} className="prediction-form">
            <div className="form-group">
                <label>League:</label>
                <select
                    value={league}
                    onChange={(e) => setLeague(e.target.value)}
                    required
                >
                    {leagues.map(l => (
                        <option key={l.value} value={l.value}>{l.name}</option>
                    ))}
                </select>
            </div>

            {(type !== 'btts' && type !== 'goals' && type !== 'corners') && (
            <div className="form-group">
                <label>Player Name:</label>
                <div className="input-wrapper" style={{ position: 'relative' }}>
                    <input
                        type="text"
                        value={player}
                        onChange={(e) => setPlayer(e.target.value)}
                        onBlur={handlePlayerBlur}
                        required
                        placeholder="e.g. Erling Haaland"
                        style={{ width: '100%', boxSizing: 'border-box' }}
                    />
                    {isSearchingTeam && (
                        <span style={{ position: 'absolute', right: '10px', top: '50%', transform: 'translateY(-50%)', fontSize: '0.8rem', color: '#7f8c8d' }}>
                            Finding team...
                        </span>
                    )}
                </div>
            </div>
            )}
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
                {isLoading ? 'Predicting...' : `Predict ${type === 'shots' ? 'Shots' : type === 'passes' ? 'Passes' : type === 'btts' ? 'BTTS' : type === 'goals' ? 'Goals' : 'Corners'}`}
            </button>
        </form>
    );
};

export default PredictionForm;
