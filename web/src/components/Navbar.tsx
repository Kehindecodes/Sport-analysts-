import React from 'react';
import './Navbar.css';

type Sport = 'football' | 'nba';

interface NavbarProps {
  selectedSport: Sport;
  onSportChange: (sport: Sport) => void;
}

const Navbar: React.FC<NavbarProps> = ({ selectedSport, onSportChange }) => {
  return (
    <nav className="navbar">
      <div className="navbar-container">
        <div className="navbar-brand">
          <span className="brand-icon">⚽</span>
          <span className="brand-text">PredictPro</span>
        </div>

        <div className="sport-tabs">
          <button
            className={`sport-tab ${selectedSport === 'football' ? 'active' : ''}`}
            onClick={() => onSportChange('football')}
          >
            Football
          </button>
          <button
            className={`sport-tab ${selectedSport === 'nba' ? 'active' : ''}`}
            onClick={() => onSportChange('nba')}
          >
            NBA
          </button>
        </div>
      </div>
    </nav>
  );
};

export default Navbar;