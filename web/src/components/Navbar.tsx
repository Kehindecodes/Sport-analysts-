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
        <div className="navbar-logo">
          <span className="logo-icon">⚽🏀</span>
          <span className="logo-text">Sports Predictor</span>
        </div>

        <div className="navbar-links">
          <button
            className={`nav-link ${selectedSport === 'football' ? 'active' : ''}`}
            onClick={() => onSportChange('football')}
          >
            <span>⚽</span> Football
          </button>
          <button
            className={`nav-link ${selectedSport === 'nba' ? 'active' : ''}`}
            onClick={() => onSportChange('nba')}
          >
            <span>🏀</span> NBA
          </button>
        </div>
      </div>
    </nav>
  );
};

export default Navbar;