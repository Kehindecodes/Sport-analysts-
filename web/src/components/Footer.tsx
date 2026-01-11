import React from 'react';
import './Footer.css';

const Footer: React.FC = () => {
  return (
    <footer className="footer">
      <div className="footer-container">
        <div className="footer-content">
          <div className="footer-logo">
            <span className="logo-icon">⚽🏀</span>
            <span className="logo-text">Sports Predictor</span>
          </div>
          <p className="footer-description">
            Advanced AI-powered predictions for sports matches. Get data-driven insights for football and basketball games.
          </p>
          <div className="footer-links">
            <a href="#" className="footer-link">About</a>
            <a href="#" className="footer-link">Privacy</a>
            <a href="#" className="footer-link">Terms</a>
            <a href="#" className="footer-link">Contact</a>
          </div>
        </div>
        <div className="footer-bottom">
          <p>&copy; 2024 Sports Predictor. All rights reserved.</p>
        </div>
      </div>
    </footer>
  );
};

export default Footer;