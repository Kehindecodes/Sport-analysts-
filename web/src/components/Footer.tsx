import React from 'react';
import './Footer.css';

const Footer: React.FC = () => {
  return (
    <footer className="footer">
      <div className="footer-container">
        <span className="footer-text">PredictPro © 2026</span>
        <span className="footer-separator">•</span>
        <span className="footer-text muted">AI-powered predictions for sports analytics</span>
      </div>
    </footer>
  );
};

export default Footer;