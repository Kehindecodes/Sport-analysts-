import React from 'react';
import './DateSelector.css';

interface DateSelectorProps {
  selectedDate: string;
  onDateChange: (date: string) => void;
}

const DateSelector: React.FC<DateSelectorProps> = ({ selectedDate, onDateChange }) => {
  const today = new Date();
  const yesterday = new Date(today);
  yesterday.setDate(today.getDate() - 1);
  const tomorrow = new Date(today);
  tomorrow.setDate(today.getDate() + 1);

  const formatDate = (date: Date) => date.toISOString().split('T')[0];

  const handleQuickSelect = (date: Date) => {
    onDateChange(formatDate(date));
  };

  const handleCustomDateChange = (event: React.ChangeEvent<HTMLInputElement>) => {
    onDateChange(event.target.value);
  };

  return (
    <div className="date-selector">
      <div className="date-selector-container">
        <h3 className="date-selector-title">Select Date</h3>
        <div className="date-buttons">
          <button
            className={`date-btn ${selectedDate === formatDate(yesterday) ? 'active' : ''}`}
            onClick={() => handleQuickSelect(yesterday)}
          >
            Yesterday
          </button>
          <button
            className={`date-btn ${selectedDate === formatDate(today) ? 'active' : ''}`}
            onClick={() => handleQuickSelect(today)}
          >
            Today
          </button>
          <button
            className={`date-btn ${selectedDate === formatDate(tomorrow) ? 'active' : ''}`}
            onClick={() => handleQuickSelect(tomorrow)}
          >
            Tomorrow
          </button>
        </div>
        <div className="custom-date">
          <label htmlFor="custom-date-input">Custom Date:</label>
          <input
            id="custom-date-input"
            type="date"
            value={selectedDate}
            onChange={handleCustomDateChange}
            max={formatDate(new Date(today.getTime() + 30 * 24 * 60 * 60 * 1000))} // 30 days from today
            min={formatDate(new Date(today.getTime() - 365 * 24 * 60 * 60 * 1000))} // 1 year ago
          />
        </div>
      </div>
    </div>
  );
};

export default DateSelector;