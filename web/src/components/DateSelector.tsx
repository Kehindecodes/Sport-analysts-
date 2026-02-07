import React from 'react';
import './DateSelector.css';

interface DateSelectorProps {
  selectedDate: string;
  onDateChange: (date: string) => void;
}

const DateSelector: React.FC<DateSelectorProps> = ({ selectedDate, onDateChange }) => {
  const today = new Date();

  // Generate 7 days: 3 before, today, 3 after
  const dates = [];
  for (let i = -3; i <= 3; i++) {
    const date = new Date(today);
    date.setDate(today.getDate() + i);
    dates.push(date);
  }

  const formatDateKey = (date: Date) => date.toISOString().split('T')[0];

  const formatDayName = (date: Date) => {
    const dayDiff = Math.round((date.getTime() - today.getTime()) / (1000 * 60 * 60 * 24));
    if (dayDiff === 0) return 'Today';
    if (dayDiff === -1) return 'Yesterday';
    if (dayDiff === 1) return 'Tomorrow';
    return date.toLocaleDateString('en-US', { weekday: 'short' });
  };

  const formatDayNumber = (date: Date) => {
    return date.getDate();
  };

  const formatMonth = (date: Date) => {
    return date.toLocaleDateString('en-US', { month: 'short' });
  };

  return (
    <div className="date-selector">
      <div className="date-bar">
        {dates.map((date) => {
          const key = formatDateKey(date);
          const isSelected = selectedDate === key;
          const isToday = formatDateKey(today) === key;

          return (
            <button
              key={key}
              className={`date-item ${isSelected ? 'active' : ''} ${isToday ? 'today' : ''}`}
              onClick={() => onDateChange(key)}
            >
              <span className="date-day">{formatDayName(date)}</span>
              <span className="date-number">{formatDayNumber(date)}</span>
              <span className="date-month">{formatMonth(date)}</span>
            </button>
          );
        })}
      </div>
    </div>
  );
};

export default DateSelector;