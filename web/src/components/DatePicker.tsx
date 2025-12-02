import React from 'react';
import './DatePicker.css';

interface DatePickerProps {
  selectedDate: string;
  onChange: (date: string) => void;
  minDate?: string;
  maxDate?: string;
}

const DatePicker: React.FC<DatePickerProps> = ({ selectedDate, onChange, minDate, maxDate }) => {
  return (
    <div className="date-picker">
      <label htmlFor="match-date">Select Date:</label>
      <input
        type="date"
        id="match-date"
        value={selectedDate}
        onChange={(e) => onChange(e.target.value)}
        min={minDate}
        max={maxDate}
      />
    </div>
  );
};

export default DatePicker;
