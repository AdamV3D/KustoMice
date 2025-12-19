import React from 'react';
import './HandOrientationSelector.css';

const HandOrientationSelector = ({ detectedOrientation, selectedOrientation, onOrientationChange }) => {
  const capitalize = (str) => str.charAt(0).toUpperCase() + str.slice(1).toLowerCase();

  return (
    <div className="orientation-selector">
      <label className="orientation-label">Hand Orientation:</label>
      <div className="orientation-buttons">
        <button
          className={`orientation-btn ${selectedOrientation === 'left' ? 'active' : ''}`}
          onClick={() => onOrientationChange('left')}
        >
          Left Hand
        </button>
        <button
          className={`orientation-btn ${selectedOrientation === 'right' ? 'active' : ''}`}
          onClick={() => onOrientationChange('right')}
        >
          Right Hand
        </button>
      </div>
      {detectedOrientation && (
        <div className="detected-hint">
          Detected: <strong>{capitalize(detectedOrientation)} Hand</strong>
        </div>
      )}
    </div>
  );
};

export default HandOrientationSelector;



