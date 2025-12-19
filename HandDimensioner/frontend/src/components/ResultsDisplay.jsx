import React from 'react';
import { formatMeasurement } from '../utils/measurements';
import './ResultsDisplay.css';

const ResultsDisplay = ({ measurements, onExport }) => {
  if (!measurements) {
    return null;
  }

  return (
    <div className="results-display">
      <div className="results-header">
        <h2>Hand Measurements</h2>
        <button className="export-btn" onClick={onExport}>
          📥 Export JSON
        </button>
      </div>

      <div className="results-content">
        <div className="measurement-section">
          <h3>Index Finger</h3>
          <div className="measurement-item">
            <span className="measurement-label">Length (MCP to Tip):</span>
            <span className="measurement-value">
              {formatMeasurement(measurements.index_finger_length_mm)}
            </span>
          </div>
        </div>

        <div className="measurement-section">
          <h3>Middle Finger</h3>
          <div className="measurement-item">
            <span className="measurement-label">Length (MCP to Tip):</span>
            <span className="measurement-value">
              {formatMeasurement(measurements.middle_finger_length_mm)}
            </span>
          </div>
        </div>

        <div className="measurement-section">
          <h3>Thumb</h3>
          <div className="measurement-item">
            <span className="measurement-label">Length (MCP to Tip):</span>
            <span className="measurement-value">
              {formatMeasurement(measurements.thumb_length_mm)}
            </span>
          </div>
        </div>

        <div className="measurement-section">
          <h3>Palm</h3>
          <div className="measurement-item">
            <span className="measurement-label">Width (Index to Pinky MCP):</span>
            <span className="measurement-value">
              {formatMeasurement(measurements.palm_width_mm)}
            </span>
          </div>
        </div>
      </div>
    </div>
  );
};

export default ResultsDisplay;

