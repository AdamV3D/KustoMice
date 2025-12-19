import React, { useState } from 'react';
import './DebugViewer.css';

function DebugViewer({ debugImages }) {
  const [selectedStage, setSelectedStage] = useState(null);

  if (!debugImages || Object.keys(debugImages).length === 0) {
    return null;
  }

  const stages = [
    { key: 'original', label: '1. Original Image', description: 'The uploaded image' },
    { key: 'grayscale', label: '2. Grayscale', description: 'Converted to grayscale' },
    { key: 'blurred', label: '3. Blurred', description: 'Gaussian blur applied' },
    { key: 'edges', label: '4. Edge Detection', description: 'Canny edge detection result' },
    { key: 'white_mask', label: '4b. White Mask', description: 'Pixels likely to be white paper (used to bias candidate selection)' },
    { key: 'paper_mask', label: '4c. Paper Mask', description: 'Largest connected white region (intended to isolate the paper and suppress reflections/background)' },
    { key: 'all_contours', label: '5. All Contours', description: 'All detected contours' },
    { key: 'valid_contours', label: '6. Valid Contours', description: 'Filtered 4-point contours' },
    { key: 'detected_paper', label: '7. Detected Paper', description: 'Final detected paper (if found)' },
    { key: 'deskewed_a4', label: '8. Deskewed (A4)', description: 'Full image warped so paper becomes a true A4 rectangle (used for hand detection + scaling)' },

    // OpenCV-Document-Scanner (library-style) stages
    { key: 'scanner_gray', label: 'S1. Scanner Gray', description: 'OpenCV-Document-Scanner grayscale + blur' },
    { key: 'scanner_edges', label: 'S2. Scanner Edges', description: 'OpenCV-Document-Scanner Canny edges' },
    { key: 'scanner_white_mask', label: 'S2b. Scanner White Mask', description: 'Pixels likely to be paper (white candidates)' },
    { key: 'scanner_paper_mask', label: 'S2c. Scanner Paper Mask', description: 'Largest connected paper candidate region' },
    { key: 'scanner_contours', label: 'S3. Scanner Contours', description: 'Top edge contours considered by scanner pipeline' },
    { key: 'scanner_candidates', label: 'S4. Scanner Candidates', description: 'Top 3 quads scored by scanner pipeline' },
    { key: 'scanner_detected_quad', label: 'S5. Scanner Chosen Quad', description: 'Chosen paper quad (ordered TL/TR/BR/BL)' },
    { key: 'scanner_warped', label: 'S6. Scanner Warped', description: 'Warped paper-only output from scanner pipeline' },

    // Vendored OpenCV-Document-Scanner fork (third-party)
    { key: 'tp_scanner_detected_quad', label: 'TP1. DocScanner Quad', description: 'Third-party DocScanner detected quad (LSD-based)' },
    { key: 'tp_scanner_warped', label: 'TP2. DocScanner Warped', description: 'Third-party DocScanner warped paper-only output' },
    { key: 'tp_scanner_error', label: 'TP0. DocScanner Error', description: 'If present: third-party scanner failure reason + fallback to legacy pipeline' },
  ];

  const availableStages = stages.filter(stage => debugImages[stage.key]);

  return (
    <div className="debug-viewer">
      <h3>🔍 Debug: Paper Detection Stages</h3>
      <p className="debug-description">
        Click on any stage to see what the detection algorithm sees at that step.
      </p>
      
      <div className="debug-stages">
        {availableStages.map((stage) => (
          <button
            key={stage.key}
            className={`debug-stage-btn ${selectedStage === stage.key ? 'active' : ''}`}
            onClick={() => setSelectedStage(selectedStage === stage.key ? null : stage.key)}
          >
            {stage.label}
          </button>
        ))}
      </div>

      {selectedStage && debugImages[selectedStage] && (
        <div className="debug-image-container">
          <h4>{stages.find(s => s.key === selectedStage)?.label}</h4>
          <p className="debug-description">
            {stages.find(s => s.key === selectedStage)?.description}
          </p>
          <img 
            src={`data:image/jpeg;base64,${debugImages[selectedStage]}`}
            alt={stages.find(s => s.key === selectedStage)?.label}
            className="debug-image"
          />
        </div>
      )}

      {!selectedStage && (
        <div className="debug-grid">
          {availableStages.map((stage) => (
            <div key={stage.key} className="debug-grid-item">
              <h5>{stage.label}</h5>
              <img 
                src={`data:image/jpeg;base64,${debugImages[stage.key]}`}
                alt={stage.label}
                className="debug-thumbnail"
                onClick={() => setSelectedStage(stage.key)}
              />
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

export default DebugViewer;

