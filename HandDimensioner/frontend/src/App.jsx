import React, { useState, useCallback } from 'react';
import ImageUpload from './components/ImageUpload';
import ImageViewer from './components/ImageViewer';
import HandOrientationSelector from './components/HandOrientationSelector';
import ResultsDisplay from './components/ResultsDisplay';
import LoadingSpinner from './components/LoadingSpinner';
import DebugViewer from './components/DebugViewer';
import { analyzeHandImage } from './services/api';
import { exportMeasurementsJSON, createExportData } from './utils/measurements';
import './App.css';

function App() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [imagePreview, setImagePreview] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [analysisResult, setAnalysisResult] = useState(null);
  const [handOrientation, setHandOrientation] = useState(null);

  const handleImageSelect = useCallback(async (file) => {
    setSelectedFile(file);
    setError(null);
    setAnalysisResult(null);
    setHandOrientation(null);
    
    // Create preview URL
    const reader = new FileReader();
    reader.onloadend = () => {
      setImagePreview(reader.result);
    };
    reader.readAsDataURL(file);
    
    // Auto-analyze when image is uploaded
    setLoading(true);
    setError(null);
    setAnalysisResult(null);

    try {
      const result = await analyzeHandImage(file);
      
      // Always set the result, even on error, to show debug images
      setAnalysisResult(result);
      if (result.success) {
        setHandOrientation(result.measurements?.hand_orientation || null);
      } else {
        setError(result.error || 'Analysis failed');
      }
    } catch (err) {
      setError(err.message || 'An error occurred during analysis');
    } finally {
      setLoading(false);
    }
  }, []);

  const handleAnalyze = useCallback(async () => {
    if (!selectedFile) {
      setError('Please select an image first');
      return;
    }

    setLoading(true);
    setError(null);
    setAnalysisResult(null);

    try {
      const result = await analyzeHandImage(selectedFile);
      
      // Always set the result, even on error, to show debug images
      setAnalysisResult(result);
      if (result.success) {
        setHandOrientation(result.measurements?.hand_orientation || null);
      } else {
        setError(result.error || 'Analysis failed');
      }
    } catch (err) {
      setError(err.message || 'An error occurred during analysis');
    } finally {
      setLoading(false);
    }
  }, [selectedFile]);

  const handleOrientationChange = useCallback((orientation) => {
    setHandOrientation(orientation);
    // Update the analysis result if it exists
    if (analysisResult?.measurements) {
      setAnalysisResult({
        ...analysisResult,
        measurements: {
          ...analysisResult.measurements,
          hand_orientation: orientation,
        },
      });
    }
  }, [analysisResult]);

  const handleExport = useCallback(() => {
    if (analysisResult) {
      const exportData = createExportData(analysisResult);
      exportMeasurementsJSON(exportData);
    }
  }, [analysisResult]);

  return (
    <div className="app">
      <div className="app-container">
        <header className="app-header">
          <h1>🖐️ Hand Dimensioner</h1>
          <p className="subtitle">
            Upload a photo of your hand on A4 paper to get precise measurements
          </p>
        </header>

        <div className="app-content">
          <div className="upload-section">
            <ImageUpload
              onImageSelect={handleImageSelect}
              disabled={loading}
            />
            
            {imagePreview && (
              <>
                <ImageViewer 
                  imageUrl={imagePreview} 
                  visualizationImage={analysisResult?.visualization_image}
                />
                {loading && (
                  <LoadingSpinner message="Analyzing hand image..." />
                )}
              </>
            )}
          </div>

          {error && (
            <div className="error-message">
              ⚠️ {error}
            </div>
          )}

          {/* Always show debug images if available */}
          {analysisResult?.debug_images && (
            <DebugViewer debugImages={analysisResult.debug_images} />
          )}

          {analysisResult && analysisResult.success && (
            <>
              <HandOrientationSelector
                detectedOrientation={analysisResult.measurements?.hand_orientation}
                selectedOrientation={handOrientation}
                onOrientationChange={handleOrientationChange}
              />
              <ResultsDisplay
                measurements={analysisResult.measurements}
                onExport={handleExport}
              />
            </>
          )}
        </div>

        <footer className="app-footer">
          <div className="instructions">
            <h3>📋 Instructions</h3>
            <ul>
              <li>Place your hand flat on an A4 sheet of paper</li>
              <li>Ensure good lighting and take photo straight from above</li>
              <li>Make sure the entire paper is visible in the frame</li>
              <li>Keep your hand relaxed with fingers slightly spread</li>
              <li>Optional: Print an ArUco marker in the corner for better accuracy</li>
            </ul>
          </div>
        </footer>
      </div>
    </div>
  );
}

export default App;

