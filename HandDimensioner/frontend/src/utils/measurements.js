/**
 * Utility functions for formatting and handling measurements
 */

/**
 * Format measurement value with units
 * @param {number} value - Measurement value in mm
 * @returns {string} Formatted string with units
 */
export const formatMeasurement = (value) => {
  return `${value.toFixed(2)} mm`;
};

/**
 * Export measurements as JSON file
 * @param {Object} measurements - Measurement data to export
 * @param {string} filename - Optional filename (default: hand-measurements.json)
 */
export const exportMeasurementsJSON = (measurements, filename = 'hand-measurements.json') => {
  const dataStr = JSON.stringify(measurements, null, 2);
  const dataBlob = new Blob([dataStr], { type: 'application/json' });
  const url = URL.createObjectURL(dataBlob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
};

/**
 * Create export data structure with metadata
 * @param {Object} analysisResponse - Full analysis response from API
 * @returns {Object} Formatted export data
 */
export const createExportData = (analysisResponse) => {
  return {
    timestamp: new Date().toISOString(),
    hand_orientation: analysisResponse.measurements?.hand_orientation || 'unknown',
    paper_detection_method: analysisResponse.paper_detection_method || 'unknown',
    scale_factor_mm_per_pixel: analysisResponse.scale_factor_mm_per_pixel || null,
    measurements: analysisResponse.measurements || null,
  };
};



