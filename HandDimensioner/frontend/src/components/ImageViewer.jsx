import React from 'react';
import './ImageViewer.css';

const ImageViewer = ({ imageUrl, visualizationImage, alt = 'Uploaded hand image' }) => {
  // Use visualization image if available, otherwise use original
  const displayImage = visualizationImage 
    ? `data:image/jpeg;base64,${visualizationImage}`
    : imageUrl;

  if (!displayImage) {
    return null;
  }

  return (
    <div className="image-viewer">
      <img src={displayImage} alt={alt} className="uploaded-image" />
      {visualizationImage && (
        <div className="visualization-label">
          📍 Detected landmarks and paper edges
        </div>
      )}
    </div>
  );
};

export default ImageViewer;

