import React, { useCallback } from 'react';
import './ImageUpload.css';

const ImageUpload = ({ onImageSelect, disabled }) => {
  const handleFileChange = useCallback((e) => {
    const file = e.target.files?.[0];
    if (file && file.type.startsWith('image/')) {
      onImageSelect(file);
    }
  }, [onImageSelect]);

  const handleDrop = useCallback((e) => {
    e.preventDefault();
    const file = e.dataTransfer.files?.[0];
    if (file && file.type.startsWith('image/')) {
      onImageSelect(file);
    }
  }, [onImageSelect]);

  const handleDragOver = useCallback((e) => {
    e.preventDefault();
  }, []);

  return (
    <div
      className="image-upload"
      onDrop={handleDrop}
      onDragOver={handleDragOver}
    >
      <input
        type="file"
        accept="image/*"
        onChange={handleFileChange}
        disabled={disabled}
        id="file-upload"
        className="file-input"
      />
      <label htmlFor="file-upload" className={`upload-label ${disabled ? 'disabled' : ''}`}>
        <div className="upload-icon">📸</div>
        <div className="upload-text">
          <strong>Click to upload</strong> or drag and drop
        </div>
        <div className="upload-hint">
          Upload a photo of your hand on A4 paper
        </div>
      </label>
    </div>
  );
};

export default ImageUpload;



