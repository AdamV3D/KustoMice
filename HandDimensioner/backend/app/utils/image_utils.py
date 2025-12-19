"""
Image utility functions for preprocessing and loading
"""
from fastapi import UploadFile
from PIL import Image
import numpy as np
import cv2
import io


async def load_image_from_upload(file: UploadFile) -> np.ndarray:
    """
    Load image from FastAPI UploadFile to OpenCV format
    
    Args:
        file: FastAPI UploadFile object
        
    Returns:
        numpy array in BGR format (OpenCV standard)
    """
    try:
        # Read file contents
        contents = await file.read()
        
        # Convert to PIL Image
        pil_image = Image.open(io.BytesIO(contents))
        
        # Convert to RGB if needed
        if pil_image.mode != 'RGB':
            pil_image = pil_image.convert('RGB')
        
        # Convert PIL to numpy array
        numpy_image = np.array(pil_image)
        
        # Convert RGB to BGR for OpenCV
        bgr_image = cv2.cvtColor(numpy_image, cv2.COLOR_RGB2BGR)
        
        return bgr_image
        
    except Exception as e:
        raise ValueError(f"Failed to load image: {str(e)}")


def preprocess_image(image: np.ndarray) -> np.ndarray:
    """
    Preprocess image for better detection
    
    Args:
        image: Input image in BGR format
        
    Returns:
        Preprocessed image
    """
    # Convert to grayscale for edge detection
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Apply Gaussian blur to reduce noise
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    return blurred



