"""
Hand detection service using MediaPipe Hands
"""
import cv2
import numpy as np
from mediapipe import Image as MPImage
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision.core.image import ImageFormat
from typing import Dict, List, Optional
import os
import tempfile

# MediaPipe hand landmarks indices
# https://google.github.io/mediapipe/solutions/hands.html
WRIST = 0
THUMB_CMC = 1
THUMB_MCP = 2
THUMB_IP = 3
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_PIP = 6
INDEX_DIP = 7
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_PIP = 10
MIDDLE_DIP = 11
MIDDLE_TIP = 12
RING_MCP = 13
RING_PIP = 14
RING_DIP = 15
RING_TIP = 16
PINKY_MCP = 17
PINKY_PIP = 18
PINKY_DIP = 19
PINKY_TIP = 20


class HandDetector:
    """Detects hand landmarks using MediaPipe Hands"""
    
    def __init__(self):
        # The new MediaPipe API requires a model file
        # We'll use the default bundled model by downloading it if needed
        # For now, we'll create the landmarker lazily on first use
        self._hand_landmarker = None
        self._initialize_landmarker()
    
    def _initialize_landmarker(self):
        """Initialize the hand landmarker with default model"""
        import urllib.request
        import os
        import tempfile
        
        # Try to use cached model file if it exists
        cache_dir = os.path.join(tempfile.gettempdir(), 'mediapipe_models')
        os.makedirs(cache_dir, exist_ok=True)
        model_path = os.path.join(cache_dir, 'hand_landmarker.task')
        
        # Download model if not cached
        if not os.path.exists(model_path):
            model_url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
            print(f"Downloading hand landmarker model to {model_path}...")
            urllib.request.urlretrieve(model_url, model_path)
            print("Model downloaded successfully")
        
        # Create base options with model path
        base_options = python.BaseOptions(model_asset_path=model_path)
        
        # Configure hand landmarker options
        # Lower confidence thresholds for better detection on corrected images
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=1,
            min_hand_detection_confidence=0.3,  # Lowered from 0.5
            min_hand_presence_confidence=0.3,  # Lowered from 0.5
            min_tracking_confidence=0.3  # Lowered from 0.5
        )
        
        # Create hand landmarker
        self._hand_landmarker = vision.HandLandmarker.create_from_options(options)
    
    @property
    def hand_landmarker(self):
        """Get the hand landmarker, initializing if needed"""
        if self._hand_landmarker is None:
            self._initialize_landmarker()
        return self._hand_landmarker
    
    def detect_hand(self, image: np.ndarray) -> Dict:
        """
        Detect hand landmarks in image
        
        Args:
            image: Input image in BGR format
            
        Returns:
            Dictionary with success status, landmarks, and hand orientation
        """
        try:
            # Convert BGR to RGB for MediaPipe
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Convert numpy array to MediaPipe Image
            mp_image = MPImage(image_format=ImageFormat.SRGB, data=rgb_image)
            
            # Detect hand landmarks
            detection_result = self.hand_landmarker.detect(mp_image)
            
            if not detection_result.hand_landmarks or len(detection_result.hand_landmarks) == 0:
                return {
                    "success": False,
                    "error": "No hand detected in image"
                }
            
            # Get the first hand (we only process one hand)
            hand_landmarks = detection_result.hand_landmarks[0]
            hand_classifications = detection_result.handedness[0] if detection_result.handedness else None
            
            # Determine hand orientation (left or right)
            if hand_classifications and len(hand_classifications) > 0:
                hand_label = hand_classifications[0].category_name.lower()
            else:
                hand_label = "unknown"
            
            # Convert landmarks to pixel coordinates
            image_height, image_width = image.shape[:2]
            landmarks_px = []
            
            for landmark in hand_landmarks:
                x_px = landmark.x * image_width
                y_px = landmark.y * image_height
                z_px = landmark.z * image_width  # z is relative to image width
                landmarks_px.append({
                    "x": float(x_px),
                    "y": float(y_px),
                    "z": float(z_px),
                    "normalized_x": float(landmark.x),
                    "normalized_y": float(landmark.y),
                    "normalized_z": float(landmark.z)
                })
            
            return {
                "success": True,
                "landmarks": landmarks_px,
                "orientation": hand_label,  # "Left" or "Right"
                "landmark_count": len(landmarks_px)
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": f"Hand detection failed: {str(e)}"
            }
    
    def get_landmark(self, landmarks: List[Dict], index: int) -> Optional[Dict]:
        """
        Get a specific landmark by index
        
        Args:
            landmarks: List of landmark dictionaries
            index: Landmark index (0-20)
            
        Returns:
            Landmark dictionary or None
        """
        if 0 <= index < len(landmarks):
            return landmarks[index]
        return None
    
    def calculate_distance(self, landmark1: Dict, landmark2: Dict) -> float:
        """
        Calculate Euclidean distance between two landmarks
        
        Args:
            landmark1: First landmark dictionary
            landmark2: Second landmark dictionary
            
        Returns:
            Distance in pixels
        """
        dx = landmark1["x"] - landmark2["x"]
        dy = landmark1["y"] - landmark2["y"]
        return np.sqrt(dx * dx + dy * dy)

