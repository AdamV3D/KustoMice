"""
Measurement calculator for extracting hand measurements from landmarks
"""
from typing import List, Dict, Optional
from app.models import HandMeasurements
from app.services.hand_detector import HandDetector

# Landmark indices
INDEX_MCP = 5
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_TIP = 12
THUMB_MCP = 2
THUMB_TIP = 4
PINKY_MCP = 17


class MeasurementCalculator:
    """Calculates hand measurements from detected landmarks"""
    
    def __init__(self):
        self.hand_detector = HandDetector()
    
    def calculate_measurements(
        self,
        landmarks: List[Dict],
        scale_factor: float,
        hand_orientation: str
    ) -> Optional[HandMeasurements]:
        """
        Calculate all required measurements from hand landmarks
        
        Args:
            landmarks: List of landmark dictionaries with x, y coordinates
            scale_factor: Scale factor in mm per pixel
            hand_orientation: "left" or "right"
            
        Returns:
            HandMeasurements object or None if calculation fails
        """
        try:
            # Validate landmarks
            if len(landmarks) < 21:
                return None
            
            # Index Finger: MCP (5) to tip (8)
            index_length_mm = self._calculate_distance_mm(
                landmarks[INDEX_MCP],
                landmarks[INDEX_TIP],
                scale_factor
            )
            
            # Middle Finger: MCP (9) to tip (12)
            middle_length_mm = self._calculate_distance_mm(
                landmarks[MIDDLE_MCP],
                landmarks[MIDDLE_TIP],
                scale_factor
            )
            
            # Thumb: MCP (2) to tip (4)
            thumb_length_mm = self._calculate_distance_mm(
                landmarks[THUMB_MCP],
                landmarks[THUMB_TIP],
                scale_factor
            )
            
            # Palm width: Index MCP (5) to Pinky MCP (17)
            palm_width_mm = self._calculate_distance_mm(
                landmarks[INDEX_MCP],
                landmarks[PINKY_MCP],
                scale_factor
            )
            
            return HandMeasurements(
                hand_orientation=hand_orientation.lower(),
                index_finger_length_mm=index_length_mm,
                middle_finger_length_mm=middle_length_mm,
                thumb_length_mm=thumb_length_mm,
                palm_width_mm=palm_width_mm
            )
            
        except Exception as e:
            print(f"Error calculating measurements: {str(e)}")
            return None
    
    def _calculate_distance_mm(
        self,
        landmark1: Dict,
        landmark2: Dict,
        scale_factor: float
    ) -> float:
        """
        Calculate distance between two landmarks in millimeters
        
        Args:
            landmark1: First landmark dictionary
            landmark2: Second landmark dictionary
            scale_factor: Scale factor in mm per pixel
            
        Returns:
            Distance in mm, rounded to 2 decimal places
        """
        distance_px = self.hand_detector.calculate_distance(landmark1, landmark2)
        distance_mm = distance_px * scale_factor
        return round(distance_mm, 2)

