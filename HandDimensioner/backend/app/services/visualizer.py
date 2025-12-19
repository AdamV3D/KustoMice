"""
Visualization service for overlaying hand landmarks and paper edges on images
"""
import cv2
import numpy as np
import base64
from typing import List, Dict, Optional, Tuple


class Visualizer:
    """Creates visualization overlays for hand landmarks and paper edges"""
    
    def __init__(self):
        # Colors for different elements
        self.landmark_color = (0, 255, 0)  # Green for landmarks
        self.connection_color = (255, 0, 0)  # Blue for connections
        self.paper_edge_color = (0, 0, 255)  # Red for paper edges
        self.text_color = (255, 255, 255)  # White for text

    def _order_points_tl_tr_br_bl(self, pts: np.ndarray) -> np.ndarray:
        """
        Order 4 points as: top-left, top-right, bottom-right, bottom-left.
        This prevents crossed quads ("X" overlays) when drawing paper boxes.
        """
        pts = np.array(pts, dtype=np.float32).reshape(4, 2)
        rect = np.zeros((4, 2), dtype=np.float32)
        s = pts.sum(axis=1)
        diff = np.diff(pts, axis=1).reshape(-1)
        rect[0] = pts[np.argmin(s)]      # top-left
        rect[2] = pts[np.argmax(s)]      # bottom-right
        rect[1] = pts[np.argmin(diff)]   # top-right
        rect[3] = pts[np.argmax(diff)]   # bottom-left
        return rect
        
    def create_visualization(
        self,
        image: np.ndarray,
        landmarks: Optional[List[Dict]] = None,
        paper_contour: Optional[np.ndarray] = None,
        paper_box: Optional[Tuple] = None,
        perspective_corrected: bool = False
    ) -> str:
        """
        Create visualization with hand landmarks and paper edges
        
        Args:
            image: Original image in BGR format
            landmarks: List of hand landmark dictionaries
            paper_contour: Paper contour points
            paper_box: Paper bounding box (x, y, w, h) or rotated rect
            
        Returns:
            Base64 encoded image string
        """
        # Create a copy of the image for drawing
        vis_image = image.copy()
        
        # Draw paper edges if available
        if paper_contour is not None:
            # Convert to proper format if needed
            if isinstance(paper_contour, np.ndarray):
                contour = paper_contour.reshape(-1, 1, 2).astype(np.int32)
            else:
                contour = np.array(paper_contour, dtype=np.int32)
            cv2.drawContours(vis_image, [contour], -1, self.paper_edge_color, 2)
        
        if paper_box is not None:
            if isinstance(paper_box, np.ndarray):
                # Paper corners/box points (numpy array)
                if paper_box.shape[0] == 4 and paper_box.shape[1] == 2:
                    box_points = self._order_points_tl_tr_br_bl(paper_box).astype(np.int32)
                else:
                    box_points = paper_box.astype(np.int32)
                # Draw the quadrilateral
                cv2.drawContours(vis_image, [box_points], 0, self.paper_edge_color, 3)
                # Draw corner points for better visibility
                for i, point in enumerate(box_points):
                    cv2.circle(vis_image, tuple(point), 8, (0, 255, 255), -1)  # Yellow circles
                    cv2.circle(vis_image, tuple(point), 8, (0, 0, 0), 2)  # Black outline
                    # Label corners
                    labels = ["TL", "TR", "BR", "BL"]
                    if i < len(labels):
                        cv2.putText(vis_image, labels[i], 
                                  (point[0] + 10, point[1] - 10),
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            elif isinstance(paper_box, (list, tuple)) and len(paper_box) == 4:
                if isinstance(paper_box[0], (int, float)):
                    # Regular bounding box (x, y, w, h)
                    x, y, w, h = paper_box
                    cv2.rectangle(vis_image, (int(x), int(y)), (int(x+w), int(y+h)), self.paper_edge_color, 2)
                else:
                    # List of points
                    box_points = np.array(paper_box, dtype=np.float32).reshape(4, 2)
                    box_points = self._order_points_tl_tr_br_bl(box_points).astype(np.int32)
                    cv2.drawContours(vis_image, [box_points], 0, self.paper_edge_color, 2)
                    # Draw corner points
                    for point in box_points:
                        cv2.circle(vis_image, tuple(point), 6, (0, 255, 255), -1)
        
        # Draw hand landmarks if available
        if landmarks:
            self._draw_hand_landmarks(vis_image, landmarks)
        
        # Add text indicator if this is a perspective-corrected image
        if perspective_corrected:
            # Add "Perspective Corrected" text with background for visibility
            text = "Perspective Corrected"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.7
            thickness = 2
            (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)
            
            # Draw background rectangle
            cv2.rectangle(vis_image, 
                         (5, 5), 
                         (text_width + 15, text_height + 15), 
                         (0, 0, 0), -1)  # Black background
            
            # Draw text
            cv2.putText(vis_image, text, 
                       (10, text_height + 10), 
                       font, font_scale, (0, 255, 0), thickness)
        
        # Convert to base64
        _, buffer = cv2.imencode('.jpg', vis_image)
        image_base64 = base64.b64encode(buffer).decode('utf-8')
        
        return image_base64
    
    def _draw_hand_landmarks(self, image: np.ndarray, landmarks: List[Dict]):
        """
        Draw hand landmarks and connections on image
        
        Args:
            image: Image to draw on (BGR format)
            landmarks: List of landmark dictionaries with x, y coordinates
        """
        # Hand connections (simplified - just key measurement lines)
        connections = [
            # Index finger: MCP to tip
            (5, 8, (255, 0, 0)),  # Blue
            # Middle finger: MCP to tip
            (9, 12, (0, 255, 0)),  # Green
            # Thumb: MCP to tip
            (2, 4, (0, 0, 255)),  # Red
            # Palm width: Index MCP to Pinky MCP
            (5, 17, (255, 255, 0)),  # Cyan
        ]
        
        # Draw connections (measurement lines)
        for start_idx, end_idx, color in connections:
            if start_idx < len(landmarks) and end_idx < len(landmarks):
                start = landmarks[start_idx]
                end = landmarks[end_idx]
                pt1 = (int(start["x"]), int(start["y"]))
                pt2 = (int(end["x"]), int(end["y"]))
                cv2.line(image, pt1, pt2, color, 5)
        
        # Draw all landmarks as circles
        for i, landmark in enumerate(landmarks):
            x, y = int(landmark["x"]), int(landmark["y"])
            # Use different colors for key measurement points
            if i in [5, 8]:  # Index finger
                color = (255, 0, 0)  # Blue
                radius = 7
            elif i in [9, 12]:  # Middle finger
                color = (0, 255, 0)  # Green
                radius = 7
            elif i in [2, 4]:  # Thumb
                color = (0, 0, 255)  # Red
                radius = 7
            elif i == 17:  # Pinky MCP (palm width)
                color = (255, 255, 0)  # Cyan
                radius = 7
            else:
                color = self.landmark_color
                radius = 4
            
            cv2.circle(image, (x, y), radius, color, -1)
            cv2.circle(image, (x, y), radius + 2, (255, 255, 255), 2)  # White outline
        
        # Add labels for key points
        labels = {
            5: "Index MCP",
            8: "Index Tip",
            9: "Middle MCP",
            12: "Middle Tip",
            2: "Thumb MCP",
            4: "Thumb Tip",
            17: "Pinky MCP"
        }
        
        for idx, label in labels.items():
            if idx < len(landmarks):
                landmark = landmarks[idx]
                x, y = int(landmark["x"]), int(landmark["y"])
                cv2.putText(
                    image, label, (x + 8, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.text_color, 2
                )

