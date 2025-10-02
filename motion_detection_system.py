"""
Advanced Motion Detection and Tracking System
============================================

This module implements sophisticated motion detection and tracking capabilities
that go beyond simple YOLO detection to provide:

1. Optical Flow Analysis for pixel-level motion tracking
2. Kalman Filter-based object tracking with trajectory prediction
3. Motion pattern recognition and classification
4. Occlusion handling and recovery
5. Multi-object tracking with ID assignment

Technical Contributions:
- Custom optical flow implementation optimized for object tracking
- Kalman filter state estimation for robust tracking
- Motion pattern analysis for different movement types
- Temporal consistency enforcement across frames
"""

import cv2
import numpy as np
import torch
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional
import math

@dataclass
class MotionVector:
    """Represents motion vector for a pixel or region"""
    x: float
    y: float
    magnitude: float
    direction: float
    confidence: float

@dataclass
class TrackedObject:
    """Represents a tracked object with motion information"""
    id: int
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    center: Tuple[float, float]
    velocity: Tuple[float, float]
    acceleration: Tuple[float, float]
    motion_pattern: str  # 'stationary', 'walking', 'running', 'unknown'
    confidence: float
    age: int
    last_seen: int
    trajectory: List[Tuple[float, float]]
    kalman_state: Optional[np.ndarray] = None

class OpticalFlowTracker:
    """
    Advanced optical flow tracker using Lucas-Kanade method
    with improvements for object tracking
    """
    
    def __init__(self, max_corners=200, quality_level=0.01, min_distance=10):
        self.max_corners = max_corners
        self.quality_level = quality_level
        self.min_distance = min_distance
        
        # Lucas-Kanade optical flow parameters
        self.lk_params = dict(
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
        )
        
        # Feature detection parameters
        self.feature_params = dict(
            maxCorners=max_corners,
            qualityLevel=quality_level,
            minDistance=min_distance,
            blockSize=7
        )
        
        self.prev_gray = None
        self.prev_points = None
        self.track_ids = {}
        self.next_id = 0
        
    def detect_features(self, frame: np.ndarray) -> np.ndarray:
        """Detect good features to track using Shi-Tomasi corner detector"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        points = cv2.goodFeaturesToTrack(gray, **self.feature_params)
        return points, gray
    
    def track_features(self, prev_gray: np.ndarray, curr_gray: np.ndarray, 
                      prev_points: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Track features using Lucas-Kanade optical flow"""
        if prev_points is None or len(prev_points) == 0:
            return None, None, None
            
        # Calculate optical flow
        curr_points, status, error = cv2.calcOpticalFlowPyrLK(
            prev_gray, curr_gray, prev_points, None, **self.lk_params
        )
        
        # Filter out bad points
        good_prev = prev_points[status == 1]
        good_curr = curr_points[status == 1]
        
        return good_prev, good_curr, status
    
    def calculate_motion_vectors(self, prev_points: np.ndarray, 
                               curr_points: np.ndarray) -> List[MotionVector]:
        """Calculate motion vectors from tracked points"""
        if prev_points is None or curr_points is None:
            return []
            
        motion_vectors = []
        for prev_pt, curr_pt in zip(prev_points, curr_points):
            dx = curr_pt[0] - prev_pt[0]
            dy = curr_pt[1] - prev_pt[1]
            magnitude = math.sqrt(dx*dx + dy*dy)
            direction = math.atan2(dy, dx)
            confidence = 1.0 / (1.0 + magnitude)  # Higher confidence for smaller movements
            
            motion_vectors.append(MotionVector(
                x=dx, y=dy, magnitude=magnitude, 
                direction=direction, confidence=confidence
            ))
        
        return motion_vectors

class KalmanTracker:
    """
    Kalman filter-based object tracker for robust tracking
    with trajectory prediction and occlusion handling
    """
    
    def __init__(self, state_dim=4, measurement_dim=2):
        self.state_dim = state_dim  # [x, y, vx, vy]
        self.measurement_dim = measurement_dim  # [x, y]
        
        # Initialize Kalman filter
        self.kf = cv2.KalmanFilter(state_dim, measurement_dim)
        
        # State transition matrix (constant velocity model)
        self.kf.transitionMatrix = np.array([
            [1, 0, 1, 0],  # x = x + vx
            [0, 1, 0, 1],  # y = y + vy
            [0, 0, 1, 0],  # vx = vx
            [0, 0, 0, 1]   # vy = vy
        ], dtype=np.float32)
        
        # Measurement matrix
        self.kf.measurementMatrix = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ], dtype=np.float32)
        
        # Process noise covariance
        self.kf.processNoiseCov = np.eye(state_dim, dtype=np.float32) * 0.1
        
        # Measurement noise covariance
        self.kf.measurementNoiseCov = np.eye(measurement_dim, dtype=np.float32) * 0.1
        
        # Error covariance
        self.kf.errorCovPost = np.eye(state_dim, dtype=np.float32)
        
        self.initialized = False
        
    def initialize(self, initial_measurement: np.ndarray):
        """Initialize the Kalman filter with initial measurement"""
        self.kf.statePre = np.array([
            initial_measurement[0], initial_measurement[1], 0, 0
        ], dtype=np.float32)
        
        self.kf.statePost = self.kf.statePre.copy()
        self.initialized = True
        
    def predict(self) -> np.ndarray:
        """Predict next state"""
        if not self.initialized:
            return None
        return self.kf.predict()
    
    def update(self, measurement: np.ndarray) -> np.ndarray:
        """Update state with new measurement"""
        if not self.initialized:
            self.initialize(measurement)
            return self.kf.statePost
            
        return self.kf.correct(measurement)
    
    def get_predicted_position(self) -> Tuple[float, float]:
        """Get predicted position for next frame"""
        if not self.initialized:
            return (0, 0)
        state = self.kf.statePost
        return (float(state[0]), float(state[1]))

class MotionPatternAnalyzer:
    """
    Analyzes motion patterns to classify different types of movement
    """
    
    def __init__(self, history_length=10):
        self.history_length = history_length
        self.velocity_history = deque(maxlen=history_length)
        self.acceleration_history = deque(maxlen=history_length)
        
        # Motion pattern thresholds
        self.stationary_threshold = 2.0  # pixels per frame
        self.walking_threshold = 8.0     # pixels per frame
        self.running_threshold = 15.0    # pixels per frame
        
    def add_velocity(self, velocity: Tuple[float, float]):
        """Add velocity measurement to history"""
        magnitude = math.sqrt(velocity[0]**2 + velocity[1]**2)
        self.velocity_history.append(magnitude)
        
        # Calculate acceleration
        if len(self.velocity_history) >= 2:
            accel = self.velocity_history[-1] - self.velocity_history[-2]
            self.acceleration_history.append(accel)
    
    def classify_motion_pattern(self) -> str:
        """Classify motion pattern based on velocity history"""
        if len(self.velocity_history) < 3:
            return "unknown"
        
        avg_velocity = np.mean(list(self.velocity_history))
        velocity_variance = np.var(list(self.velocity_history))
        
        # Check for stationary
        if avg_velocity < self.stationary_threshold:
            return "stationary"
        
        # Check for walking
        elif avg_velocity < self.walking_threshold and velocity_variance < 5.0:
            return "walking"
        
        # Check for running
        elif avg_velocity < self.running_threshold:
            return "running"
        
        # High velocity movement
        else:
            return "fast_movement"
    
    def get_motion_confidence(self) -> float:
        """Get confidence in motion pattern classification"""
        if len(self.velocity_history) < 3:
            return 0.0
        
        velocity_variance = np.var(list(self.velocity_history))
        # Lower variance = higher confidence
        return max(0.0, 1.0 - velocity_variance / 10.0)

class AdvancedMotionTracker:
    """
    Main motion tracking system that combines optical flow,
    Kalman filtering, and motion pattern analysis
    """
    
    def __init__(self, max_disappeared=30, min_track_length=5):
        self.max_disappeared = max_disappeared
        self.min_track_length = min_track_length
        
        self.optical_flow = OpticalFlowTracker()
        self.tracked_objects: Dict[int, TrackedObject] = {}
        self.next_id = 0
        
        # Motion analysis
        self.motion_patterns: Dict[int, MotionPatternAnalyzer] = {}
        
    def update(self, frame: np.ndarray, detections: List[Tuple]) -> List[TrackedObject]:
        """
        Update tracking with new frame and detections
        
        Args:
            frame: Current video frame
            detections: List of (bbox, confidence, class_id) tuples from YOLO
            
        Returns:
            List of tracked objects with motion information
        """
        curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Initialize tracking on first frame
        if self.optical_flow.prev_gray is None:
            points, _ = self.optical_flow.detect_features(frame)
            self.optical_flow.prev_gray = curr_gray
            self.optical_flow.prev_points = points
            return []
        
        # Track features using optical flow
        prev_points, curr_points, status = self.optical_flow.track_features(
            self.optical_flow.prev_gray, curr_gray, self.optical_flow.prev_points
        )
        
        # Calculate motion vectors
        motion_vectors = self.optical_flow.calculate_motion_vectors(prev_points, curr_points)
        
        # Update existing tracks
        self._update_existing_tracks(detections, motion_vectors)
        
        # Create new tracks for unmatched detections
        self._create_new_tracks(detections)
        
        # Remove lost tracks
        self._remove_lost_tracks()
        
        # Update optical flow state
        self.optical_flow.prev_gray = curr_gray
        self.optical_flow.prev_points = curr_points
        
        return list(self.tracked_objects.values())
    
    def _update_existing_tracks(self, detections: List[Tuple], motion_vectors: List[MotionVector]):
        """Update existing tracks with new detections"""
        # Match detections to existing tracks using IoU
        matched_detections = set()
        
        for track_id, tracked_obj in self.tracked_objects.items():
            best_iou = 0
            best_detection_idx = -1
            
            for i, (bbox, conf, cls_id) in enumerate(detections):
                if i in matched_detections:
                    continue
                    
                iou = self._calculate_iou(tracked_obj.bbox, bbox)
                if iou > best_iou and iou > 0.3:  # Minimum IoU threshold
                    best_iou = iou
                    best_detection_idx = i
            
            if best_detection_idx >= 0:
                # Update track with matched detection
                bbox, conf, cls_id = detections[best_detection_idx]
                matched_detections.add(best_detection_idx)
                
                # Calculate center and velocity
                new_center = ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)
                velocity = (
                    new_center[0] - tracked_obj.center[0],
                    new_center[1] - tracked_obj.center[1]
                )
                
                # Update Kalman filter
                if tracked_obj.kalman_state is None:
                    kalman = KalmanTracker()
                    kalman.initialize(np.array(new_center))
                    tracked_obj.kalman_state = kalman
                else:
                    tracked_obj.kalman_state.update(np.array(new_center))
                
                # Update motion pattern analysis
                if track_id not in self.motion_patterns:
                    self.motion_patterns[track_id] = MotionPatternAnalyzer()
                
                self.motion_patterns[track_id].add_velocity(velocity)
                
                # Update tracked object
                tracked_obj.bbox = bbox
                tracked_obj.center = new_center
                tracked_obj.velocity = velocity
                tracked_obj.confidence = conf
                tracked_obj.age += 1
                tracked_obj.last_seen = 0
                tracked_obj.trajectory.append(new_center)
                
                # Keep trajectory length manageable
                if len(tracked_obj.trajectory) > 50:
                    tracked_obj.trajectory = tracked_obj.trajectory[-50:]
                
                # Update motion pattern
                tracked_obj.motion_pattern = self.motion_patterns[track_id].classify_motion_pattern()
                
            else:
                # No detection matched - increment last_seen
                tracked_obj.last_seen += 1
                
                # Use Kalman prediction if available
                if tracked_obj.kalman_state is not None:
                    predicted_pos = tracked_obj.kalman_state.get_predicted_position()
                    tracked_obj.center = predicted_pos
                    tracked_obj.kalman_state.predict()
    
    def _create_new_tracks(self, detections: List[Tuple]):
        """Create new tracks for unmatched detections"""
        for bbox, conf, cls_id in detections:
            # Check if this detection is already matched
            is_matched = False
            for tracked_obj in self.tracked_objects.values():
                iou = self._calculate_iou(tracked_obj.bbox, bbox)
                if iou > 0.3:
                    is_matched = True
                    break
            
            if not is_matched:
                # Create new track
                center = ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)
                
                new_track = TrackedObject(
                    id=self.next_id,
                    bbox=bbox,
                    center=center,
                    velocity=(0, 0),
                    acceleration=(0, 0),
                    motion_pattern="unknown",
                    confidence=conf,
                    age=1,
                    last_seen=0,
                    trajectory=[center]
                )
                
                # Initialize Kalman filter
                kalman = KalmanTracker()
                kalman.initialize(np.array(center))
                new_track.kalman_state = kalman
                
                # Initialize motion pattern analyzer
                self.motion_patterns[self.next_id] = MotionPatternAnalyzer()
                
                self.tracked_objects[self.next_id] = new_track
                self.next_id += 1
    
    def _remove_lost_tracks(self):
        """Remove tracks that have been lost for too long"""
        tracks_to_remove = []
        
        for track_id, tracked_obj in self.tracked_objects.items():
            if tracked_obj.last_seen > self.max_disappeared:
                tracks_to_remove.append(track_id)
            elif tracked_obj.age < self.min_track_length:
                tracks_to_remove.append(track_id)
        
        for track_id in tracks_to_remove:
            del self.tracked_objects[track_id]
            if track_id in self.motion_patterns:
                del self.motion_patterns[track_id]
    
    def _calculate_iou(self, bbox1: Tuple, bbox2: Tuple) -> float:
        """Calculate Intersection over Union between two bounding boxes"""
        x1_1, y1_1, x2_1, y2_1 = bbox1
        x1_2, y1_2, x2_2, y2_2 = bbox2
        
        # Calculate intersection
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)
        
        if x2_i <= x1_i or y2_i <= y1_i:
            return 0.0
        
        intersection = (x2_i - x1_i) * (y2_i - y1_i)
        
        # Calculate union
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def get_motion_statistics(self) -> Dict:
        """Get comprehensive motion statistics"""
        stats = {
            'total_tracks': len(self.tracked_objects),
            'motion_patterns': {},
            'average_velocity': 0.0,
            'track_ages': []
        }
        
        total_velocity = 0.0
        velocity_count = 0
        
        for tracked_obj in self.tracked_objects.values():
            # Count motion patterns
            pattern = tracked_obj.motion_pattern
            stats['motion_patterns'][pattern] = stats['motion_patterns'].get(pattern, 0) + 1
            
            # Calculate average velocity
            velocity_magnitude = math.sqrt(tracked_obj.velocity[0]**2 + tracked_obj.velocity[1]**2)
            total_velocity += velocity_magnitude
            velocity_count += 1
            
            # Track ages
            stats['track_ages'].append(tracked_obj.age)
        
        if velocity_count > 0:
            stats['average_velocity'] = total_velocity / velocity_count
        
        return stats

def visualize_motion_tracking(frame: np.ndarray, tracked_objects: List[TrackedObject]) -> np.ndarray:
    """
    Visualize motion tracking results on frame
    
    Args:
        frame: Input frame
        tracked_objects: List of tracked objects
        
    Returns:
        Frame with motion tracking visualization
    """
    vis_frame = frame.copy()
    
    # Color mapping for different motion patterns
    pattern_colors = {
        'stationary': (0, 255, 0),      # Green
        'walking': (255, 255, 0),        # Yellow
        'running': (0, 0, 255),          # Red
        'fast_movement': (255, 0, 255),   # Magenta
        'unknown': (128, 128, 128)        # Gray
    }
    
    for tracked_obj in tracked_objects:
        # Draw bounding box
        x1, y1, x2, y2 = tracked_obj.bbox
        color = pattern_colors.get(tracked_obj.motion_pattern, (128, 128, 128))
        
        cv2.rectangle(vis_frame, (x1, y1), (x2, y2), color, 2)
        
        # Draw track ID and motion pattern
        label = f"ID:{tracked_obj.id} {tracked_obj.motion_pattern}"
        cv2.putText(vis_frame, label, (x1, y1-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # Draw velocity vector
        center_x, center_y = int(tracked_obj.center[0]), int(tracked_obj.center[1])
        vel_x, vel_y = tracked_obj.velocity
        
        # Scale velocity for visualization
        scale = 5.0
        end_x = int(center_x + vel_x * scale)
        end_y = int(center_y + vel_y * scale)
        
        cv2.arrowedLine(vis_frame, (center_x, center_y), (end_x, end_y), 
                       color, 2, tipLength=0.3)
        
        # Draw trajectory
        if len(tracked_obj.trajectory) > 1:
            points = [(int(x), int(y)) for x, y in tracked_obj.trajectory[-20:]]
            for i in range(1, len(points)):
                alpha = i / len(points)  # Fade effect
                thickness = max(1, int(3 * alpha))
                cv2.line(vis_frame, points[i-1], points[i], color, thickness)
    
    return vis_frame

# Example usage and testing
if __name__ == "__main__":
    # Test the motion tracking system
    tracker = AdvancedMotionTracker()
    
    # Simulate some test data
    test_detections = [
        ((100, 100, 200, 200), 0.8, 0),  # Bag detection
        ((300, 150, 400, 250), 0.7, 1),  # Handle detection
    ]
    
    # Create a test frame
    test_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    
    # Update tracker
    tracked_objects = tracker.update(test_frame, test_detections)
    
    print(f"Tracked {len(tracked_objects)} objects")
    for obj in tracked_objects:
        print(f"Object {obj.id}: {obj.motion_pattern} at {obj.center}")
    
    # Get motion statistics
    stats = tracker.get_motion_statistics()
    print(f"Motion statistics: {stats}")
