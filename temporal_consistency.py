"""
Temporal Consistency Framework
=============================

This module implements a sophisticated temporal consistency framework that:

1. Enforces consistency across video frames using temporal analysis
2. Reduces false positives through temporal smoothing
3. Propagates confidence scores across frames
4. Implements temporal attention mechanisms
5. Provides frame-to-frame coherence validation

Technical Contributions:
- Custom temporal smoothing algorithms
- Confidence propagation across time
- Temporal attention mechanisms
- Frame coherence validation
- Adaptive temporal window sizing
"""

import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import deque
from typing import List, Dict, Tuple, Optional
import math

class TemporalSmoother:
    """
    Implements temporal smoothing for detection results
    to reduce noise and improve consistency
    """
    
    def __init__(self, window_size=5, alpha=0.3):
        self.window_size = window_size
        self.alpha = alpha  # Smoothing factor
        self.detection_history = deque(maxlen=window_size)
        self.confidence_history = deque(maxlen=window_size)
        
    def add_detection(self, detection: Dict) -> Dict:
        """
        Add new detection and return temporally smoothed result
        
        Args:
            detection: Dictionary containing bbox, confidence, class_id, etc.
            
        Returns:
            Smoothed detection with improved consistency
        """
        self.detection_history.append(detection)
        self.confidence_history.append(detection.get('confidence', 0.0))
        
        if len(self.detection_history) < 2:
            return detection
        
        # Apply temporal smoothing
        smoothed_detection = self._apply_temporal_smoothing()
        return smoothed_detection
    
    def _apply_temporal_smoothing(self) -> Dict:
        """Apply temporal smoothing to the latest detection"""
        if len(self.detection_history) < 2:
            return self.detection_history[-1]
        
        current_detection = self.detection_history[-1]
        previous_detection = self.detection_history[-2]
        
        # Smooth bounding box coordinates
        smoothed_bbox = self._smooth_bbox(
            current_detection.get('bbox', [0, 0, 0, 0]),
            previous_detection.get('bbox', [0, 0, 0, 0])
        )
        
        # Smooth confidence score
        smoothed_confidence = self._smooth_confidence(
            current_detection.get('confidence', 0.0),
            previous_detection.get('confidence', 0.0)
        )
        
        # Create smoothed detection
        smoothed_detection = current_detection.copy()
        smoothed_detection['bbox'] = smoothed_bbox
        smoothed_detection['confidence'] = smoothed_confidence
        smoothed_detection['temporal_smoothed'] = True
        
        return smoothed_detection
    
    def _smooth_bbox(self, current_bbox: List, previous_bbox: List) -> List:
        """Apply exponential smoothing to bounding box coordinates"""
        if len(current_bbox) != 4 or len(previous_bbox) != 4:
            return current_bbox
        
        smoothed_bbox = []
        for i in range(4):
            smoothed_val = (self.alpha * current_bbox[i] + 
                          (1 - self.alpha) * previous_bbox[i])
            smoothed_bbox.append(smoothed_val)
        
        return smoothed_bbox
    
    def _smooth_confidence(self, current_conf: float, previous_conf: float) -> float:
        """Apply exponential smoothing to confidence score"""
        return self.alpha * current_conf + (1 - self.alpha) * previous_conf

class TemporalAttention(nn.Module):
    """
    Neural network module for temporal attention
    that learns to focus on relevant temporal features
    """
    
    def __init__(self, feature_dim=512, temporal_dim=5):
        super(TemporalAttention, self).__init__()
        self.feature_dim = feature_dim
        self.temporal_dim = temporal_dim
        
        # Attention mechanism
        self.attention = nn.MultiheadAttention(
            embed_dim=feature_dim,
            num_heads=8,
            dropout=0.1,
            batch_first=True
        )
        
        # Temporal encoding
        self.temporal_encoding = nn.Linear(temporal_dim, feature_dim)
        
        # Output projection
        self.output_proj = nn.Linear(feature_dim, feature_dim)
        
    def forward(self, features: torch.Tensor, temporal_info: torch.Tensor) -> torch.Tensor:
        """
        Apply temporal attention to features
        
        Args:
            features: Feature tensor of shape (batch, seq_len, feature_dim)
            temporal_info: Temporal information tensor of shape (batch, seq_len, temporal_dim)
            
        Returns:
            Attended features
        """
        # Encode temporal information
        temporal_encoded = self.temporal_encoding(temporal_info)
        
        # Combine features with temporal encoding
        combined_features = features + temporal_encoded
        
        # Apply attention
        attended_features, _ = self.attention(
            combined_features, combined_features, combined_features
        )
        
        # Project output
        output = self.output_proj(attended_features)
        
        return output

class ConfidencePropagator:
    """
    Propagates confidence scores across frames using
    temporal consistency and motion information
    """
    
    def __init__(self, decay_factor=0.9, motion_weight=0.3):
        self.decay_factor = decay_factor
        self.motion_weight = motion_weight
        self.confidence_history = deque(maxlen=10)
        self.motion_history = deque(maxlen=10)
        
    def propagate_confidence(self, current_conf: float, 
                           motion_magnitude: float = 0.0,
                           temporal_consistency: float = 1.0) -> float:
        """
        Propagate confidence score considering temporal factors
        
        Args:
            current_conf: Current frame confidence
            motion_magnitude: Magnitude of motion
            temporal_consistency: Consistency with previous frames
            
        Returns:
            Propagated confidence score
        """
        self.confidence_history.append(current_conf)
        self.motion_history.append(motion_magnitude)
        
        if len(self.confidence_history) < 2:
            return current_conf
        
        # Calculate temporal confidence
        temporal_conf = self._calculate_temporal_confidence()
        
        # Adjust for motion
        motion_adjustment = self._calculate_motion_adjustment(motion_magnitude)
        
        # Combine with temporal consistency
        final_conf = (temporal_conf * temporal_consistency + 
                     current_conf * (1 - temporal_consistency))
        
        # Apply motion adjustment
        final_conf *= motion_adjustment
        
        return max(0.0, min(1.0, final_conf))
    
    def _calculate_temporal_confidence(self) -> float:
        """Calculate confidence based on temporal history"""
        if len(self.confidence_history) < 2:
            return self.confidence_history[-1]
        
        # Weighted average with exponential decay
        weights = [self.decay_factor ** i for i in range(len(self.confidence_history))]
        weights = np.array(weights) / sum(weights)
        
        confidences = np.array(list(self.confidence_history))
        temporal_conf = np.sum(confidences * weights)
        
        return temporal_conf
    
    def _calculate_motion_adjustment(self, motion_magnitude: float) -> float:
        """Calculate confidence adjustment based on motion"""
        if len(self.motion_history) < 2:
            return 1.0
        
        # High motion can reduce confidence due to blur
        motion_factor = 1.0 - (motion_magnitude * self.motion_weight)
        return max(0.5, motion_factor)

class FrameCoherenceValidator:
    """
    Validates coherence between consecutive frames
    to detect and correct inconsistencies
    """
    
    def __init__(self, iou_threshold=0.3, confidence_threshold=0.5):
        self.iou_threshold = iou_threshold
        self.confidence_threshold = confidence_threshold
        self.frame_buffer = deque(maxlen=3)
        
    def validate_coherence(self, current_detections: List[Dict]) -> List[Dict]:
        """
        Validate and correct frame coherence
        
        Args:
            current_detections: List of detections in current frame
            
        Returns:
            Validated and corrected detections
        """
        self.frame_buffer.append(current_detections)
        
        if len(self.frame_buffer) < 2:
            return current_detections
        
        validated_detections = []
        
        for detection in current_detections:
            # Check temporal consistency
            is_consistent = self._check_temporal_consistency(detection)
            
            if is_consistent:
                validated_detections.append(detection)
            else:
                # Try to correct the detection
                corrected_detection = self._correct_detection(detection)
                if corrected_detection:
                    validated_detections.append(corrected_detection)
        
        return validated_detections
    
    def _check_temporal_consistency(self, detection: Dict) -> bool:
        """Check if detection is temporally consistent"""
        if len(self.frame_buffer) < 2:
            return True
        
        current_bbox = detection.get('bbox', [0, 0, 0, 0])
        previous_detections = self.frame_buffer[-2]
        
        # Find best matching detection in previous frame
        best_iou = 0
        for prev_detection in previous_detections:
            prev_bbox = prev_detection.get('bbox', [0, 0, 0, 0])
            iou = self._calculate_iou(current_bbox, prev_bbox)
            best_iou = max(best_iou, iou)
        
        # Check consistency criteria
        is_consistent = (best_iou > self.iou_threshold and 
                         detection.get('confidence', 0) > self.confidence_threshold)
        
        return is_consistent
    
    def _correct_detection(self, detection: Dict) -> Optional[Dict]:
        """Attempt to correct inconsistent detection"""
        if len(self.frame_buffer) < 2:
            return detection
        
        current_bbox = detection.get('bbox', [0, 0, 0, 0])
        previous_detections = self.frame_buffer[-2]
        
        # Find best matching detection in previous frame
        best_match = None
        best_iou = 0
        
        for prev_detection in previous_detections:
            prev_bbox = prev_detection.get('bbox', [0, 0, 0, 0])
            iou = self._calculate_iou(current_bbox, prev_bbox)
            if iou > best_iou:
                best_iou = iou
                best_match = prev_detection
        
        if best_match and best_iou > 0.1:  # Some overlap exists
            # Interpolate between current and previous detection
            corrected_detection = self._interpolate_detections(detection, best_match)
            return corrected_detection
        
        return None
    
    def _interpolate_detections(self, current: Dict, previous: Dict) -> Dict:
        """Interpolate between two detections"""
        current_bbox = current.get('bbox', [0, 0, 0, 0])
        previous_bbox = previous.get('bbox', [0, 0, 0, 0])
        
        # Interpolate bounding box
        interpolated_bbox = []
        for i in range(4):
            interpolated_val = 0.7 * current_bbox[i] + 0.3 * previous_bbox[i]
            interpolated_bbox.append(interpolated_val)
        
        # Interpolate confidence
        current_conf = current.get('confidence', 0.0)
        previous_conf = previous.get('confidence', 0.0)
        interpolated_conf = 0.7 * current_conf + 0.3 * previous_conf
        
        # Create corrected detection
        corrected_detection = current.copy()
        corrected_detection['bbox'] = interpolated_bbox
        corrected_detection['confidence'] = interpolated_conf
        corrected_detection['corrected'] = True
        
        return corrected_detection
    
    def _calculate_iou(self, bbox1: List, bbox2: List) -> float:
        """Calculate Intersection over Union"""
        if len(bbox1) != 4 or len(bbox2) != 4:
            return 0.0
        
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

class AdaptiveTemporalWindow:
    """
    Adaptively adjusts temporal window size based on
    scene complexity and motion patterns
    """
    
    def __init__(self, min_window=3, max_window=10):
        self.min_window = min_window
        self.max_window = max_window
        self.current_window = min_window
        self.scene_complexity_history = deque(maxlen=20)
        
    def update_window_size(self, scene_complexity: float, motion_level: float) -> int:
        """
        Update temporal window size based on scene characteristics
        
        Args:
            scene_complexity: Measure of scene complexity (0-1)
            motion_level: Level of motion in scene (0-1)
            
        Returns:
            Updated window size
        """
        self.scene_complexity_history.append(scene_complexity)
        
        # Calculate average scene complexity
        avg_complexity = np.mean(list(self.scene_complexity_history))
        
        # Adjust window size based on complexity and motion
        if avg_complexity > 0.7 or motion_level > 0.8:
            # High complexity or motion - use smaller window for responsiveness
            self.current_window = max(self.min_window, self.current_window - 1)
        elif avg_complexity < 0.3 and motion_level < 0.3:
            # Low complexity and motion - use larger window for stability
            self.current_window = min(self.max_window, self.current_window + 1)
        
        return self.current_window
    
    def get_window_size(self) -> int:
        """Get current window size"""
        return self.current_window

class TemporalConsistencyFramework:
    """
    Main temporal consistency framework that combines
    all temporal analysis components
    """
    
    def __init__(self, device='cpu'):
        self.device = device
        
        # Initialize components
        self.temporal_smoother = TemporalSmoother()
        self.confidence_propagator = ConfidencePropagator()
        self.coherence_validator = FrameCoherenceValidator()
        self.adaptive_window = AdaptiveTemporalWindow()
        
        # Temporal attention model
        self.temporal_attention = TemporalAttention().to(device)
        
        # State tracking
        self.frame_count = 0
        self.previous_features = None
        
    def process_frame(self, detections: List[Dict], 
                     features: Optional[torch.Tensor] = None,
                     motion_info: Optional[Dict] = None) -> List[Dict]:
        """
        Process frame with temporal consistency
        
        Args:
            detections: List of detections from current frame
            features: Optional feature tensor for attention
            motion_info: Optional motion information
            
        Returns:
            Temporally consistent detections
        """
        self.frame_count += 1
        
        # Initialize motion info if not provided
        if motion_info is None:
            motion_info = {'magnitude': 0.0, 'direction': 0.0}
        
        # Calculate scene complexity
        scene_complexity = self._calculate_scene_complexity(detections)
        motion_level = motion_info.get('magnitude', 0.0)
        
        # Update adaptive window
        window_size = self.adaptive_window.update_window_size(scene_complexity, motion_level)
        
        # Process each detection
        processed_detections = []
        
        for detection in detections:
            # Apply temporal smoothing
            smoothed_detection = self.temporal_smoother.add_detection(detection)
            
            # Propagate confidence
            motion_magnitude = motion_info.get('magnitude', 0.0)
            temporal_consistency = self._calculate_temporal_consistency(smoothed_detection)
            
            propagated_conf = self.confidence_propagator.propagate_confidence(
                smoothed_detection.get('confidence', 0.0),
                motion_magnitude,
                temporal_consistency
            )
            
            smoothed_detection['confidence'] = propagated_conf
            smoothed_detection['temporal_consistency'] = temporal_consistency
            
            processed_detections.append(smoothed_detection)
        
        # Validate frame coherence
        validated_detections = self.coherence_validator.validate_coherence(processed_detections)
        
        # Apply temporal attention if features are available
        if features is not None:
            validated_detections = self._apply_temporal_attention(
                validated_detections, features
            )
        
        return validated_detections
    
    def _calculate_scene_complexity(self, detections: List[Dict]) -> float:
        """Calculate scene complexity based on detections"""
        if not detections:
            return 0.0
        
        # Factors contributing to complexity
        num_detections = len(detections)
        avg_confidence = np.mean([d.get('confidence', 0.0) for d in detections])
        bbox_diversity = self._calculate_bbox_diversity(detections)
        
        # Normalize factors
        complexity = (num_detections / 10.0 +  # Normalize by expected max detections
                     (1.0 - avg_confidence) +  # Lower confidence = higher complexity
                     bbox_diversity) / 3.0
        
        return min(1.0, complexity)
    
    def _calculate_bbox_diversity(self, detections: List[Dict]) -> float:
        """Calculate diversity of bounding box sizes and positions"""
        if len(detections) < 2:
            return 0.0
        
        bboxes = [d.get('bbox', [0, 0, 0, 0]) for d in detections]
        
        # Calculate size diversity
        sizes = []
        for bbox in bboxes:
            if len(bbox) == 4:
                width = bbox[2] - bbox[0]
                height = bbox[3] - bbox[1]
                sizes.append(width * height)
        
        if not sizes:
            return 0.0
        
        size_variance = np.var(sizes)
        size_mean = np.mean(sizes)
        
        # Normalize variance
        diversity = size_variance / (size_mean + 1e-6)
        
        return min(1.0, diversity)
    
    def _calculate_temporal_consistency(self, detection: Dict) -> float:
        """Calculate temporal consistency score for a detection"""
        # This is a simplified version - in practice, you'd use more sophisticated methods
        confidence = detection.get('confidence', 0.0)
        
        # Higher confidence generally means better temporal consistency
        consistency = confidence
        
        # Add frame count factor (more frames = better consistency)
        frame_factor = min(1.0, self.frame_count / 10.0)
        consistency = 0.7 * consistency + 0.3 * frame_factor
        
        return consistency
    
    def _apply_temporal_attention(self, detections: List[Dict], 
                               features: torch.Tensor) -> List[Dict]:
        """Apply temporal attention to detections"""
        if features is None or len(detections) == 0:
            return detections
        
        # Prepare temporal information
        temporal_info = torch.zeros(1, len(detections), 5)  # [frame_idx, motion_x, motion_y, complexity, consistency]
        
        for i, detection in enumerate(detections):
            temporal_info[0, i, 0] = self.frame_count
            temporal_info[0, i, 1] = detection.get('velocity_x', 0.0)
            temporal_info[0, i, 2] = detection.get('velocity_y', 0.0)
            temporal_info[0, i, 3] = self._calculate_scene_complexity([detection])
            temporal_info[0, i, 4] = detection.get('temporal_consistency', 0.0)
        
        # Apply attention
        with torch.no_grad():
            attended_features = self.temporal_attention(features, temporal_info)
        
        # Update detections with attention weights (simplified)
        for i, detection in enumerate(detections):
            # In a full implementation, you'd use the attention weights
            # to modify detection confidence or features
            detection['attention_weight'] = float(attended_features[0, i, 0])
        
        return detections
    
    def get_temporal_statistics(self) -> Dict:
        """Get comprehensive temporal statistics"""
        return {
            'frame_count': self.frame_count,
            'window_size': self.adaptive_window.get_window_size(),
            'scene_complexity_history': list(self.temporal_smoother.detection_history),
            'confidence_history': list(self.confidence_propagator.confidence_history),
            'motion_history': list(self.confidence_propagator.motion_history)
        }

# Example usage and testing
if __name__ == "__main__":
    # Test the temporal consistency framework
    framework = TemporalConsistencyFramework()
    
    # Simulate some test detections
    test_detections = [
        {
            'bbox': [100, 100, 200, 200],
            'confidence': 0.8,
            'class_id': 0,
            'class_name': 'bag'
        },
        {
            'bbox': [300, 150, 400, 250],
            'confidence': 0.7,
            'class_id': 1,
            'class_name': 'handle'
        }
    ]
    
    # Process frame
    processed_detections = framework.process_frame(test_detections)
    
    print(f"Processed {len(processed_detections)} detections")
    for detection in processed_detections:
        print(f"Detection: {detection}")
    
    # Get temporal statistics
    stats = framework.get_temporal_statistics()
    print(f"Temporal statistics: {stats}")
