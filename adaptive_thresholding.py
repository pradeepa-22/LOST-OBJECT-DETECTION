"""
Adaptive Confidence Thresholding System
=======================================

This module implements intelligent adaptive confidence thresholding that:

1. Dynamically adjusts confidence thresholds based on scene complexity
2. Adapts to different lighting conditions and motion patterns
3. Uses machine learning to predict optimal thresholds
4. Implements context-aware detection strategies
5. Provides real-time threshold optimization

Technical Contributions:
- Scene complexity analysis algorithms
- Adaptive threshold learning mechanisms
- Context-aware detection strategies
- Real-time threshold optimization
- Multi-factor threshold adjustment
"""

import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import deque
from typing import List, Dict, Tuple, Optional
import math
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import joblib

class SceneComplexityAnalyzer:
    """
    Analyzes scene complexity to determine appropriate confidence thresholds
    """
    
    def __init__(self, history_length=20):
        self.history_length = history_length
        self.complexity_history = deque(maxlen=history_length)
        
    def analyze_scene(self, frame: np.ndarray, detections: List[Dict]) -> Dict:
        """
        Analyze scene complexity from frame and detections
        
        Args:
            frame: Input video frame
            detections: Current detections
            
        Returns:
            Dictionary containing complexity metrics
        """
        # Convert to grayscale for analysis
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Calculate various complexity metrics
        metrics = {}
        
        # 1. Edge density (texture complexity)
        edges = cv2.Canny(gray, 50, 150)
        metrics['edge_density'] = np.sum(edges > 0) / (frame.shape[0] * frame.shape[1])
        
        # 2. Gradient variance (local complexity)
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        metrics['gradient_variance'] = np.var(gradient_magnitude)
        
        # 3. Brightness variance (lighting complexity)
        metrics['brightness_variance'] = np.var(gray)
        metrics['brightness_mean'] = np.mean(gray)
        
        # 4. Detection density
        metrics['detection_density'] = len(detections) / (frame.shape[0] * frame.shape[1] / 10000)
        
        # 5. Detection confidence variance
        if detections:
            confidences = [d.get('confidence', 0.0) for d in detections]
            metrics['confidence_variance'] = np.var(confidences)
            metrics['confidence_mean'] = np.mean(confidences)
        else:
            metrics['confidence_variance'] = 0.0
            metrics['confidence_mean'] = 0.0
        
        # 6. Bounding box size diversity
        if detections:
            bbox_areas = []
            for detection in detections:
                bbox = detection.get('bbox', [0, 0, 0, 0])
                if len(bbox) == 4:
                    area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
                    bbox_areas.append(area)
            
            if bbox_areas:
                metrics['bbox_size_variance'] = np.var(bbox_areas)
                metrics['bbox_size_mean'] = np.mean(bbox_areas)
            else:
                metrics['bbox_size_variance'] = 0.0
                metrics['bbox_size_mean'] = 0.0
        else:
            metrics['bbox_size_variance'] = 0.0
            metrics['bbox_size_mean'] = 0.0
        
        # Calculate overall complexity score
        complexity_score = self._calculate_complexity_score(metrics)
        metrics['overall_complexity'] = complexity_score
        
        # Update history
        self.complexity_history.append(metrics)
        
        return metrics
    
    def _calculate_complexity_score(self, metrics: Dict) -> float:
        """Calculate overall scene complexity score"""
        # Normalize individual metrics
        edge_score = min(1.0, metrics['edge_density'] * 10)
        gradient_score = min(1.0, metrics['gradient_variance'] / 1000)
        brightness_score = min(1.0, metrics['brightness_variance'] / 1000)
        detection_score = min(1.0, metrics['detection_density'] * 2)
        confidence_score = min(1.0, metrics['confidence_variance'] * 5)
        bbox_score = min(1.0, metrics['bbox_size_variance'] / 10000)
        
        # Weighted combination
        complexity = (0.2 * edge_score + 
                    0.2 * gradient_score + 
                    0.15 * brightness_score + 
                    0.15 * detection_score + 
                    0.15 * confidence_score + 
                    0.15 * bbox_score)
        
        return complexity
    
    def get_average_complexity(self) -> float:
        """Get average complexity over recent frames"""
        if not self.complexity_history:
            return 0.5  # Default moderate complexity
        
        complexities = [metrics['overall_complexity'] for metrics in self.complexity_history]
        return np.mean(complexities)

class MotionPatternAnalyzer:
    """
    Analyzes motion patterns to adjust thresholds accordingly
    """
    
    def __init__(self, history_length=15):
        self.history_length = history_length
        self.motion_history = deque(maxlen=history_length)
        self.velocity_history = deque(maxlen=history_length)
        
    def analyze_motion(self, detections: List[Dict], 
                      previous_detections: Optional[List[Dict]] = None) -> Dict:
        """
        Analyze motion patterns from detections
        
        Args:
            detections: Current frame detections
            previous_detections: Previous frame detections
            
        Returns:
            Dictionary containing motion metrics
        """
        metrics = {}
        
        if previous_detections is None:
            # No previous frame - assume no motion
            metrics['motion_magnitude'] = 0.0
            metrics['motion_direction'] = 0.0
            metrics['motion_consistency'] = 1.0
            metrics['motion_variance'] = 0.0
        else:
            # Calculate motion between frames
            motion_vectors = self._calculate_motion_vectors(detections, previous_detections)
            
            if motion_vectors:
                # Calculate motion statistics
                magnitudes = [mv['magnitude'] for mv in motion_vectors]
                directions = [mv['direction'] for mv in motion_vectors]
                
                metrics['motion_magnitude'] = np.mean(magnitudes)
                metrics['motion_direction'] = np.mean(directions)
                metrics['motion_variance'] = np.var(magnitudes)
                
                # Motion consistency (how similar are motion vectors)
                if len(magnitudes) > 1:
                    metrics['motion_consistency'] = 1.0 - np.var(magnitudes) / (np.mean(magnitudes) + 1e-6)
                else:
                    metrics['motion_consistency'] = 1.0
            else:
                metrics['motion_magnitude'] = 0.0
                metrics['motion_direction'] = 0.0
                metrics['motion_consistency'] = 1.0
                metrics['motion_variance'] = 0.0
        
        # Update history
        self.motion_history.append(metrics)
        self.velocity_history.append(metrics['motion_magnitude'])
        
        return metrics
    
    def _calculate_motion_vectors(self, current: List[Dict], 
                                previous: List[Dict]) -> List[Dict]:
        """Calculate motion vectors between detections"""
        motion_vectors = []
        
        for curr_det in current:
            curr_bbox = curr_det.get('bbox', [0, 0, 0, 0])
            curr_center = ((curr_bbox[0] + curr_bbox[2]) / 2, 
                          (curr_bbox[1] + curr_bbox[3]) / 2)
            
            # Find best matching detection in previous frame
            best_match = None
            best_iou = 0
            
            for prev_det in previous:
                prev_bbox = prev_det.get('bbox', [0, 0, 0, 0])
                iou = self._calculate_iou(curr_bbox, prev_bbox)
                
                if iou > best_iou and iou > 0.1:  # Minimum overlap
                    best_iou = iou
                    best_match = prev_det
            
            if best_match:
                prev_bbox = best_match.get('bbox', [0, 0, 0, 0])
                prev_center = ((prev_bbox[0] + prev_bbox[2]) / 2, 
                              (prev_bbox[1] + prev_bbox[3]) / 2)
                
                dx = curr_center[0] - prev_center[0]
                dy = curr_center[1] - prev_center[1]
                magnitude = math.sqrt(dx*dx + dy*dy)
                direction = math.atan2(dy, dx)
                
                motion_vectors.append({
                    'magnitude': magnitude,
                    'direction': direction,
                    'dx': dx,
                    'dy': dy
                })
        
        return motion_vectors
    
    def _calculate_iou(self, bbox1: List, bbox2: List) -> float:
        """Calculate Intersection over Union"""
        if len(bbox1) != 4 or len(bbox2) != 4:
            return 0.0
        
        x1_1, y1_1, x2_1, y2_1 = bbox1
        x1_2, y1_2, x2_2, y2_2 = bbox2
        
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)
        
        if x2_i <= x1_i or y2_i <= y1_i:
            return 0.0
        
        intersection = (x2_i - x1_i) * (y2_i - y1_i)
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def get_average_motion(self) -> float:
        """Get average motion magnitude over recent frames"""
        if not self.velocity_history:
            return 0.0
        
        return np.mean(list(self.velocity_history))

class ThresholdLearningModel(nn.Module):
    """
    Neural network model for learning optimal confidence thresholds
    """
    
    def __init__(self, input_dim=10, hidden_dim=64):
        super(ThresholdLearningModel, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        # Feature extraction layers
        self.feature_extractor = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        
        # Threshold prediction heads
        self.confidence_head = nn.Linear(hidden_dim, 1)
        self.iou_head = nn.Linear(hidden_dim, 1)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize network weights"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        """Forward pass"""
        features = self.feature_extractor(x)
        
        confidence_threshold = torch.sigmoid(self.confidence_head(features))
        iou_threshold = torch.sigmoid(self.iou_head(features))
        
        return confidence_threshold, iou_threshold

class AdaptiveThresholdManager:
    """
    Main adaptive threshold management system
    """
    
    def __init__(self, device='cpu', learning_rate=0.001):
        self.device = device
        
        # Initialize analyzers
        self.scene_analyzer = SceneComplexityAnalyzer()
        self.motion_analyzer = MotionPatternAnalyzer()
        
        # Initialize learning model
        self.threshold_model = ThresholdLearningModel().to(device)
        self.optimizer = torch.optim.Adam(self.threshold_model.parameters(), lr=learning_rate)
        
        # Initialize traditional threshold predictors
        self.rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
        self.scaler = StandardScaler()
        self.is_trained = False
        
        # Threshold history for learning
        self.threshold_history = deque(maxlen=100)
        self.performance_history = deque(maxlen=100)
        
        # Current thresholds
        self.current_conf_threshold = 0.5
        self.current_iou_threshold = 0.5
        
        # Threshold bounds
        self.min_conf_threshold = 0.1
        self.max_conf_threshold = 0.9
        self.min_iou_threshold = 0.1
        self.max_iou_threshold = 0.9
        
    def update_thresholds(self, frame: np.ndarray, detections: List[Dict],
                         previous_detections: Optional[List[Dict]] = None,
                         ground_truth: Optional[List[Dict]] = None) -> Dict:
        """
        Update adaptive thresholds based on current scene
        
        Args:
            frame: Current video frame
            detections: Current detections
            previous_detections: Previous frame detections
            ground_truth: Optional ground truth for learning
            
        Returns:
            Dictionary containing updated thresholds and metrics
        """
        # Analyze scene complexity
        scene_metrics = self.scene_analyzer.analyze_scene(frame, detections)
        
        # Analyze motion patterns
        motion_metrics = self.motion_analyzer.analyze_motion(detections, previous_detections)
        
        # Combine metrics for threshold prediction
        combined_metrics = self._combine_metrics(scene_metrics, motion_metrics)
        
        # Predict thresholds using multiple methods
        thresholds = self._predict_thresholds(combined_metrics)
        
        # Update current thresholds
        self.current_conf_threshold = thresholds['confidence']
        self.current_iou_threshold = thresholds['iou']
        
        # Learn from performance if ground truth is available
        if ground_truth is not None:
            self._learn_from_performance(detections, ground_truth, combined_metrics)
        
        # Store history
        self.threshold_history.append({
            'confidence': self.current_conf_threshold,
            'iou': self.current_iou_threshold,
            'scene_complexity': scene_metrics['overall_complexity'],
            'motion_magnitude': motion_metrics['motion_magnitude']
        })
        
        return {
            'confidence_threshold': self.current_conf_threshold,
            'iou_threshold': self.current_iou_threshold,
            'scene_metrics': scene_metrics,
            'motion_metrics': motion_metrics,
            'prediction_method': thresholds['method']
        }
    
    def _combine_metrics(self, scene_metrics: Dict, motion_metrics: Dict) -> np.ndarray:
        """Combine scene and motion metrics into feature vector"""
        features = np.array([
            scene_metrics['overall_complexity'],
            scene_metrics['edge_density'],
            scene_metrics['gradient_variance'],
            scene_metrics['brightness_variance'],
            scene_metrics['detection_density'],
            scene_metrics['confidence_variance'],
            motion_metrics['motion_magnitude'],
            motion_metrics['motion_consistency'],
            motion_metrics['motion_variance'],
            len(scene_metrics.get('detection_density', 0))  # Number of detections
        ])
        
        return features
    
    def _predict_thresholds(self, features: np.ndarray) -> Dict:
        """Predict optimal thresholds using multiple methods"""
        # Method 1: Rule-based approach
        rule_based_thresholds = self._rule_based_prediction(features)
        
        # Method 2: Machine learning approach
        ml_thresholds = self._ml_prediction(features)
        
        # Method 3: Neural network approach
        nn_thresholds = self._nn_prediction(features)
        
        # Combine predictions (ensemble)
        final_thresholds = self._ensemble_prediction(
            rule_based_thresholds, ml_thresholds, nn_thresholds
        )
        
        return final_thresholds
    
    def _rule_based_prediction(self, features: np.ndarray) -> Dict:
        """Rule-based threshold prediction"""
        complexity = features[0]
        motion_magnitude = features[6]
        detection_density = features[4]
        
        # Base thresholds
        base_conf = 0.5
        base_iou = 0.5
        
        # Adjust based on complexity
        if complexity > 0.7:  # High complexity
            conf_threshold = base_conf + 0.1
            iou_threshold = base_iou - 0.1
        elif complexity < 0.3:  # Low complexity
            conf_threshold = base_conf - 0.1
            iou_threshold = base_iou + 0.1
        else:  # Medium complexity
            conf_threshold = base_conf
            iou_threshold = base_iou
        
        # Adjust based on motion
        if motion_magnitude > 5.0:  # High motion
            conf_threshold += 0.05
            iou_threshold -= 0.05
        elif motion_magnitude < 1.0:  # Low motion
            conf_threshold -= 0.05
            iou_threshold += 0.05
        
        # Adjust based on detection density
        if detection_density > 0.5:  # Many detections
            conf_threshold += 0.1
        elif detection_density < 0.1:  # Few detections
            conf_threshold -= 0.1
        
        # Clamp to bounds
        conf_threshold = np.clip(conf_threshold, self.min_conf_threshold, self.max_conf_threshold)
        iou_threshold = np.clip(iou_threshold, self.min_iou_threshold, self.max_iou_threshold)
        
        return {
            'confidence': conf_threshold,
            'iou': iou_threshold,
            'method': 'rule_based'
        }
    
    def _ml_prediction(self, features: np.ndarray) -> Dict:
        """Machine learning-based threshold prediction"""
        if not self.is_trained:
            # Use rule-based as fallback
            return self._rule_based_prediction(features)
        
        try:
            # Scale features
            features_scaled = self.scaler.transform(features.reshape(1, -1))
            
            # Predict thresholds
            conf_pred = self.rf_model.predict(features_scaled)[0]
            iou_pred = conf_pred * 0.8  # Simple relationship
            
            # Clamp to bounds
            conf_pred = np.clip(conf_pred, self.min_conf_threshold, self.max_conf_threshold)
            iou_pred = np.clip(iou_pred, self.min_iou_threshold, self.max_iou_threshold)
            
            return {
                'confidence': conf_pred,
                'iou': iou_pred,
                'method': 'ml'
            }
        except:
            # Fallback to rule-based
            return self._rule_based_prediction(features)
    
    def _nn_prediction(self, features: np.ndarray) -> Dict:
        """Neural network-based threshold prediction"""
        try:
            # Convert to tensor
            features_tensor = torch.FloatTensor(features).unsqueeze(0).to(self.device)
            
            # Predict thresholds
            with torch.no_grad():
                conf_pred, iou_pred = self.threshold_model(features_tensor)
            
            # Convert to numpy and clamp
            conf_pred = conf_pred.cpu().numpy()[0][0]
            iou_pred = iou_pred.cpu().numpy()[0][0]
            
            conf_pred = np.clip(conf_pred, self.min_conf_threshold, self.max_conf_threshold)
            iou_pred = np.clip(iou_pred, self.min_iou_threshold, self.max_iou_threshold)
            
            return {
                'confidence': conf_pred,
                'iou': iou_pred,
                'method': 'neural_network'
            }
        except:
            # Fallback to rule-based
            return self._rule_based_prediction(features)
    
    def _ensemble_prediction(self, rule_based: Dict, ml: Dict, nn: Dict) -> Dict:
        """Combine predictions from multiple methods"""
        # Weighted combination
        weights = {'rule_based': 0.4, 'ml': 0.3, 'nn': 0.3}
        
        conf_threshold = (weights['rule_based'] * rule_based['confidence'] +
                         weights['ml'] * ml['confidence'] +
                         weights['nn'] * nn['confidence'])
        
        iou_threshold = (weights['rule_based'] * rule_based['iou'] +
                        weights['ml'] * ml['iou'] +
                        weights['nn'] * nn['iou'])
        
        # Determine which method contributed most
        if weights['rule_based'] > 0.5:
            method = 'rule_based'
        elif weights['ml'] > weights['nn']:
            method = 'ml'
        else:
            method = 'neural_network'
        
        return {
            'confidence': conf_threshold,
            'iou': iou_threshold,
            'method': f'ensemble_{method}'
        }
    
    def _learn_from_performance(self, detections: List[Dict], 
                               ground_truth: List[Dict], 
                               features: np.ndarray):
        """Learn from detection performance"""
        # Calculate performance metrics
        precision, recall, f1 = self._calculate_performance_metrics(detections, ground_truth)
        
        # Store performance
        self.performance_history.append({
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'features': features.copy()
        })
        
        # Train models if we have enough data
        if len(self.performance_history) >= 20:
            self._train_models()
    
    def _calculate_performance_metrics(self, detections: List[Dict], 
                                     ground_truth: List[Dict]) -> Tuple[float, float, float]:
        """Calculate precision, recall, and F1 score"""
        if not detections or not ground_truth:
            return 0.0, 0.0, 0.0
        
        # Simple IoU-based matching
        true_positives = 0
        false_positives = 0
        false_negatives = len(ground_truth)
        
        for detection in detections:
            detection_bbox = detection.get('bbox', [0, 0, 0, 0])
            best_iou = 0
            
            for gt in ground_truth:
                gt_bbox = gt.get('bbox', [0, 0, 0, 0])
                iou = self._calculate_iou(detection_bbox, gt_bbox)
                best_iou = max(best_iou, iou)
            
            if best_iou > 0.5:  # IoU threshold
                true_positives += 1
                false_negatives -= 1
            else:
                false_positives += 1
        
        # Calculate metrics
        precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
        recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        return precision, recall, f1
    
    def _calculate_iou(self, bbox1: List, bbox2: List) -> float:
        """Calculate Intersection over Union"""
        if len(bbox1) != 4 or len(bbox2) != 4:
            return 0.0
        
        x1_1, y1_1, x2_1, y2_1 = bbox1
        x1_2, y1_2, x2_2, y2_2 = bbox2
        
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)
        
        if x2_i <= x1_i or y2_i <= y1_i:
            return 0.0
        
        intersection = (x2_i - x1_i) * (y2_i - y1_i)
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def _train_models(self):
        """Train machine learning models"""
        if len(self.performance_history) < 20:
            return
        
        # Prepare training data
        X = np.array([entry['features'] for entry in self.performance_history])
        y_conf = np.array([entry['f1'] for entry in self.performance_history])  # Use F1 as target
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Train Random Forest
        self.rf_model.fit(X_scaled, y_conf)
        self.is_trained = True
        
        print(f"Trained adaptive threshold models on {len(self.performance_history)} samples")
    
    def get_current_thresholds(self) -> Dict:
        """Get current threshold values"""
        return {
            'confidence_threshold': self.current_conf_threshold,
            'iou_threshold': self.current_iou_threshold
        }
    
    def get_threshold_statistics(self) -> Dict:
        """Get threshold statistics and history"""
        if not self.threshold_history:
            return {}
        
        confidences = [entry['confidence'] for entry in self.threshold_history]
        ious = [entry['iou'] for entry in self.threshold_history]
        
        return {
            'confidence_stats': {
                'mean': np.mean(confidences),
                'std': np.std(confidences),
                'min': np.min(confidences),
                'max': np.max(confidences)
            },
            'iou_stats': {
                'mean': np.mean(ious),
                'std': np.std(ious),
                'min': np.min(ious),
                'max': np.max(ious)
            },
            'scene_complexity': self.scene_analyzer.get_average_complexity(),
            'motion_level': self.motion_analyzer.get_average_motion(),
            'total_samples': len(self.threshold_history)
        }
    
    def save_model(self, filepath: str):
        """Save trained models"""
        if self.is_trained:
            joblib.dump({
                'rf_model': self.rf_model,
                'scaler': self.scaler,
                'is_trained': self.is_trained
            }, filepath)
            print(f"Saved adaptive threshold model to {filepath}")
    
    def load_model(self, filepath: str):
        """Load trained models"""
        try:
            data = joblib.load(filepath)
            self.rf_model = data['rf_model']
            self.scaler = data['scaler']
            self.is_trained = data['is_trained']
            print(f"Loaded adaptive threshold model from {filepath}")
        except Exception as e:
            print(f"Failed to load model: {e}")

# Example usage and testing
if __name__ == "__main__":
    # Test the adaptive threshold system
    threshold_manager = AdaptiveThresholdManager()
    
    # Create a test frame
    test_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    
    # Simulate some test detections
    test_detections = [
        {
            'bbox': [100, 100, 200, 200],
            'confidence': 0.8,
            'class_id': 0
        },
        {
            'bbox': [300, 150, 400, 250],
            'confidence': 0.6,
            'class_id': 1
        }
    ]
    
    # Update thresholds
    result = threshold_manager.update_thresholds(test_frame, test_detections)
    
    print(f"Updated thresholds: {result}")
    
    # Get statistics
    stats = threshold_manager.get_threshold_statistics()
    print(f"Threshold statistics: {stats}")
