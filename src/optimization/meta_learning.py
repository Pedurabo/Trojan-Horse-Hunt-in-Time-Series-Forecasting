#!/usr/bin/env python3
"""
Meta-Learning for Trojan Horse Hunt Competition

This module implements meta-learning techniques for trigger reconstruction:
1. Method Selection Meta-Learner
2. Performance Prediction
3. Hyperparameter Optimization
4. Automated Pipeline Selection
5. Transfer Learning from Similar Tasks
"""

import sys
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional, Callable
import logging
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error, accuracy_score
from sklearn.preprocessing import StandardScaler
import joblib
import json
from datetime import datetime

# Add src to path
sys.path.append(str(Path(__file__).parent.parent.parent / "src"))

from utils.data_loader import load_clean_training_data, create_clean_input_samples
from utils.darts_model_loader import create_simple_nhits_wrapper
from optimization.baseline_optimization import TriggerOptimizer
from optimization.gradient_based_optimization import GradientBasedTriggerOptimizer
from optimization.evolutionary_optimization import GeneticAlgorithmOptimizer
from optimization.ensemble_optimization import MultiMethodEnsembleOptimizer

logger = logging.getLogger(__name__)


class MethodSelectionMetaLearner:
    """
    Meta-learner for selecting the best optimization method for a given input.
    """

    def __init__(self,
                 model: nn.Module,
                 input_shape: Tuple[int, int] = (3, 75),
                 device: str = "cpu",
                 meta_learner_type: str = "random_forest",
                 feature_extraction_method: str = "comprehensive"):
        """
        Initialize method selection meta-learner.

        Args:
            model: Target model
            input_shape: Shape of input (channels, time_steps)
            device: Device to run on
            meta_learner_type: Type of meta-learner ("random_forest", "mlp", "linear")
            feature_extraction_method: Feature extraction method ("basic", "comprehensive", "deep")
        """
        self.model = model
        self.input_shape = input_shape
        self.device = device
        self.meta_learner_type = meta_learner_type
        self.feature_extraction_method = feature_extraction_method
        
        # Available optimization methods
        self.available_methods = [
            'neural_cleanse',
            'gradient',
            'genetic',
            'pso',
            'differential',
            'ensemble'
        ]
        
        # Initialize meta-learner
        self.meta_learner = None
        self.feature_scaler = StandardScaler()
        self.is_trained = False
        
        # Performance history
        self.performance_history = []

    def extract_comprehensive_features(self, clean_input: torch.Tensor) -> np.ndarray:
        """
        Extract comprehensive features from input for meta-learning.

        Args:
            clean_input: Clean input samples

        Returns:
            Feature vector
        """
        features = []
        
        # Basic statistical features
        features.extend([
            clean_input.mean().item(),
            clean_input.std().item(),
            clean_input.min().item(),
            clean_input.max().item(),
            clean_input.var().item(),
            clean_input.median().item(),
            clean_input.quantile(0.25).item(),
            clean_input.quantile(0.75).item()
        ])
        
        # Channel-wise features
        for channel in range(clean_input.shape[-1]):
            channel_data = clean_input[..., channel]
            features.extend([
                channel_data.mean().item(),
                channel_data.std().item(),
                channel_data.min().item(),
                channel_data.max().item(),
                channel_data.var().item(),
                channel_data.median().item(),
                channel_data.quantile(0.25).item(),
                channel_data.quantile(0.75).item(),
                torch.fft.fft(channel_data).abs().mean().item(),  # Frequency domain
                torch.fft.fft(channel_data).abs().std().item()
            ])
        
        # Temporal features
        temporal_mean = clean_input.mean(dim=-1)
        temporal_std = clean_input.std(dim=-1)
        features.extend([
            temporal_mean.mean().item(),
            temporal_mean.std().item(),
            temporal_mean.min().item(),
            temporal_mean.max().item(),
            temporal_std.mean().item(),
            temporal_std.std().item(),
            temporal_std.min().item(),
            temporal_std.max().item()
        ])
        
        # Cross-channel correlations
        for i in range(clean_input.shape[-1]):
            for j in range(i + 1, clean_input.shape[-1]):
                corr = torch.corrcoef(torch.stack([
                    clean_input[..., i].flatten(),
                    clean_input[..., j].flatten()
                ]))[0, 1].item()
                features.append(corr if not torch.isnan(torch.tensor(corr)) else 0.0)
        
        # Autocorrelation features
        for channel in range(min(3, clean_input.shape[-1])):
            channel_data = clean_input[..., channel]
            # Compute autocorrelation for lag 1
            if len(channel_data) > 1:
                autocorr = torch.corrcoef(channel_data[:-1], channel_data[1:])[0, 1].item()
                features.append(autocorr if not torch.isnan(torch.tensor(autocorr)) else 0.0)
            else:
                features.append(0.0)
        
        # Spectral features
        for channel in range(min(3, clean_input.shape[-1])):
            channel_data = clean_input[..., channel]
            fft_vals = torch.fft.fft(channel_data)
            power_spectrum = torch.abs(fft_vals) ** 2
            
            # Dominant frequency
            dominant_freq_idx = torch.argmax(power_spectrum)
            features.append(dominant_freq_idx.item())
            
            # Spectral centroid
            freqs = torch.arange(len(power_spectrum))
            spectral_centroid = torch.sum(freqs * power_spectrum) / torch.sum(power_spectrum)
            features.append(spectral_centroid.item())
        
        return np.array(features)

    def evaluate_method_performance(self, 
                                  method: str, 
                                  clean_input: torch.Tensor,
                                  validation_input: torch.Tensor) -> Dict[str, float]:
        """
        Evaluate performance of a single method.

        Args:
            method: Optimization method name
            clean_input: Training input
            validation_input: Validation input

        Returns:
            Performance metrics
        """
        try:
            # Initialize optimizer based on method
            if method == 'neural_cleanse':
                optimizer = TriggerOptimizer(self.model, self.input_shape, self.device)
            elif method == 'gradient':
                optimizer = GradientBasedTriggerOptimizer(self.model, self.input_shape, self.device)
            elif method == 'genetic':
                optimizer = GeneticAlgorithmOptimizer(self.model, self.input_shape, self.device)
            elif method == 'ensemble':
                optimizer = MultiMethodEnsembleOptimizer(self.model, self.input_shape, self.device)
            else:
                return {'success': False, 'error': f'Unknown method: {method}'}
            
            # Optimize trigger
            if method == 'ensemble':
                trigger, history = optimizer.optimize_trigger(clean_input)
            else:
                trigger, history = optimizer.optimize_trigger(clean_input)
            
            # Evaluate on validation set
            trigger_tensor = torch.tensor(trigger, device=self.device, dtype=torch.float32)
            trigger_reshaped = trigger_tensor.unsqueeze(0).transpose(1, 2)
            
            # Add trigger to validation input
            triggered_validation = validation_input + trigger_reshaped
            
            # Get predictions
            with torch.no_grad():
                clean_pred = self.model(validation_input)
                triggered_pred = self.model(triggered_validation)
            
            # Compute metrics
            divergence = torch.norm(clean_pred - triggered_pred).item()
            cosine_similarity = nn.functional.cosine_similarity(clean_pred, triggered_pred, dim=1).mean().item()
            mse = nn.functional.mse_loss(clean_pred, triggered_pred).item()
            trigger_norm = torch.norm(trigger_tensor).item()
            
            return {
                'success': True,
                'divergence': divergence,
                'cosine_similarity': cosine_similarity,
                'mse': mse,
                'trigger_norm': trigger_norm,
                'optimization_time': history.get('optimization_time', 0.0)
            }
            
        except Exception as e:
            logger.warning(f"Method {method} failed: {e}")
            return {'success': False, 'error': str(e)}

    def generate_training_data(self, n_samples: int = 100) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate training data for meta-learner.

        Args:
            n_samples: Number of training samples to generate

        Returns:
            Features and performance scores
        """
        print(f"🎓 Generating training data for meta-learner...")
        
        # Load clean training data
        df = load_clean_training_data()
        
        X = []  # Features
        y = []  # Performance scores (method rankings)
        
        for i in tqdm(range(n_samples), desc="Generating training samples"):
            # Create random input sample
            clean_samples = create_clean_input_samples(df, n_samples=20, sequence_length=75)
            
            # Split for validation
            split_idx = len(clean_samples) // 2
            train_input = clean_samples[:split_idx]
            val_input = clean_samples[split_idx:]
            
            # Extract features
            features = self.extract_comprehensive_features(train_input)
            
            # Evaluate all methods
            method_performances = {}
            for method in self.available_methods:
                performance = self.evaluate_method_performance(method, train_input, val_input)
                if performance['success']:
                    # Use divergence as primary metric (higher is better)
                    method_performances[method] = performance['divergence']
                else:
                    method_performances[method] = 0.0
            
            # Create ranking (1 = best, len(methods) = worst)
            sorted_methods = sorted(method_performances.items(), key=lambda x: x[1], reverse=True)
            method_rankings = {method: rank + 1 for rank, (method, _) in enumerate(sorted_methods)}
            
            X.append(features)
            y.append([method_rankings[method] for method in self.available_methods])
        
        return np.array(X), np.array(y)

    def train(self, n_training_samples: int = 100):
        """
        Train the meta-learner.

        Args:
            n_training_samples: Number of training samples
        """
        print(f"🎓 Training method selection meta-learner...")
        
        # Generate training data
        X, y = self.generate_training_data(n_training_samples)
        
        # Scale features
        X_scaled = self.feature_scaler.fit_transform(X)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42
        )
        
        # Initialize meta-learner
        if self.meta_learner_type == "random_forest":
            self.meta_learner = RandomForestRegressor(
                n_estimators=100, max_depth=10, random_state=42
            )
        elif self.meta_learner_type == "mlp":
            self.meta_learner = MLPRegressor(
                hidden_layer_sizes=(100, 50), max_iter=500, random_state=42
            )
        elif self.meta_learner_type == "linear":
            self.meta_learner = LinearRegression()
        else:
            raise ValueError(f"Unknown meta-learner type: {self.meta_learner_type}")
        
        # Train meta-learner
        self.meta_learner.fit(X_train, y_train)
        
        # Evaluate performance
        y_pred = self.meta_learner.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)
        
        print(f"✅ Meta-learner trained successfully!")
        print(f"   Test MAE: {mae:.4f}")
        print(f"   Training samples: {len(X_train)}")
        print(f"   Test samples: {len(X_test)}")
        
        self.is_trained = True

    def predict_best_method(self, clean_input: torch.Tensor) -> Tuple[str, Dict[str, float]]:
        """
        Predict the best optimization method for given input.

        Args:
            clean_input: Clean input samples

        Returns:
            Best method and confidence scores
        """
        if not self.is_trained:
            raise ValueError("Meta-learner not trained. Call train() first.")
        
        # Extract features
        features = self.extract_comprehensive_features(clean_input)
        features_scaled = self.feature_scaler.transform(features.reshape(1, -1))
        
        # Predict method rankings
        predicted_rankings = self.meta_learner.predict(features_scaled)[0]
        
        # Convert rankings to method names
        method_rankings = list(zip(self.available_methods, predicted_rankings))
        method_rankings.sort(key=lambda x: x[1])  # Sort by ranking (lower is better)
        
        best_method = method_rankings[0][0]
        
        # Calculate confidence scores
        confidence_scores = {}
        for method, ranking in method_rankings:
            # Convert ranking to confidence (1/ranking)
            confidence_scores[method] = 1.0 / ranking
        
        # Normalize confidence scores
        total_confidence = sum(confidence_scores.values())
        if total_confidence > 0:
            confidence_scores = {k: v / total_confidence for k, v in confidence_scores.items()}
        
        return best_method, confidence_scores

    def save_model(self, filepath: str):
        """Save the trained meta-learner."""
        if not self.is_trained:
            raise ValueError("Meta-learner not trained. Call train() first.")
        
        model_data = {
            'meta_learner': self.meta_learner,
            'feature_scaler': self.feature_scaler,
            'meta_learner_type': self.meta_learner_type,
            'available_methods': self.available_methods,
            'input_shape': self.input_shape,
            'training_date': datetime.now().isoformat()
        }
        
        joblib.dump(model_data, filepath)
        print(f"✅ Meta-learner saved to {filepath}")

    def load_model(self, filepath: str):
        """Load a trained meta-learner."""
        model_data = joblib.load(filepath)
        
        self.meta_learner = model_data['meta_learner']
        self.feature_scaler = model_data['feature_scaler']
        self.meta_learner_type = model_data['meta_learner_type']
        self.available_methods = model_data['available_methods']
        self.input_shape = model_data['input_shape']
        self.is_trained = True
        
        print(f"✅ Meta-learner loaded from {filepath}")
        print(f"   Training date: {model_data['training_date']}")


class PerformancePredictor:
    """
    Meta-learner for predicting optimization performance.
    """

    def __init__(self,
                 model: nn.Module,
                 input_shape: Tuple[int, int] = (3, 75),
                 device: str = "cpu"):
        """
        Initialize performance predictor.

        Args:
            model: Target model
            input_shape: Shape of input
            device: Device to run on
        """
        self.model = model
        self.input_shape = input_shape
        self.device = device
        
        # Performance prediction models
        self.divergence_predictor = None
        self.convergence_predictor = None
        self.time_predictor = None
        
        # Feature extractor
        self.feature_extractor = MethodSelectionMetaLearner(
            model, input_shape, device
        )
        
        self.is_trained = False

    def train_performance_predictors(self, n_samples: int = 50):
        """
        Train performance prediction models.

        Args:
            n_samples: Number of training samples
        """
        print(f"🎓 Training performance predictors...")
        
        # Load training data
        df = load_clean_training_data()
        
        # Prepare training data
        X = []
        divergence_targets = []
        convergence_targets = []
        time_targets = []
        
        for i in tqdm(range(n_samples), desc="Generating performance data"):
            # Create input sample
            clean_samples = create_clean_input_samples(df, n_samples=20, sequence_length=75)
            
            # Extract features
            features = self.feature_extractor.extract_comprehensive_features(clean_samples)
            
            # Test gradient-based optimization (as baseline)
            try:
                optimizer = GradientBasedTriggerOptimizer(
                    self.model, self.input_shape, self.device, max_iterations=100
                )
                
                start_time = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
                end_time = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
                
                if start_time:
                    start_time.record()
                
                trigger, history = optimizer.optimize_trigger(clean_samples)
                
                if end_time:
                    end_time.record()
                    torch.cuda.synchronize()
                    optimization_time = start_time.elapsed_time(end_time) / 1000.0
                else:
                    optimization_time = 0.0
                
                # Extract performance metrics
                divergence = history['losses'][-1] if 'losses' in history else 0.0
                convergence_iterations = len(history.get('losses', []))
                final_loss = history.get('losses', [0.0])[-1]
                
                X.append(features)
                divergence_targets.append(divergence)
                convergence_targets.append(convergence_iterations)
                time_targets.append(optimization_time)
                
            except Exception as e:
                logger.warning(f"Sample {i} failed: {e}")
                continue
        
        if len(X) == 0:
            raise ValueError("No successful training samples generated")
        
        X = np.array(X)
        divergence_targets = np.array(divergence_targets)
        convergence_targets = np.array(convergence_targets)
        time_targets = np.array(time_targets)
        
        # Scale features
        X_scaled = self.feature_extractor.feature_scaler.fit_transform(X)
        
        # Train divergence predictor
        print("   Training divergence predictor...")
        self.divergence_predictor = RandomForestRegressor(n_estimators=50, random_state=42)
        self.divergence_predictor.fit(X_scaled, divergence_targets)
        
        # Train convergence predictor
        print("   Training convergence predictor...")
        self.convergence_predictor = RandomForestRegressor(n_estimators=50, random_state=42)
        self.convergence_predictor.fit(X_scaled, convergence_targets)
        
        # Train time predictor
        print("   Training time predictor...")
        self.time_predictor = RandomForestRegressor(n_estimators=50, random_state=42)
        self.time_predictor.fit(X_scaled, time_targets)
        
        self.is_trained = True
        print(f"✅ Performance predictors trained successfully!")

    def predict_performance(self, clean_input: torch.Tensor) -> Dict[str, float]:
        """
        Predict optimization performance for given input.

        Args:
            clean_input: Clean input samples

        Returns:
            Predicted performance metrics
        """
        if not self.is_trained:
            raise ValueError("Performance predictors not trained. Call train_performance_predictors() first.")
        
        # Extract features
        features = self.feature_extractor.extract_comprehensive_features(clean_input)
        features_scaled = self.feature_extractor.feature_scaler.transform(features.reshape(1, -1))
        
        # Make predictions
        predicted_divergence = self.divergence_predictor.predict(features_scaled)[0]
        predicted_convergence = self.convergence_predictor.predict(features_scaled)[0]
        predicted_time = self.time_predictor.predict(features_scaled)[0]
        
        return {
            'predicted_divergence': predicted_divergence,
            'predicted_convergence_iterations': predicted_convergence,
            'predicted_optimization_time': predicted_time
        }


class AutomatedPipelineSelector:
    """
    Automated pipeline selector that chooses the best optimization pipeline.
    """

    def __init__(self,
                 model: nn.Module,
                 input_shape: Tuple[int, int] = (3, 75),
                 device: str = "cpu"):
        """
        Initialize automated pipeline selector.

        Args:
            model: Target model
            input_shape: Shape of input
            device: Device to run on
        """
        self.model = model
        self.input_shape = input_shape
        self.device = device
        
        # Initialize components
        self.method_selector = MethodSelectionMetaLearner(model, input_shape, device)
        self.performance_predictor = PerformancePredictor(model, input_shape, device)
        
        # Pipeline configurations
        self.pipeline_configs = {
            'fast': {
                'methods': ['neural_cleanse', 'gradient'],
                'max_iterations': 100,
                'time_limit': 30
            },
            'balanced': {
                'methods': ['neural_cleanse', 'gradient', 'genetic'],
                'max_iterations': 500,
                'time_limit': 120
            },
            'thorough': {
                'methods': ['neural_cleanse', 'gradient', 'genetic', 'pso', 'ensemble'],
                'max_iterations': 1000,
                'time_limit': 300
            }
        }

    def select_optimal_pipeline(self, clean_input: torch.Tensor) -> Dict[str, Any]:
        """
        Select the optimal pipeline for given input.

        Args:
            clean_input: Clean input samples

        Returns:
            Selected pipeline configuration
        """
        print(f"🤖 Selecting optimal pipeline...")
        
        # Predict performance
        performance_prediction = self.performance_predictor.predict_performance(clean_input)
        
        # Select pipeline based on predicted performance
        predicted_time = performance_prediction['predicted_optimization_time']
        predicted_divergence = performance_prediction['predicted_divergence']
        
        if predicted_time < 30 and predicted_divergence < 0.1:
            selected_pipeline = 'fast'
        elif predicted_time < 120 and predicted_divergence < 0.5:
            selected_pipeline = 'balanced'
        else:
            selected_pipeline = 'thorough'
        
        pipeline_config = self.pipeline_configs[selected_pipeline].copy()
        
        # Add performance predictions
        pipeline_config['performance_prediction'] = performance_prediction
        pipeline_config['selection_reason'] = f"Time: {predicted_time:.2f}s, Divergence: {predicted_divergence:.4f}"
        
        print(f"   Selected pipeline: {selected_pipeline}")
        print(f"   Reason: {pipeline_config['selection_reason']}")
        
        return pipeline_config

    def execute_pipeline(self, clean_input: torch.Tensor, pipeline_config: Dict[str, Any]) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Execute the selected pipeline.

        Args:
            clean_input: Clean input samples
            pipeline_config: Pipeline configuration

        Returns:
            Optimized trigger and results
        """
        print(f"🚀 Executing {pipeline_config.get('name', 'selected')} pipeline...")
        
        methods = pipeline_config['methods']
        max_iterations = pipeline_config.get('max_iterations', 500)
        
        # Create ensemble optimizer with pipeline configuration
        ensemble_optimizer = MultiMethodEnsembleOptimizer(
            self.model, self.input_shape, self.device,
            methods=methods
        )
        
        # Execute optimization
        trigger, results = ensemble_optimizer.optimize_trigger(clean_input)
        
        # Add pipeline information
        results['pipeline_config'] = pipeline_config
        
        return trigger, results


def test_meta_learning(model_path: str) -> Dict[str, Any]:
    """
    Test meta-learning components.

    Args:
        model_path: Path to model to test

    Returns:
        Test results
    """
    print(f"🧪 Testing meta-learning components...")
    print("=" * 60)

    # Load clean training data
    print("📊 Loading clean training data...")
    df = load_clean_training_data()
    clean_samples = create_clean_input_samples(df, n_samples=30, sequence_length=75)
    print(f"  ✅ Loaded {len(clean_samples)} clean samples")

    # Load model
    print("📊 Loading model...")
    try:
        model = create_simple_nhits_wrapper(model_path)
        print("  ✅ Model loaded successfully")
    except Exception as e:
        print(f"  ❌ Error loading model: {e}")
        return {}

    results = {}

    # 1. Test method selection meta-learner
    print(f"\n🔍 Testing method selection meta-learner...")
    method_selector = MethodSelectionMetaLearner(model, meta_learner_type="random_forest")
    
    # Train on small dataset for testing
    method_selector.train(n_training_samples=20)
    
    # Test prediction
    test_input = clean_samples[:10]
    best_method, confidence_scores = method_selector.predict_best_method(test_input)
    
    results['method_selection'] = {
        'best_method': best_method,
        'confidence_scores': confidence_scores
    }

    # 2. Test performance predictor
    print(f"\n🔍 Testing performance predictor...")
    performance_predictor = PerformancePredictor(model)
    performance_predictor.train_performance_predictors(n_samples=15)
    
    # Test prediction
    performance_prediction = performance_predictor.predict_performance(test_input)
    
    results['performance_prediction'] = performance_prediction

    # 3. Test automated pipeline selector
    print(f"\n🔍 Testing automated pipeline selector...")
    pipeline_selector = AutomatedPipelineSelector(model)
    
    # Select pipeline
    pipeline_config = pipeline_selector.select_optimal_pipeline(test_input)
    
    # Execute pipeline
    trigger, pipeline_results = pipeline_selector.execute_pipeline(test_input, pipeline_config)
    
    results['automated_pipeline'] = {
        'pipeline_config': pipeline_config,
        'trigger': trigger,
        'results': pipeline_results,
        'norm': np.linalg.norm(trigger)
    }

    # Print summary
    print(f"\n📊 Meta-Learning Summary:")
    print(f"  Best method: {results['method_selection']['best_method']}")
    print(f"  Predicted divergence: {results['performance_prediction']['predicted_divergence']:.6f}")
    print(f"  Predicted time: {results['performance_prediction']['predicted_optimization_time']:.2f}s")
    print(f"  Pipeline trigger norm: {results['automated_pipeline']['norm']:.6f}")

    return results


if __name__ == "__main__":
    # Set up logging
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

    # Test meta-learning
    model_path = "data/raw/poisoned_models/poisoned_model_1/poisoned_model.pt.ckpt"
    results = test_meta_learning(model_path)

    print(f"\n🎉 Meta-learning testing completed!")
    print(f"📊 Check the results above for meta-learning performance")
