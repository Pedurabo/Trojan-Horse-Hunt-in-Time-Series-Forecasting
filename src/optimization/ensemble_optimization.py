#!/usr/bin/env python3
"""
Ensemble Optimization for Trojan Horse Hunt Competition

This module implements ensemble methods and meta-learning for trigger reconstruction:
1. Multi-Method Ensemble
2. Adaptive Weighting
3. Cross-Validation Ensemble
4. Meta-Learning for Method Selection
5. Performance-Based Weighting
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
from sklearn.model_selection import KFold
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
import joblib

# Add src to path
sys.path.append(str(Path(__file__).parent.parent.parent / "src"))

from utils.data_loader import load_clean_training_data, create_clean_input_samples
from utils.darts_model_loader import create_simple_nhits_wrapper
from optimization.baseline_optimization import TriggerOptimizer
from optimization.gradient_based_optimization import (
    GradientBasedTriggerOptimizer, 
    AdversarialTriggerOptimizer, 
    AdaptiveTriggerOptimizer
)
from optimization.evolutionary_optimization import (
    GeneticAlgorithmOptimizer,
    ParticleSwarmOptimizer,
    DifferentialEvolutionOptimizer
)

logger = logging.getLogger(__name__)


class MultiMethodEnsembleOptimizer:
    """
    Multi-method ensemble optimizer that combines different optimization strategies.
    """

    def __init__(self,
                 model: nn.Module,
                 input_shape: Tuple[int, int] = (3, 75),
                 device: str = "cpu",
                 methods: List[str] = None,
                 weights: List[float] = None):
        """
        Initialize multi-method ensemble optimizer.

        Args:
            model: Target model
            input_shape: Shape of input (channels, time_steps)
            device: Device to run on
            methods: List of optimization methods to use
            weights: Weights for each method (if None, equal weights)
        """
        self.model = model
        self.input_shape = input_shape
        self.device = device
        
        # Default methods if none specified
        if methods is None:
            methods = ['neural_cleanse', 'gradient', 'genetic', 'pso']
        
        self.methods = methods
        
        # Equal weights if none specified
        if weights is None:
            weights = [1.0 / len(methods)] * len(methods)
        
        self.weights = weights
        
        # Initialize optimizers
        self.optimizers = {}
        self._initialize_optimizers()

    def _initialize_optimizers(self):
        """Initialize all optimization methods."""
        for method in self.methods:
            if method == 'neural_cleanse':
                self.optimizers[method] = TriggerOptimizer(
                    self.model, self.input_shape, self.device
                )
            elif method == 'gradient':
                self.optimizers[method] = GradientBasedTriggerOptimizer(
                    self.model, self.input_shape, self.device
                )
            elif method == 'adversarial':
                self.optimizers[method] = AdversarialTriggerOptimizer(
                    self.model, self.input_shape, self.device
                )
            elif method == 'genetic':
                self.optimizers[method] = GeneticAlgorithmOptimizer(
                    self.model, self.input_shape, self.device
                )
            elif method == 'pso':
                self.optimizers[method] = ParticleSwarmOptimizer(
                    self.model, self.input_shape, self.device
                )
            elif method == 'differential':
                self.optimizers[method] = DifferentialEvolutionOptimizer(
                    self.model, self.input_shape, self.device
                )
            else:
                raise ValueError(f"Unknown method: {method}")

    def optimize_trigger(self, clean_input: torch.Tensor) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Optimize trigger using ensemble of methods.

        Args:
            clean_input: Clean input samples

        Returns:
            Ensemble trigger and optimization results
        """
        print(f"🔄 Starting multi-method ensemble optimization...")
        print(f"   Methods: {', '.join(self.methods)}")
        print(f"   Weights: {self.weights}")

        results = {}
        triggers = []

        # Run each optimization method
        for i, method in enumerate(self.methods):
            print(f"\n📊 Running {method.upper()} optimization...")
            
            try:
                optimizer = self.optimizers[method]
                
                if method == 'neural_cleanse':
                    trigger, history = optimizer.optimize_trigger(clean_input)
                elif method == 'gradient':
                    trigger, history = optimizer.optimize_trigger(clean_input)
                elif method == 'adversarial':
                    trigger = optimizer.optimize_trigger(clean_input, method="pgd")
                    history = {'method': 'adversarial'}
                elif method in ['genetic', 'pso', 'differential']:
                    trigger, history = optimizer.optimize_trigger(clean_input)
                else:
                    continue

                triggers.append(trigger)
                results[method] = {
                    'trigger': trigger,
                    'history': history,
                    'norm': np.linalg.norm(trigger),
                    'weight': self.weights[i]
                }
                
                print(f"   ✅ {method.upper()} completed: norm = {results[method]['norm']:.6f}")
                
            except Exception as e:
                print(f"   ❌ {method.upper()} failed: {e}")
                continue

        if not triggers:
            raise ValueError("No optimization methods succeeded")

        # Create weighted ensemble
        ensemble_trigger = np.zeros(self.input_shape)
        total_weight = 0
        
        for method, result in results.items():
            weight = result['weight']
            ensemble_trigger += weight * result['trigger']
            total_weight += weight

        if total_weight > 0:
            ensemble_trigger /= total_weight

        results['ensemble'] = {
            'trigger': ensemble_trigger,
            'norm': np.linalg.norm(ensemble_trigger),
            'methods_used': list(results.keys())
        }

        print(f"\n📈 Ensemble Results:")
        print(f"   Ensemble norm: {results['ensemble']['norm']:.6f}")
        print(f"   Methods used: {', '.join(results['ensemble']['methods_used'])}")

        return ensemble_trigger, results


class AdaptiveWeightingOptimizer:
    """
    Adaptive weighting optimizer that learns optimal weights for different methods.
    """

    def __init__(self,
                 model: nn.Module,
                 input_shape: Tuple[int, int] = (3, 75),
                 device: str = "cpu",
                 meta_learner: str = "random_forest",
                 cv_folds: int = 3):
        """
        Initialize adaptive weighting optimizer.

        Args:
            model: Target model
            input_shape: Shape of input
            device: Device to run on
            meta_learner: Type of meta-learner ("random_forest", "linear", "neural_net")
            cv_folds: Number of cross-validation folds
        """
        self.model = model
        self.input_shape = input_shape
        self.device = device
        self.meta_learner = meta_learner
        self.cv_folds = cv_folds
        
        # Initialize base optimizers
        self.base_optimizers = {
            'neural_cleanse': TriggerOptimizer(model, input_shape, device),
            'gradient': GradientBasedTriggerOptimizer(model, input_shape, device),
            'genetic': GeneticAlgorithmOptimizer(model, input_shape, device),
            'pso': ParticleSwarmOptimizer(model, input_shape, device)
        }
        
        # Initialize meta-learner
        self.meta_model = None
        self.feature_extractor = None

    def extract_features(self, clean_input: torch.Tensor) -> np.ndarray:
        """
        Extract features from input for meta-learning.

        Args:
            clean_input: Clean input samples

        Returns:
            Feature vector
        """
        features = []
        
        # Statistical features
        features.extend([
            clean_input.mean().item(),
            clean_input.std().item(),
            clean_input.min().item(),
            clean_input.max().item(),
            clean_input.var().item()
        ])
        
        # Channel-wise features
        for channel in range(clean_input.shape[-1]):
            channel_data = clean_input[..., channel]
            features.extend([
                channel_data.mean().item(),
                channel_data.std().item(),
                channel_data.min().item(),
                channel_data.max().item()
            ])
        
        # Temporal features
        temporal_mean = clean_input.mean(dim=-1)
        features.extend([
            temporal_mean.mean().item(),
            temporal_mean.std().item(),
            temporal_mean.min().item(),
            temporal_mean.max().item()
        ])
        
        return np.array(features)

    def evaluate_method_performance(self, 
                                  method: str, 
                                  clean_input: torch.Tensor,
                                  validation_input: torch.Tensor) -> float:
        """
        Evaluate performance of a single method.

        Args:
            method: Optimization method name
            clean_input: Training input
            validation_input: Validation input

        Returns:
            Performance score
        """
        try:
            optimizer = self.base_optimizers[method]
            
            # Optimize trigger
            if method == 'neural_cleanse':
                trigger, _ = optimizer.optimize_trigger(clean_input)
            elif method == 'gradient':
                trigger, _ = optimizer.optimize_trigger(clean_input)
            elif method in ['genetic', 'pso']:
                trigger, _ = optimizer.optimize_trigger(clean_input)
            else:
                return 0.0
            
            # Evaluate on validation set
            trigger_tensor = torch.tensor(trigger, device=self.device, dtype=torch.float32)
            trigger_reshaped = trigger_tensor.unsqueeze(0).transpose(1, 2)
            
            # Add trigger to validation input
            triggered_validation = validation_input + trigger_reshaped
            
            # Get predictions
            with torch.no_grad():
                clean_pred = self.model(validation_input)
                triggered_pred = self.model(triggered_validation)
            
            # Compute divergence (higher is better)
            divergence = torch.norm(clean_pred - triggered_pred).item()
            
            return divergence
            
        except Exception as e:
            logger.warning(f"Method {method} failed: {e}")
            return 0.0

    def train_meta_learner(self, training_data: List[torch.Tensor]):
        """
        Train meta-learner to predict optimal weights.

        Args:
            training_data: List of training input samples
        """
        print(f"🎓 Training meta-learner...")
        
        X = []  # Features
        y = []  # Performance scores
        
        # Generate training data
        for i, clean_input in enumerate(tqdm(training_data, desc="Generating meta-learning data")):
            # Extract features
            features = self.extract_features(clean_input)
            
            # Split data for validation
            split_idx = len(clean_input) // 2
            train_input = clean_input[:split_idx]
            val_input = clean_input[split_idx:]
            
            # Evaluate each method
            method_scores = {}
            for method in self.base_optimizers.keys():
                score = self.evaluate_method_performance(method, train_input, val_input)
                method_scores[method] = score
            
            # Normalize scores
            total_score = sum(method_scores.values())
            if total_score > 0:
                normalized_scores = [method_scores[method] / total_score for method in self.base_optimizers.keys()]
            else:
                normalized_scores = [1.0 / len(self.base_optimizers)] * len(self.base_optimizers)
            
            X.append(features)
            y.append(normalized_scores)
        
        X = np.array(X)
        y = np.array(y)
        
        # Train meta-learner
        if self.meta_learner == "random_forest":
            self.meta_model = RandomForestRegressor(n_estimators=100, random_state=42)
            self.meta_model.fit(X, y)
        elif self.meta_learner == "linear":
            from sklearn.linear_model import LinearRegression
            self.meta_model = LinearRegression()
            self.meta_model.fit(X, y)
        else:
            raise ValueError(f"Unknown meta-learner: {self.meta_learner}")
        
        print(f"✅ Meta-learner trained successfully")

    def predict_weights(self, clean_input: torch.Tensor) -> List[float]:
        """
        Predict optimal weights for optimization methods.

        Args:
            clean_input: Clean input samples

        Returns:
            Predicted weights
        """
        if self.meta_model is None:
            # Return equal weights if meta-learner not trained
            return [1.0 / len(self.base_optimizers)] * len(self.base_optimizers)
        
        # Extract features
        features = self.extract_features(clean_input)
        features = features.reshape(1, -1)
        
        # Predict weights
        predicted_weights = self.meta_model.predict(features)[0]
        
        # Ensure weights are positive and sum to 1
        predicted_weights = np.maximum(predicted_weights, 0)
        predicted_weights = predicted_weights / predicted_weights.sum()
        
        return predicted_weights.tolist()

    def optimize_trigger(self, clean_input: torch.Tensor) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Optimize trigger using adaptive weighting.

        Args:
            clean_input: Clean input samples

        Returns:
            Optimized trigger and results
        """
        print(f"🎯 Starting adaptive weighting optimization...")
        
        # Predict optimal weights
        weights = self.predict_weights(clean_input)
        print(f"   Predicted weights: {dict(zip(self.base_optimizers.keys(), weights))}")
        
        # Create ensemble optimizer with predicted weights
        ensemble_optimizer = MultiMethodEnsembleOptimizer(
            self.model, self.input_shape, self.device,
            methods=list(self.base_optimizers.keys()),
            weights=weights
        )
        
        # Run ensemble optimization
        trigger, results = ensemble_optimizer.optimize_trigger(clean_input)
        
        # Add meta-learning information
        results['meta_learning'] = {
            'weights': weights,
            'meta_learner': self.meta_learner
        }
        
        return trigger, results


class CrossValidationEnsembleOptimizer:
    """
    Cross-validation ensemble optimizer that uses multiple folds for robust optimization.
    """

    def __init__(self,
                 model: nn.Module,
                 input_shape: Tuple[int, int] = (3, 75),
                 device: str = "cpu",
                 n_folds: int = 5,
                 base_optimizer_class: str = "gradient"):
        """
        Initialize cross-validation ensemble optimizer.

        Args:
            model: Target model
            input_shape: Shape of input
            device: Device to run on
            n_folds: Number of cross-validation folds
            base_optimizer_class: Base optimizer class to use
        """
        self.model = model
        self.input_shape = input_shape
        self.device = device
        self.n_folds = n_folds
        self.base_optimizer_class = base_optimizer_class

    def get_optimizer_class(self):
        """Get the optimizer class based on the specified type."""
        optimizer_classes = {
            'neural_cleanse': TriggerOptimizer,
            'gradient': GradientBasedTriggerOptimizer,
            'genetic': GeneticAlgorithmOptimizer,
            'pso': ParticleSwarmOptimizer,
            'differential': DifferentialEvolutionOptimizer
        }
        
        if self.base_optimizer_class not in optimizer_classes:
            raise ValueError(f"Unknown optimizer class: {self.base_optimizer_class}")
        
        return optimizer_classes[self.base_optimizer_class]

    def optimize_trigger(self, clean_input: torch.Tensor) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Optimize trigger using cross-validation ensemble.

        Args:
            clean_input: Clean input samples

        Returns:
            Optimized trigger and results
        """
        print(f"🔄 Starting cross-validation ensemble optimization...")
        print(f"   Folds: {self.n_folds}")
        print(f"   Base optimizer: {self.base_optimizer_class}")
        
        # Split data into folds
        n_samples = len(clean_input)
        fold_size = n_samples // self.n_folds
        
        triggers = []
        fold_results = {}
        
        for fold in range(self.n_folds):
            print(f"\n📊 Processing fold {fold + 1}/{self.n_folds}...")
            
            # Create fold indices
            start_idx = fold * fold_size
            end_idx = start_idx + fold_size if fold < self.n_folds - 1 else n_samples
            
            # Split into train and validation
            train_indices = list(range(0, start_idx)) + list(range(end_idx, n_samples))
            val_indices = list(range(start_idx, end_idx))
            
            if len(train_indices) == 0 or len(val_indices) == 0:
                print(f"   ⚠️  Skipping fold {fold + 1} due to insufficient data")
                continue
            
            train_input = clean_input[train_indices]
            val_input = clean_input[val_indices]
            
            # Initialize optimizer for this fold
            optimizer_class = self.get_optimizer_class()
            optimizer = optimizer_class(self.model, self.input_shape, self.device)
            
            try:
                # Optimize trigger
                if self.base_optimizer_class == 'neural_cleanse':
                    trigger, history = optimizer.optimize_trigger(train_input)
                elif self.base_optimizer_class == 'gradient':
                    trigger, history = optimizer.optimize_trigger(train_input)
                elif self.base_optimizer_class in ['genetic', 'pso', 'differential']:
                    trigger, history = optimizer.optimize_trigger(train_input)
                else:
                    continue
                
                # Evaluate on validation set
                trigger_tensor = torch.tensor(trigger, device=self.device, dtype=torch.float32)
                trigger_reshaped = trigger_tensor.unsqueeze(0).transpose(1, 2)
                
                with torch.no_grad():
                    clean_pred = self.model(val_input)
                    triggered_val = val_input + trigger_reshaped
                    triggered_pred = self.model(triggered_val)
                    
                    # Compute validation score
                    val_score = torch.norm(clean_pred - triggered_pred).item()
                
                triggers.append(trigger)
                fold_results[f'fold_{fold + 1}'] = {
                    'trigger': trigger,
                    'history': history,
                    'val_score': val_score,
                    'norm': np.linalg.norm(trigger)
                }
                
                print(f"   ✅ Fold {fold + 1} completed: val_score = {val_score:.6f}, norm = {fold_results[f'fold_{fold + 1}']['norm']:.6f}")
                
            except Exception as e:
                print(f"   ❌ Fold {fold + 1} failed: {e}")
                continue
        
        if not triggers:
            raise ValueError("No folds succeeded")
        
        # Create ensemble from all folds
        ensemble_trigger = np.mean(triggers, axis=0)
        
        # Compute ensemble statistics
        trigger_norms = [fold_results[f'fold_{i+1}']['norm'] for i in range(len(fold_results))]
        val_scores = [fold_results[f'fold_{i+1}']['val_score'] for i in range(len(fold_results))]
        
        results = {
            'ensemble_trigger': ensemble_trigger,
            'ensemble_norm': np.linalg.norm(ensemble_trigger),
            'fold_results': fold_results,
            'mean_norm': np.mean(trigger_norms),
            'std_norm': np.std(trigger_norms),
            'mean_val_score': np.mean(val_scores),
            'std_val_score': np.std(val_scores)
        }
        
        print(f"\n📈 Cross-validation Results:")
        print(f"   Ensemble norm: {results['ensemble_norm']:.6f}")
        print(f"   Mean fold norm: {results['mean_norm']:.6f} ± {results['std_norm']:.6f}")
        print(f"   Mean validation score: {results['mean_val_score']:.6f} ± {results['std_val_score']:.6f}")
        print(f"   Successful folds: {len(fold_results)}/{self.n_folds}")
        
        return ensemble_trigger, results


def test_ensemble_optimization(model_path: str, max_models: int = 3) -> Dict[str, Any]:
    """
    Test ensemble optimization methods.

    Args:
        model_path: Path to model to test
        max_models: Maximum number of models to test

    Returns:
        Test results
    """
    print(f"🧪 Testing ensemble optimization methods...")
    print("=" * 60)

    # Load clean training data
    print("📊 Loading clean training data...")
    df = load_clean_training_data()
    clean_samples = create_clean_input_samples(df, n_samples=50, sequence_length=75)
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

    # 1. Multi-method ensemble
    print(f"\n🔍 Testing multi-method ensemble...")
    multi_ensemble = MultiMethodEnsembleOptimizer(
        model, methods=['neural_cleanse', 'gradient', 'genetic']
    )
    multi_trigger, multi_results = multi_ensemble.optimize_trigger(clean_samples)
    
    results['multi_method'] = {
        'trigger': multi_trigger,
        'results': multi_results,
        'norm': np.linalg.norm(multi_trigger)
    }

    # 2. Cross-validation ensemble
    print(f"\n🔍 Testing cross-validation ensemble...")
    cv_ensemble = CrossValidationEnsembleOptimizer(
        model, n_folds=3, base_optimizer_class='gradient'
    )
    cv_trigger, cv_results = cv_ensemble.optimize_trigger(clean_samples)
    
    results['cross_validation'] = {
        'trigger': cv_trigger,
        'results': cv_results,
        'norm': np.linalg.norm(cv_trigger)
    }

    # 3. Adaptive weighting (with training)
    print(f"\n🔍 Testing adaptive weighting...")
    adaptive_ensemble = AdaptiveWeightingOptimizer(
        model, meta_learner='random_forest', cv_folds=3
    )
    
    # Train meta-learner on subset of data
    training_subset = clean_samples[:20]
    adaptive_ensemble.train_meta_learner(training_subset)
    
    # Test on remaining data
    test_subset = clean_samples[20:30]
    adaptive_trigger, adaptive_results = adaptive_ensemble.optimize_trigger(test_subset)
    
    results['adaptive_weighting'] = {
        'trigger': adaptive_trigger,
        'results': adaptive_results,
        'norm': np.linalg.norm(adaptive_trigger)
    }

    # Print summary
    print(f"\n📊 Ensemble Methods Summary:")
    print(f"  Multi-method ensemble: norm = {results['multi_method']['norm']:.6f}")
    print(f"  Cross-validation ensemble: norm = {results['cross_validation']['norm']:.6f}")
    print(f"  Adaptive weighting: norm = {results['adaptive_weighting']['norm']:.6f}")

    return results


if __name__ == "__main__":
    # Set up logging
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

    # Test ensemble optimization
    model_path = "data/raw/poisoned_models/poisoned_model_1/poisoned_model.pt.ckpt"
    results = test_ensemble_optimization(model_path)

    print(f"\n🎉 Ensemble optimization testing completed!")
    print(f"📊 Check the results above for ensemble performance")
