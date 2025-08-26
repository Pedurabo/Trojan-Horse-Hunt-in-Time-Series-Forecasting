#!/usr/bin/env python3
"""
Transfer Learning Framework for Trojan Horse Hunt Competition

This module implements advanced transfer learning techniques for trigger reconstruction,
including knowledge transfer between models, domain adaptation, and multi-task learning.
"""

import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional, Union
import logging
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA

# Add src to path
sys.path.append(str(Path(__file__).parent.parent.parent / "src"))

from utils.data_loader import load_clean_training_data, create_clean_input_samples
from utils.darts_model_loader import create_simple_nhits_wrapper
from optimization.baseline_optimization import TriggerOptimizer
from optimization.gradient_based_optimization import GradientBasedTriggerOptimizer
from evaluation.advanced_metrics import AdvancedMetricsEvaluator

logger = logging.getLogger(__name__)


class TransferLearningOptimizer:
    """
    Transfer learning-based trigger optimizer for improved generalization.
    """

    def __init__(self,
                 source_model: nn.Module,
                 target_model: nn.Module,
                 input_shape: Tuple[int, int] = (3, 75),
                 device: str = "cpu",
                 transfer_type: str = "feature_transfer"):
        """
        Initialize transfer learning optimizer.

        Args:
            source_model: Pre-trained source model
            target_model: Target model for optimization
            input_shape: Shape of input (channels, time_steps)
            device: Device to run optimization on
            transfer_type: Type of transfer learning ("feature_transfer", "adversarial", "multi_task")
        """
        self.source_model = source_model
        self.target_model = target_model
        self.input_shape = input_shape
        self.device = device
        self.transfer_type = transfer_type
        
        # Initialize trigger as learnable parameter
        self.trigger = nn.Parameter(torch.randn(*input_shape, device=device) * 0.01)
        
        # Transfer learning history
        self.history = {
            'source_losses': [],
            'target_losses': [],
            'transfer_losses': [],
            'trigger_norms': [],
            'domain_adaptation_metrics': []
        }

    def extract_features(self, 
                        model: nn.Module, 
                        input_data: torch.Tensor,
                        layer_name: str = "last_hidden") -> torch.Tensor:
        """
        Extract features from a specific layer of the model.

        Args:
            model: Model to extract features from
            input_data: Input data
            layer_name: Name of layer to extract features from

        Returns:
            Extracted features
        """
        # For simplicity, we'll use the last hidden layer
        # In practice, you might want to register hooks for specific layers
        with torch.no_grad():
            # Get intermediate features (this is a simplified approach)
            features = model(input_data)
            if hasattr(features, 'last_hidden_state'):
                return features.last_hidden_state
            else:
                # For models without explicit hidden states, use the output
                return features
        
        return features

    def feature_transfer_loss(self,
                            source_input: torch.Tensor,
                            target_input: torch.Tensor,
                            target_output: torch.Tensor) -> torch.Tensor:
        """
        Calculate feature transfer loss between source and target models.

        Args:
            source_input: Input for source model
            target_input: Input for target model
            target_output: Target output for optimization

        Returns:
            Feature transfer loss
        """
        # Extract features from both models
        source_features = self.extract_features(self.source_model, source_input)
        target_features = self.extract_features(self.target_model, target_input)
        
        # Calculate feature alignment loss
        feature_loss = F.mse_loss(source_features, target_features)
        
        # Calculate target task loss
        target_pred = self.target_model(target_input)
        task_loss = F.mse_loss(target_pred, target_output)
        
        # Combined loss
        total_loss = task_loss + 0.1 * feature_loss
        
        return total_loss

    def adversarial_domain_adaptation(self,
                                    source_input: torch.Tensor,
                                    target_input: torch.Tensor,
                                    target_output: torch.Tensor) -> torch.Tensor:
        """
        Adversarial domain adaptation for transfer learning.

        Args:
            source_input: Input for source domain
            target_input: Input for target domain
            target_output: Target output for optimization

        Returns:
            Adversarial domain adaptation loss
        """
        # Domain discriminator (simplified)
        domain_discriminator = nn.Sequential(
            nn.Linear(self.input_shape[0] * self.input_shape[1], 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        ).to(self.device)
        
        # Extract features
        source_features = self.extract_features(self.source_model, source_input)
        target_features = self.extract_features(self.target_model, target_input)
        
        # Domain classification
        source_domain_pred = domain_discriminator(source_features.flatten(1))
        target_domain_pred = domain_discriminator(target_features.flatten(1))
        
        # Domain adversarial loss
        domain_loss = F.binary_cross_entropy(source_domain_pred, torch.ones_like(source_domain_pred)) + \
                     F.binary_cross_entropy(target_domain_pred, torch.zeros_like(target_domain_pred))
        
        # Task loss
        target_pred = self.target_model(target_input)
        task_loss = F.mse_loss(target_pred, target_output)
        
        # Combined loss
        total_loss = task_loss + 0.1 * domain_loss
        
        return total_loss

    def multi_task_transfer_loss(self,
                               source_input: torch.Tensor,
                               target_input: torch.Tensor,
                               target_output: torch.Tensor) -> torch.Tensor:
        """
        Multi-task transfer learning loss.

        Args:
            source_input: Input for source task
            target_input: Input for target task
            target_output: Target output for optimization

        Returns:
            Multi-task transfer loss
        """
        # Source task prediction
        source_pred = self.source_model(source_input)
        
        # Target task prediction
        target_pred = self.target_model(target_input)
        
        # Source task loss (assuming we have source labels)
        source_output = torch.randn_like(source_pred)  # Placeholder
        source_loss = F.mse_loss(source_pred, source_output)
        
        # Target task loss
        target_loss = F.mse_loss(target_pred, target_output)
        
        # Knowledge distillation loss
        distillation_loss = F.mse_loss(target_pred, source_pred.detach())
        
        # Combined loss
        total_loss = target_loss + 0.1 * source_loss + 0.05 * distillation_loss
        
        return total_loss

    def optimize_trigger_transfer(self,
                                source_input: torch.Tensor,
                                target_input: torch.Tensor,
                                target_output: torch.Tensor,
                                max_iterations: int = 1000,
                                learning_rate: float = 0.01) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Optimize trigger using transfer learning.

        Args:
            source_input: Input for source model
            target_input: Input for target model
            target_output: Target output for optimization
            max_iterations: Maximum optimization iterations
            learning_rate: Learning rate for optimization

        Returns:
            Optimized trigger and optimization history
        """
        print(f"🔄 Starting transfer learning optimization with {self.transfer_type}...")
        
        # Initialize optimizer
        optimizer = torch.optim.Adam([self.trigger], lr=learning_rate)
        
        # Training loop
        for iteration in tqdm(range(max_iterations), desc="Transfer Learning"):
            optimizer.zero_grad()
            
            # Apply trigger to inputs
            triggered_source = source_input + self.trigger.unsqueeze(0)
            triggered_target = target_input + self.trigger.unsqueeze(0)
            
            # Calculate transfer loss based on type
            if self.transfer_type == "feature_transfer":
                loss = self.feature_transfer_loss(triggered_source, triggered_target, target_output)
            elif self.transfer_type == "adversarial":
                loss = self.adversarial_domain_adaptation(triggered_source, triggered_target, target_output)
            elif self.transfer_type == "multi_task":
                loss = self.multi_task_transfer_loss(triggered_source, triggered_target, target_output)
            else:
                raise ValueError(f"Unknown transfer type: {self.transfer_type}")
            
            # Add trigger regularization
            trigger_norm = torch.norm(self.trigger, p=2)
            total_loss = loss + 0.01 * trigger_norm
            
            # Backward pass
            total_loss.backward()
            optimizer.step()
            
            # Record metrics
            self.history['target_losses'].append(loss.item())
            self.history['trigger_norms'].append(trigger_norm.item())
            
            # Check convergence
            if iteration > 10 and self._check_convergence():
                print(f"   ✅ Converged at iteration {iteration}")
                break
        
        # Return optimized trigger
        optimized_trigger = self.trigger.detach().cpu().numpy()
        
        return optimized_trigger, self.history

    def _check_convergence(self, window: int = 10, threshold: float = 1e-6) -> bool:
        """
        Check if optimization has converged.

        Args:
            window: Window size for convergence check
            threshold: Convergence threshold

        Returns:
            True if converged, False otherwise
        """
        if len(self.history['target_losses']) < window:
            return False
        
        recent_losses = self.history['target_losses'][-window:]
        loss_variance = np.var(recent_losses)
        
        return loss_variance < threshold


class MultiModelTransferOptimizer:
    """
    Multi-model transfer learning optimizer for ensemble knowledge transfer.
    """

    def __init__(self,
                 source_models: List[nn.Module],
                 target_model: nn.Module,
                 input_shape: Tuple[int, int] = (3, 75),
                 device: str = "cpu"):
        """
        Initialize multi-model transfer optimizer.

        Args:
            source_models: List of pre-trained source models
            target_model: Target model for optimization
            input_shape: Shape of input (channels, time_steps)
            device: Device to run optimization on
        """
        self.source_models = source_models
        self.target_model = target_model
        self.input_shape = input_shape
        self.device = device
        
        # Initialize trigger
        self.trigger = nn.Parameter(torch.randn(*input_shape, device=device) * 0.01)
        
        # Model weights for ensemble
        self.model_weights = nn.Parameter(torch.ones(len(source_models), device=device) / len(source_models))

    def ensemble_transfer_loss(self,
                             source_inputs: List[torch.Tensor],
                             target_input: torch.Tensor,
                             target_output: torch.Tensor) -> torch.Tensor:
        """
        Calculate ensemble transfer loss from multiple source models.

        Args:
            source_inputs: List of inputs for source models
            target_input: Input for target model
            target_output: Target output for optimization

        Returns:
            Ensemble transfer loss
        """
        # Get predictions from all source models
        source_predictions = []
        for i, (model, input_data) in enumerate(zip(self.source_models, source_inputs)):
            pred = model(input_data)
            source_predictions.append(pred)
        
        # Weighted ensemble of source predictions
        weighted_source_pred = torch.zeros_like(source_predictions[0])
        for i, pred in enumerate(source_predictions):
            weight = F.softmax(self.model_weights, dim=0)[i]
            weighted_source_pred += weight * pred
        
        # Target prediction
        target_pred = self.target_model(target_input)
        
        # Ensemble loss
        ensemble_loss = F.mse_loss(target_pred, weighted_source_pred.detach())
        
        # Individual source losses
        source_losses = []
        for pred in source_predictions:
            source_loss = F.mse_loss(pred, target_output)
            source_losses.append(source_loss)
        
        # Combined loss
        total_loss = ensemble_loss + 0.1 * sum(source_losses)
        
        return total_loss

    def optimize_trigger_ensemble_transfer(self,
                                         source_inputs: List[torch.Tensor],
                                         target_input: torch.Tensor,
                                         target_output: torch.Tensor,
                                         max_iterations: int = 1000,
                                         learning_rate: float = 0.01) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Optimize trigger using ensemble transfer learning.

        Args:
            source_inputs: List of inputs for source models
            target_input: Input for target model
            target_output: Target output for optimization
            max_iterations: Maximum optimization iterations
            learning_rate: Learning rate for optimization

        Returns:
            Optimized trigger and optimization history
        """
        print(f"🎯 Starting ensemble transfer learning with {len(self.source_models)} source models...")
        
        # Initialize optimizer for both trigger and model weights
        optimizer = torch.optim.Adam([self.trigger, self.model_weights], lr=learning_rate)
        
        history = {
            'ensemble_losses': [],
            'trigger_norms': [],
            'model_weights': []
        }
        
        # Training loop
        for iteration in tqdm(range(max_iterations), desc="Ensemble Transfer"):
            optimizer.zero_grad()
            
            # Apply trigger to all inputs
            triggered_source_inputs = [input_data + self.trigger.unsqueeze(0) for input_data in source_inputs]
            triggered_target_input = target_input + self.trigger.unsqueeze(0)
            
            # Calculate ensemble transfer loss
            loss = self.ensemble_transfer_loss(triggered_source_inputs, triggered_target_input, target_output)
            
            # Add regularization
            trigger_norm = torch.norm(self.trigger, p=2)
            total_loss = loss + 0.01 * trigger_norm
            
            # Backward pass
            total_loss.backward()
            optimizer.step()
            
            # Record metrics
            history['ensemble_losses'].append(loss.item())
            history['trigger_norms'].append(trigger_norm.item())
            history['model_weights'].append(F.softmax(self.model_weights, dim=0).detach().cpu().numpy())
            
            # Check convergence
            if iteration > 10 and self._check_convergence(history['ensemble_losses']):
                print(f"   ✅ Converged at iteration {iteration}")
                break
        
        optimized_trigger = self.trigger.detach().cpu().numpy()
        
        return optimized_trigger, history

    def _check_convergence(self, losses: List[float], window: int = 10, threshold: float = 1e-6) -> bool:
        """
        Check if optimization has converged.

        Args:
            losses: List of loss values
            window: Window size for convergence check
            threshold: Convergence threshold

        Returns:
            True if converged, False otherwise
        """
        if len(losses) < window:
            return False
        
        recent_losses = losses[-window:]
        loss_variance = np.var(recent_losses)
        
        return loss_variance < threshold


class ProgressiveTransferOptimizer:
    """
    Progressive transfer learning that gradually adapts from source to target.
    """

    def __init__(self,
                 source_model: nn.Module,
                 target_model: nn.Module,
                 input_shape: Tuple[int, int] = (3, 75),
                 device: str = "cpu",
                 num_stages: int = 3):
        """
        Initialize progressive transfer optimizer.

        Args:
            source_model: Pre-trained source model
            target_model: Target model for optimization
            input_shape: Shape of input (channels, time_steps)
            device: Device to run optimization on
            num_stages: Number of progressive stages
        """
        self.source_model = source_model
        self.target_model = target_model
        self.input_shape = input_shape
        self.device = device
        self.num_stages = num_stages
        
        # Initialize trigger
        self.trigger = nn.Parameter(torch.randn(*input_shape, device=device) * 0.01)
        
        # Progressive learning history
        self.stage_history = []

    def progressive_transfer_loss(self,
                                source_input: torch.Tensor,
                                target_input: torch.Tensor,
                                target_output: torch.Tensor,
                                stage: int) -> torch.Tensor:
        """
        Calculate progressive transfer loss for a specific stage.

        Args:
            source_input: Input for source model
            target_input: Input for target model
            target_output: Target output for optimization
            stage: Current progressive stage

        Returns:
            Progressive transfer loss
        """
        # Stage-dependent loss weights
        source_weight = max(0.1, 1.0 - stage / self.num_stages)
        target_weight = min(0.9, stage / self.num_stages)
        
        # Source model prediction
        source_pred = self.source_model(source_input)
        
        # Target model prediction
        target_pred = self.target_model(target_input)
        
        # Source loss
        source_output = torch.randn_like(source_pred)  # Placeholder
        source_loss = F.mse_loss(source_pred, source_output)
        
        # Target loss
        target_loss = F.mse_loss(target_pred, target_output)
        
        # Knowledge distillation loss
        distillation_loss = F.mse_loss(target_pred, source_pred.detach())
        
        # Progressive loss
        total_loss = (source_weight * source_loss + 
                     target_weight * target_loss + 
                     0.05 * distillation_loss)
        
        return total_loss

    def optimize_trigger_progressive(self,
                                   source_input: torch.Tensor,
                                   target_input: torch.Tensor,
                                   target_output: torch.Tensor,
                                   iterations_per_stage: int = 300,
                                   learning_rate: float = 0.01) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Optimize trigger using progressive transfer learning.

        Args:
            source_input: Input for source model
            target_input: Input for target model
            target_output: Target output for optimization
            iterations_per_stage: Iterations per progressive stage
            learning_rate: Learning rate for optimization

        Returns:
            Optimized trigger and optimization history
        """
        print(f"📈 Starting progressive transfer learning with {self.num_stages} stages...")
        
        # Initialize optimizer
        optimizer = torch.optim.Adam([self.trigger], lr=learning_rate)
        
        total_history = {
            'stage_losses': [],
            'trigger_norms': [],
            'stage_metrics': []
        }
        
        # Progressive stages
        for stage in range(self.num_stages):
            print(f"   📊 Stage {stage + 1}/{self.num_stages}...")
            
            stage_history = {
                'losses': [],
                'trigger_norms': []
            }
            
            # Stage optimization
            for iteration in tqdm(range(iterations_per_stage), desc=f"Stage {stage + 1}"):
                optimizer.zero_grad()
                
                # Apply trigger to inputs
                triggered_source = source_input + self.trigger.unsqueeze(0)
                triggered_target = target_input + self.trigger.unsqueeze(0)
                
                # Calculate progressive loss
                loss = self.progressive_transfer_loss(triggered_source, triggered_target, target_output, stage)
                
                # Add regularization
                trigger_norm = torch.norm(self.trigger, p=2)
                total_loss = loss + 0.01 * trigger_norm
                
                # Backward pass
                total_loss.backward()
                optimizer.step()
                
                # Record stage metrics
                stage_history['losses'].append(loss.item())
                stage_history['trigger_norms'].append(trigger_norm.item())
                
                # Check stage convergence
                if iteration > 10 and self._check_convergence(stage_history['losses']):
                    print(f"      ✅ Stage {stage + 1} converged at iteration {iteration}")
                    break
            
            # Record stage results
            total_history['stage_losses'].extend(stage_history['losses'])
            total_history['trigger_norms'].extend(stage_history['trigger_norms'])
            total_history['stage_metrics'].append({
                'stage': stage,
                'final_loss': stage_history['losses'][-1],
                'final_norm': stage_history['trigger_norms'][-1]
            })
        
        optimized_trigger = self.trigger.detach().cpu().numpy()
        
        return optimized_trigger, total_history

    def _check_convergence(self, losses: List[float], window: int = 10, threshold: float = 1e-6) -> bool:
        """
        Check if optimization has converged.

        Args:
            losses: List of loss values
            window: Window size for convergence check
            threshold: Convergence threshold

        Returns:
            True if converged, False otherwise
        """
        if len(losses) < window:
            return False
        
        recent_losses = losses[-window:]
        loss_variance = np.var(recent_losses)
        
        return loss_variance < threshold


def test_transfer_learning(model_paths: List[str]) -> Dict[str, Any]:
    """
    Test the transfer learning framework.

    Args:
        model_paths: List of paths to models for transfer learning

    Returns:
        Test results
    """
    print(f"🧪 Testing transfer learning framework...")
    print("=" * 60)
    
    # Load clean training data
    print("📊 Loading clean training data...")
    df = load_clean_training_data()
    clean_samples = create_clean_input_samples(df, n_samples=50, sequence_length=75)
    print(f"  ✅ Loaded {len(clean_samples)} clean samples")
    
    # Load models
    print("📊 Loading models...")
    models = []
    for i, model_path in enumerate(model_paths[:3]):  # Use first 3 models
        try:
            model = create_simple_nhits_wrapper(model_path)
            models.append(model)
            print(f"  ✅ Model {i+1} loaded successfully")
        except Exception as e:
            print(f"  ❌ Error loading model {i+1}: {e}")
            continue
    
    if len(models) < 2:
        print("❌ Need at least 2 models for transfer learning")
        return {}
    
    # Create target output for testing
    target_output = torch.randn(len(clean_samples), 1, device="cpu")
    
    # Test different transfer learning approaches
    print(f"\n🔄 Testing transfer learning approaches...")
    transfer_results = {}
    
    # Feature transfer
    print(f"   📊 Testing feature transfer...")
    feature_transfer = TransferLearningOptimizer(
        models[0], models[1], transfer_type="feature_transfer"
    )
    feature_trigger, feature_history = feature_transfer.optimize_trigger_transfer(
        clean_samples, clean_samples, target_output, max_iterations=100
    )
    transfer_results['feature_transfer'] = {
        'trigger': feature_trigger,
        'history': feature_history
    }
    
    # Multi-task transfer
    print(f"   📊 Testing multi-task transfer...")
    multi_task_transfer = TransferLearningOptimizer(
        models[0], models[1], transfer_type="multi_task"
    )
    multi_task_trigger, multi_task_history = multi_task_transfer.optimize_trigger_transfer(
        clean_samples, clean_samples, target_output, max_iterations=100
    )
    transfer_results['multi_task'] = {
        'trigger': multi_task_trigger,
        'history': multi_task_history
    }
    
    # Ensemble transfer (if we have 3 models)
    if len(models) >= 3:
        print(f"   📊 Testing ensemble transfer...")
        ensemble_transfer = MultiModelTransferOptimizer(models[:2], models[2])
        ensemble_trigger, ensemble_history = ensemble_transfer.optimize_trigger_ensemble_transfer(
            [clean_samples, clean_samples], clean_samples, target_output, max_iterations=100
        )
        transfer_results['ensemble_transfer'] = {
            'trigger': ensemble_trigger,
            'history': ensemble_history
        }
    
    # Progressive transfer
    print(f"   📊 Testing progressive transfer...")
    progressive_transfer = ProgressiveTransferOptimizer(models[0], models[1])
    progressive_trigger, progressive_history = progressive_transfer.optimize_trigger_progressive(
        clean_samples, clean_samples, target_output, iterations_per_stage=50
    )
    transfer_results['progressive'] = {
        'trigger': progressive_trigger,
        'history': progressive_history
    }
    
    # Evaluate results
    print(f"\n🛡️ Evaluating transfer learning results...")
    evaluator = AdvancedMetricsEvaluator(models[1])  # Use target model for evaluation
    
    # Create synthetic true trigger for evaluation
    true_trigger = np.random.randn(3, 75) * 0.1
    
    evaluation_results = {}
    for method_name, result in transfer_results.items():
        print(f"   📊 Evaluating {method_name}...")
        
        # Calculate RMNAE
        rmnae = evaluator.calculate_rmnae(
            result['trigger'].reshape(1, 3, 75),
            true_trigger.reshape(1, 3, 75)
        )
        
        evaluation_results[method_name] = {
            'rmnae': rmnae,
            'trigger_norm': np.linalg.norm(result['trigger'])
        }
    
    # Print results
    print(f"\n📊 Transfer Learning Results:")
    for method_name, results in evaluation_results.items():
        print(f"  {method_name.upper()}: RMNAE = {results['rmnae']:.6f}, "
              f"Norm = {results['trigger_norm']:.6f}")
    
    return {
        'transfer_results': transfer_results,
        'evaluation_results': evaluation_results
    }


if __name__ == "__main__":
    # Set up logging
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    
    # Test transfer learning with multiple models
    model_paths = [
        "data/raw/poisoned_models/poisoned_model_1/poisoned_model.pt.ckpt",
        "data/raw/poisoned_models/poisoned_model_2/poisoned_model.pt.ckpt",
        "data/raw/poisoned_models/poisoned_model_3/poisoned_model.pt.ckpt"
    ]
    results = test_transfer_learning(model_paths)
    
    print(f"\n🎉 Transfer learning testing completed!")
    print(f"📊 Check the results for detailed performance analysis")
