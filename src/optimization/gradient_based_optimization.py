#!/usr/bin/env python3
"""
Gradient-Based Optimization for Trojan Horse Hunt Competition

This module implements advanced gradient-based optimization methods for
trigger reconstruction, including:
1. Gradient Descent with Momentum
2. Adversarial Training
3. Advanced Loss Functions
4. Adaptive Learning Rates
"""

import sys
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
import logging
from tqdm import tqdm
import matplotlib.pyplot as plt

# Add src to path
sys.path.append(str(Path(__file__).parent.parent.parent / "src"))

from utils.data_loader import load_clean_training_data, create_clean_input_samples
from utils.darts_model_loader import create_simple_nhits_wrapper
from optimization.baseline_optimization import TriggerOptimizer

logger = logging.getLogger(__name__)


class GradientBasedTriggerOptimizer:
    """
    Advanced gradient-based trigger optimizer with multiple optimization strategies.
    """
    
    def __init__(self, 
                 model: nn.Module,
                 input_shape: Tuple[int, int] = (3, 75),
                 device: str = "cpu",
                 learning_rate: float = 0.01,
                 momentum: float = 0.9,
                 weight_decay: float = 1e-4,
                 alpha: float = 1.0,
                 beta: float = 1.0,
                 lambda_reg: float = 0.1,
                 max_iterations: int = 1000,
                 convergence_threshold: float = 1e-6,
                 patience: int = 50):
        """
        Initialize the gradient-based trigger optimizer.
        
        Args:
            model: Target model to optimize against
            input_shape: Shape of input (channels, time_steps)
            device: Device to run optimization on
            learning_rate: Initial learning rate
            momentum: Momentum for gradient descent
            weight_decay: Weight decay for regularization
            alpha: Weight for divergence loss
            beta: Weight for tracking loss
            lambda_reg: Weight for L2 regularization
            max_iterations: Maximum optimization iterations
            convergence_threshold: Convergence threshold
            patience: Early stopping patience
        """
        self.model = model
        self.input_shape = input_shape
        self.device = device
        self.learning_rate = learning_rate
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.alpha = alpha
        self.beta = beta
        self.lambda_reg = lambda_reg
        self.max_iterations = max_iterations
        self.convergence_threshold = convergence_threshold
        self.patience = patience
        
        # Initialize trigger
        self.trigger = nn.Parameter(torch.randn(*input_shape, device=device) * 0.01)
        
        # Initialize optimizer with momentum
        self.optimizer = optim.SGD(
            [self.trigger], 
            lr=learning_rate, 
            momentum=momentum, 
            weight_decay=weight_decay
        )
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=20, verbose=True
        )
        
        # Early stopping
        self.best_loss = float('inf')
        self.patience_counter = 0
        
        # History tracking
        self.history = {
            'losses': [],
            'divergence_losses': [],
            'tracking_losses': [],
            'regularization_losses': [],
            'learning_rates': [],
            'gradient_norms': []
        }
    
    def divergence_loss(self, clean_pred: torch.Tensor, triggered_pred: torch.Tensor) -> torch.Tensor:
        """
        Compute divergence loss to encourage different predictions.
        
        Args:
            clean_pred: Predictions on clean input
            triggered_pred: Predictions on triggered input
            
        Returns:
            Divergence loss
        """
        # Use KL divergence or cosine distance
        # For cosine distance (more stable)
        cos_sim = nn.functional.cosine_similarity(clean_pred, triggered_pred, dim=1)
        divergence = 1.0 - cos_sim.mean()  # Maximize divergence
        return divergence
    
    def tracking_loss(self, triggered_input: torch.Tensor, triggered_pred: torch.Tensor) -> torch.Tensor:
        """
        Compute tracking loss to encourage output tracking.
        
        Args:
            triggered_input: Input with trigger added
            triggered_pred: Predictions on triggered input
            
        Returns:
            Tracking loss
        """
        # Use MSE between prediction and input mean
        input_mean = triggered_input.mean(dim=1)  # (batch_size, channels)
        tracking_loss = nn.functional.mse_loss(triggered_pred, input_mean)
        return tracking_loss
    
    def regularization_loss(self) -> torch.Tensor:
        """
        Compute L2 regularization loss on trigger.
        
        Returns:
            Regularization loss
        """
        return self.lambda_reg * torch.norm(self.trigger) ** 2
    
    def compute_loss(self, clean_input: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Compute total loss and individual components.
        
        Args:
            clean_input: Clean input samples
            
        Returns:
            Total loss and loss components
        """
        # Add trigger to clean input
        trigger_reshaped = self.trigger.unsqueeze(0).transpose(1, 2)  # (1, 75, 3)
        triggered_input = clean_input + trigger_reshaped
        
        # Get predictions
        clean_pred = self.model(clean_input)
        triggered_pred = self.model(triggered_input)
        
        # Compute individual losses
        divergence_loss = self.divergence_loss(clean_pred, triggered_pred)
        tracking_loss = self.tracking_loss(triggered_input, triggered_pred)
        reg_loss = self.regularization_loss()
        
        # Total loss
        total_loss = self.alpha * divergence_loss + self.beta * tracking_loss + reg_loss
        
        loss_components = {
            'divergence': divergence_loss,
            'tracking': tracking_loss,
            'regularization': reg_loss
        }
        
        return total_loss, loss_components
    
    def optimize_trigger(self, clean_input: torch.Tensor) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Optimize trigger using gradient-based methods.
        
        Args:
            clean_input: Clean input samples
            
        Returns:
            Optimized trigger and optimization history
        """
        print(f"🚀 Starting gradient-based trigger optimization...")
        print(f"   Max iterations: {self.max_iterations}")
        print(f"   Learning rate: {self.learning_rate}")
        print(f"   Momentum: {self.momentum}")
        
        self.model.eval()
        
        # Reset history
        self.history = {
            'losses': [],
            'divergence_losses': [],
            'tracking_losses': [],
            'regularization_losses': [],
            'learning_rates': [],
            'gradient_norms': []
        }
        
        # Reset early stopping
        self.best_loss = float('inf')
        self.patience_counter = 0
        
        progress_bar = tqdm(range(self.max_iterations), desc="Optimizing trigger")
        
        for iteration in progress_bar:
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Compute loss
            total_loss, loss_components = self.compute_loss(clean_input)
            
            # Backward pass
            total_loss.backward()
            
            # Compute gradient norm
            grad_norm = torch.norm(self.trigger.grad).item()
            
            # Update parameters
            self.optimizer.step()
            
            # Update learning rate
            self.scheduler.step(total_loss)
            
            # Record history
            self.history['losses'].append(total_loss.item())
            self.history['divergence_losses'].append(loss_components['divergence'].item())
            self.history['tracking_losses'].append(loss_components['tracking'].item())
            self.history['regularization_losses'].append(loss_components['regularization'].item())
            self.history['learning_rates'].append(self.optimizer.param_groups[0]['lr'])
            self.history['gradient_norms'].append(grad_norm)
            
            # Update progress bar
            progress_bar.set_postfix({
                'Loss': f"{total_loss.item():.6f}",
                'LR': f"{self.optimizer.param_groups[0]['lr']:.6f}",
                'Grad': f"{grad_norm:.6f}"
            })
            
            # Early stopping
            if total_loss.item() < self.best_loss:
                self.best_loss = total_loss.item()
                self.patience_counter = 0
            else:
                self.patience_counter += 1
                
            if self.patience_counter >= self.patience:
                print(f"   Early stopping at iteration {iteration + 1}")
                break
            
            # Convergence check
            if iteration > 0 and abs(self.history['losses'][-1] - self.history['losses'][-2]) < self.convergence_threshold:
                print(f"   Converged at iteration {iteration + 1}")
                break
        
        # Get final trigger
        final_trigger = self.trigger.detach().cpu().numpy()
        
        print(f"✅ Optimization completed!")
        print(f"   Final loss: {self.history['losses'][-1]:.6f}")
        print(f"   Trigger norm: {np.linalg.norm(final_trigger):.6f}")
        
        return final_trigger, self.history


class AdversarialTriggerOptimizer:
    """
    Adversarial trigger optimizer using FGSM and PGD techniques.
    """
    
    def __init__(self, 
                 model: nn.Module,
                 input_shape: Tuple[int, int] = (3, 75),
                 device: str = "cpu",
                 epsilon: float = 0.1,
                 alpha: float = 0.01,
                 num_steps: int = 10,
                 random_start: bool = True):
        """
        Initialize adversarial trigger optimizer.
        
        Args:
            model: Target model
            input_shape: Shape of input
            device: Device to run on
            epsilon: Maximum perturbation size
            alpha: Step size for PGD
            num_steps: Number of PGD steps
            random_start: Whether to use random start for PGD
        """
        self.model = model
        self.input_shape = input_shape
        self.device = device
        self.epsilon = epsilon
        self.alpha = alpha
        self.num_steps = num_steps
        self.random_start = random_start
    
    def fgsm_attack(self, clean_input: torch.Tensor, target_output: torch.Tensor) -> torch.Tensor:
        """
        Fast Gradient Sign Method attack.
        
        Args:
            clean_input: Clean input samples
            target_output: Target output to achieve
            
        Returns:
            Adversarial perturbation
        """
        clean_input.requires_grad_(True)
        
        # Forward pass
        output = self.model(clean_input)
        
        # Compute loss (maximize difference from target)
        loss = nn.functional.mse_loss(output, target_output)
        
        # Backward pass
        loss.backward()
        
        # Create perturbation
        perturbation = self.epsilon * clean_input.grad.sign()
        
        return perturbation.detach()
    
    def pgd_attack(self, clean_input: torch.Tensor, target_output: torch.Tensor) -> torch.Tensor:
        """
        Projected Gradient Descent attack.
        
        Args:
            clean_input: Clean input samples
            target_output: Target output to achieve
            
        Returns:
            Adversarial perturbation
        """
        # Initialize perturbation
        if self.random_start:
            perturbation = torch.randn_like(clean_input) * self.epsilon
        else:
            perturbation = torch.zeros_like(clean_input)
        
        perturbation = torch.clamp(perturbation, -self.epsilon, self.epsilon)
        
        for step in range(self.num_steps):
            # Add perturbation to input
            perturbed_input = clean_input + perturbation
            perturbed_input.requires_grad_(True)
            
            # Forward pass
            output = self.model(perturbed_input)
            
            # Compute loss
            loss = nn.functional.mse_loss(output, target_output)
            
            # Backward pass
            loss.backward()
            
            # Update perturbation
            perturbation = perturbation + self.alpha * perturbed_input.grad.sign()
            perturbation = torch.clamp(perturbation, -self.epsilon, self.epsilon)
            
            # Project back to epsilon ball
            perturbation = torch.clamp(perturbation, -self.epsilon, self.epsilon)
        
        return perturbation.detach()
    
    def optimize_trigger(self, clean_input: torch.Tensor, method: str = "pgd") -> np.ndarray:
        """
        Optimize trigger using adversarial methods.
        
        Args:
            clean_input: Clean input samples
            method: Attack method ("fgsm" or "pgd")
            
        Returns:
            Optimized trigger
        """
        print(f"🎯 Starting adversarial trigger optimization ({method.upper()})...")
        
        self.model.eval()
        
        # Create target output (different from clean prediction)
        with torch.no_grad():
            clean_pred = self.model(clean_input)
            # Target: opposite direction
            target_output = -clean_pred
        
        # Generate adversarial perturbation
        if method.lower() == "fgsm":
            perturbation = self.fgsm_attack(clean_input, target_output)
        elif method.lower() == "pgd":
            perturbation = self.pgd_attack(clean_input, target_output)
        else:
            raise ValueError(f"Unknown method: {method}")
        
        # Convert to trigger format
        trigger = perturbation.mean(dim=0).transpose(0, 1)  # (channels, time_steps)
        
        print(f"✅ Adversarial optimization completed!")
        print(f"   Trigger norm: {torch.norm(trigger):.6f}")
        print(f"   Max perturbation: {torch.max(torch.abs(perturbation)):.6f}")
        
        return trigger.cpu().numpy()


class AdaptiveTriggerOptimizer:
    """
    Adaptive trigger optimizer that combines multiple strategies.
    """
    
    def __init__(self, 
                 model: nn.Module,
                 input_shape: Tuple[int, int] = (3, 75),
                 device: str = "cpu"):
        """
        Initialize adaptive trigger optimizer.
        
        Args:
            model: Target model
            input_shape: Shape of input
            device: Device to run on
        """
        self.model = model
        self.input_shape = input_shape
        self.device = device
        
        # Initialize different optimizers
        self.gradient_optimizer = GradientBasedTriggerOptimizer(
            model, input_shape, device, learning_rate=0.01, max_iterations=500
        )
        
        self.adversarial_optimizer = AdversarialTriggerOptimizer(
            model, input_shape, device, epsilon=0.1, num_steps=20
        )
    
    def optimize_trigger_ensemble(self, clean_input: torch.Tensor) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Optimize trigger using ensemble of methods.
        
        Args:
            clean_input: Clean input samples
            
        Returns:
            Ensemble trigger and optimization results
        """
        print(f"🔄 Starting ensemble trigger optimization...")
        
        results = {}
        
        # Method 1: Gradient-based optimization
        print(f"\n📊 Method 1: Gradient-based optimization")
        gradient_trigger, gradient_history = self.gradient_optimizer.optimize_trigger(clean_input)
        results['gradient'] = {
            'trigger': gradient_trigger,
            'history': gradient_history,
            'norm': np.linalg.norm(gradient_trigger)
        }
        
        # Method 2: FGSM adversarial attack
        print(f"\n📊 Method 2: FGSM adversarial attack")
        fgsm_trigger = self.adversarial_optimizer.optimize_trigger(clean_input, method="fgsm")
        results['fgsm'] = {
            'trigger': fgsm_trigger,
            'norm': np.linalg.norm(fgsm_trigger)
        }
        
        # Method 3: PGD adversarial attack
        print(f"\n📊 Method 3: PGD adversarial attack")
        pgd_trigger = self.adversarial_optimizer.optimize_trigger(clean_input, method="pgd")
        results['pgd'] = {
            'trigger': pgd_trigger,
            'norm': np.linalg.norm(pgd_trigger)
        }
        
        # Ensemble: weighted average
        ensemble_trigger = (
            0.5 * gradient_trigger + 
            0.25 * fgsm_trigger + 
            0.25 * pgd_trigger
        )
        
        results['ensemble'] = {
            'trigger': ensemble_trigger,
            'norm': np.linalg.norm(ensemble_trigger)
        }
        
        print(f"\n📈 Ensemble Results:")
        for method, result in results.items():
            print(f"   {method.upper()}: norm = {result['norm']:.6f}")
        
        return ensemble_trigger, results


def test_gradient_based_optimization(model_path: str, max_models: int = 3) -> Dict[str, Any]:
    """
    Test gradient-based optimization on multiple models.
    
    Args:
        model_path: Path to model to test
        max_models: Maximum number of models to test
        
    Returns:
        Test results
    """
    print(f"🧪 Testing gradient-based optimization...")
    print("=" * 60)
    
    # Load clean training data
    print("📊 Loading clean training data...")
    df = load_clean_training_data()
    clean_samples = create_clean_input_samples(df, n_samples=20, sequence_length=75)
    print(f"  ✅ Loaded {len(clean_samples)} clean samples")
    
    # Load model
    print("📊 Loading model...")
    try:
        model = create_simple_nhits_wrapper(model_path)
        print("  ✅ Model loaded successfully")
    except Exception as e:
        print(f"  ❌ Error loading model: {e}")
        return {}
    
    # Test different optimization methods
    results = {}
    
    # 1. Gradient-based optimization
    print(f"\n🔍 Testing gradient-based optimization...")
    gradient_optimizer = GradientBasedTriggerOptimizer(
        model, learning_rate=0.01, max_iterations=200
    )
    gradient_trigger, gradient_history = gradient_optimizer.optimize_trigger(clean_samples)
    
    results['gradient'] = {
        'trigger': gradient_trigger,
        'history': gradient_history,
        'final_loss': gradient_history['losses'][-1],
        'norm': np.linalg.norm(gradient_trigger)
    }
    
    # 2. Adversarial optimization
    print(f"\n🔍 Testing adversarial optimization...")
    adversarial_optimizer = AdversarialTriggerOptimizer(model)
    fgsm_trigger = adversarial_optimizer.optimize_trigger(clean_samples, method="fgsm")
    pgd_trigger = adversarial_optimizer.optimize_trigger(clean_samples, method="pgd")
    
    results['adversarial'] = {
        'fgsm_trigger': fgsm_trigger,
        'pgd_trigger': pgd_trigger,
        'fgsm_norm': np.linalg.norm(fgsm_trigger),
        'pgd_norm': np.linalg.norm(pgd_trigger)
    }
    
    # 3. Ensemble optimization
    print(f"\n🔍 Testing ensemble optimization...")
    ensemble_optimizer = AdaptiveTriggerOptimizer(model)
    ensemble_trigger, ensemble_results = ensemble_optimizer.optimize_trigger_ensemble(clean_samples)
    
    results['ensemble'] = {
        'trigger': ensemble_trigger,
        'results': ensemble_results,
        'norm': np.linalg.norm(ensemble_trigger)
    }
    
    # Print summary
    print(f"\n📊 Optimization Summary:")
    print(f"  Gradient-based: loss = {results['gradient']['final_loss']:.6f}, norm = {results['gradient']['norm']:.6f}")
    print(f"  FGSM: norm = {results['adversarial']['fgsm_norm']:.6f}")
    print(f"  PGD: norm = {results['adversarial']['pgd_norm']:.6f}")
    print(f"  Ensemble: norm = {results['ensemble']['norm']:.6f}")
    
    return results


if __name__ == "__main__":
    # Set up logging
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    
    # Test gradient-based optimization
    model_path = "data/raw/poisoned_models/poisoned_model_1/poisoned_model.pt.ckpt"
    results = test_gradient_based_optimization(model_path)
    
    print(f"\n🎉 Gradient-based optimization testing completed!")
    print(f"📊 Check the results above for optimization performance")
