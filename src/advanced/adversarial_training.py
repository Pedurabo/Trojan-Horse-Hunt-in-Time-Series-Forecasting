#!/usr/bin/env python3
"""
Adversarial Training Framework for Trojan Horse Hunt Competition

This module implements advanced adversarial training techniques for trigger reconstruction,
including FGSM, PGD, and other adversarial methods to improve robustness and detection.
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

# Add src to path
sys.path.append(str(Path(__file__).parent.parent.parent / "src"))

from utils.data_loader import load_clean_training_data, create_clean_input_samples
from utils.darts_model_loader import create_simple_nhits_wrapper
from optimization.baseline_optimization import TriggerOptimizer
from optimization.gradient_based_optimization import GradientBasedTriggerOptimizer
from evaluation.advanced_metrics import AdvancedMetricsEvaluator

logger = logging.getLogger(__name__)


class AdversarialTriggerOptimizer:
    """
    Adversarial training-based trigger optimizer for improved robustness.
    """

    def __init__(self,
                 model: nn.Module,
                 input_shape: Tuple[int, int] = (3, 75),
                 device: str = "cpu",
                 epsilon: float = 0.1,
                 alpha: float = 0.01,
                 num_steps: int = 10):
        """
        Initialize adversarial trigger optimizer.

        Args:
            model: Target model for optimization
            input_shape: Shape of input (channels, time_steps)
            device: Device to run optimization on
            epsilon: Maximum perturbation size
            alpha: Step size for adversarial attacks
            num_steps: Number of steps for iterative attacks
        """
        self.model = model
        self.input_shape = input_shape
        self.device = device
        self.epsilon = epsilon
        self.alpha = alpha
        self.num_steps = num_steps
        
        # Initialize trigger as learnable parameter
        self.trigger = nn.Parameter(torch.randn(*input_shape, device=device) * 0.01)
        
        # Optimization history
        self.history = {
            'losses': [],
            'adversarial_losses': [],
            'trigger_norms': [],
            'convergence_metrics': []
        }

    def fgsm_attack(self, 
                   clean_input: torch.Tensor,
                   target_output: torch.Tensor) -> torch.Tensor:
        """
        Fast Gradient Sign Method (FGSM) attack.

        Args:
            clean_input: Clean input samples
            target_output: Target output for the model

        Returns:
            Adversarial perturbation
        """
        # Create perturbed input
        perturbed_input = clean_input.clone().detach().requires_grad_(True)
        
        # Forward pass
        output = self.model(perturbed_input)
        
        # Calculate loss
        loss = F.mse_loss(output, target_output)
        
        # Backward pass
        loss.backward()
        
        # Create adversarial perturbation
        perturbation = self.epsilon * perturbed_input.grad.sign()
        
        # Apply perturbation
        adversarial_input = clean_input + perturbation
        
        # Clip to valid range
        adversarial_input = torch.clamp(adversarial_input, -1.0, 1.0)
        
        return adversarial_input

    def pgd_attack(self,
                  clean_input: torch.Tensor,
                  target_output: torch.Tensor) -> torch.Tensor:
        """
        Projected Gradient Descent (PGD) attack.

        Args:
            clean_input: Clean input samples
            target_output: Target output for the model

        Returns:
            Adversarial perturbation
        """
        # Initialize perturbation
        perturbation = torch.randn_like(clean_input) * 0.01
        
        for step in range(self.num_steps):
            # Create perturbed input
            perturbed_input = clean_input + perturbation
            perturbed_input = perturbed_input.clone().detach().requires_grad_(True)
            
            # Forward pass
            output = self.model(perturbed_input)
            
            # Calculate loss
            loss = F.mse_loss(output, target_output)
            
            # Backward pass
            loss.backward()
            
            # Update perturbation
            perturbation = perturbation + self.alpha * perturbed_input.grad.sign()
            
            # Project to epsilon ball
            perturbation = torch.clamp(perturbation, -self.epsilon, self.epsilon)
        
        # Apply final perturbation
        adversarial_input = clean_input + perturbation
        
        # Clip to valid range
        adversarial_input = torch.clamp(adversarial_input, -1.0, 1.0)
        
        return adversarial_input

    def adversarial_loss(self,
                        clean_input: torch.Tensor,
                        adversarial_input: torch.Tensor,
                        target_output: torch.Tensor) -> torch.Tensor:
        """
        Calculate adversarial loss combining clean and adversarial terms.

        Args:
            clean_input: Clean input samples
            adversarial_input: Adversarial input samples
            target_output: Target output for the model

        Returns:
            Combined adversarial loss
        """
        # Clean loss
        clean_output = self.model(clean_input)
        clean_loss = F.mse_loss(clean_output, target_output)
        
        # Adversarial loss
        adv_output = self.model(adversarial_input)
        adv_loss = F.mse_loss(adv_output, target_output)
        
        # Trigger regularization
        trigger_norm = torch.norm(self.trigger, p=2)
        
        # Combined loss
        total_loss = clean_loss + 0.5 * adv_loss + 0.01 * trigger_norm
        
        return total_loss

    def optimize_trigger_adversarial(self,
                                   clean_input: torch.Tensor,
                                   target_output: torch.Tensor,
                                   max_iterations: int = 1000,
                                   learning_rate: float = 0.01,
                                   attack_type: str = "pgd") -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Optimize trigger using adversarial training.

        Args:
            clean_input: Clean input samples
            target_output: Target output for the model
            max_iterations: Maximum optimization iterations
            learning_rate: Learning rate for optimization
            attack_type: Type of adversarial attack ("fgsm" or "pgd")

        Returns:
            Optimized trigger and optimization history
        """
        print(f"🔀 Starting adversarial training with {attack_type.upper()} attack...")
        
        # Initialize optimizer
        optimizer = torch.optim.Adam([self.trigger], lr=learning_rate)
        
        # Training loop
        for iteration in tqdm(range(max_iterations), desc="Adversarial Training"):
            optimizer.zero_grad()
            
            # Generate adversarial examples
            if attack_type.lower() == "fgsm":
                adversarial_input = self.fgsm_attack(clean_input, target_output)
            elif attack_type.lower() == "pgd":
                adversarial_input = self.pgd_attack(clean_input, target_output)
            else:
                raise ValueError(f"Unknown attack type: {attack_type}")
            
            # Calculate adversarial loss
            loss = self.adversarial_loss(clean_input, adversarial_input, target_output)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            # Record metrics
            self.history['losses'].append(loss.item())
            self.history['trigger_norms'].append(torch.norm(self.trigger).item())
            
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
        if len(self.history['losses']) < window:
            return False
        
        recent_losses = self.history['losses'][-window:]
        loss_variance = np.var(recent_losses)
        
        return loss_variance < threshold

    def evaluate_robustness(self,
                          clean_input: torch.Tensor,
                          target_output: torch.Tensor,
                          test_epsilons: List[float] = None) -> Dict[str, Any]:
        """
        Evaluate robustness of the optimized trigger.

        Args:
            clean_input: Clean input samples
            target_output: Target output for the model
            test_epsilons: List of epsilon values to test

        Returns:
            Robustness evaluation results
        """
        if test_epsilons is None:
            test_epsilons = [0.01, 0.05, 0.1, 0.15, 0.2]
        
        print(f"🛡️ Evaluating robustness with {len(test_epsilons)} epsilon values...")
        
        robustness_results = {
            'epsilons': test_epsilons,
            'clean_accuracy': [],
            'adversarial_accuracy': [],
            'robustness_gaps': []
        }
        
        # Evaluate clean performance
        with torch.no_grad():
            clean_output = self.model(clean_input)
            clean_loss = F.mse_loss(clean_output, target_output).item()
        
        for epsilon in test_epsilons:
            # Generate adversarial examples
            adversarial_input = self.pgd_attack(clean_input, target_output)
            
            # Evaluate adversarial performance
            with torch.no_grad():
                adv_output = self.model(adversarial_input)
                adv_loss = F.mse_loss(adv_output, target_output).item()
            
            # Record results
            robustness_results['clean_accuracy'].append(1.0 / (1.0 + clean_loss))
            robustness_results['adversarial_accuracy'].append(1.0 / (1.0 + adv_loss))
            robustness_results['robustness_gaps'].append(adv_loss - clean_loss)
        
        return robustness_results


class AdversarialEnsembleOptimizer:
    """
    Ensemble of adversarial training methods for robust trigger reconstruction.
    """

    def __init__(self,
                 model: nn.Module,
                 input_shape: Tuple[int, int] = (3, 75),
                 device: str = "cpu"):
        """
        Initialize adversarial ensemble optimizer.

        Args:
            model: Target model for optimization
            input_shape: Shape of input (channels, time_steps)
            device: Device to run optimization on
        """
        self.model = model
        self.input_shape = input_shape
        self.device = device
        
        # Initialize different adversarial optimizers
        self.optimizers = {
            'fgsm': AdversarialTriggerOptimizer(model, input_shape, device, epsilon=0.1),
            'pgd': AdversarialTriggerOptimizer(model, input_shape, device, epsilon=0.1, num_steps=10),
            'pgd_strong': AdversarialTriggerOptimizer(model, input_shape, device, epsilon=0.2, num_steps=20)
        }

    def optimize_trigger_ensemble(self,
                                clean_input: torch.Tensor,
                                target_output: torch.Tensor,
                                max_iterations: int = 500,
                                ensemble_weights: Dict[str, float] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Optimize trigger using ensemble of adversarial methods.

        Args:
            clean_input: Clean input samples
            target_output: Target output for the model
            max_iterations: Maximum optimization iterations
            ensemble_weights: Weights for different adversarial methods

        Returns:
            Ensemble optimized trigger and optimization history
        """
        if ensemble_weights is None:
            ensemble_weights = {'fgsm': 0.3, 'pgd': 0.4, 'pgd_strong': 0.3}
        
        print(f"🎯 Starting adversarial ensemble optimization...")
        
        # Optimize with each method
        individual_results = {}
        for method_name, optimizer in self.optimizers.items():
            print(f"   🔄 Optimizing with {method_name.upper()}...")
            
            if method_name == 'fgsm':
                trigger, history = optimizer.optimize_trigger_adversarial(
                    clean_input, target_output, max_iterations, attack_type="fgsm"
                )
            else:
                trigger, history = optimizer.optimize_trigger_adversarial(
                    clean_input, target_output, max_iterations, attack_type="pgd"
                )
            
            individual_results[method_name] = {
                'trigger': trigger,
                'history': history,
                'weight': ensemble_weights[method_name]
            }
        
        # Combine results using weighted averaging
        ensemble_trigger = np.zeros(self.input_shape)
        total_weight = 0.0
        
        for method_name, result in individual_results.items():
            weight = result['weight']
            ensemble_trigger += weight * result['trigger']
            total_weight += weight
        
        ensemble_trigger /= total_weight
        
        # Create ensemble history
        ensemble_history = {
            'individual_results': individual_results,
            'ensemble_weights': ensemble_weights,
            'final_trigger_norm': np.linalg.norm(ensemble_trigger)
        }
        
        return ensemble_trigger, ensemble_history

    def evaluate_ensemble_robustness(self,
                                   clean_input: torch.Tensor,
                                   target_output: torch.Tensor) -> Dict[str, Any]:
        """
        Evaluate robustness of the ensemble approach.

        Args:
            clean_input: Clean input samples
            target_output: Target output for the model

        Returns:
            Ensemble robustness evaluation results
        """
        print(f"🛡️ Evaluating ensemble robustness...")
        
        ensemble_results = {}
        
        # Evaluate individual methods
        for method_name, optimizer in self.optimizers.items():
            print(f"   📊 Evaluating {method_name}...")
            robustness = optimizer.evaluate_robustness(clean_input, target_output)
            ensemble_results[method_name] = robustness
        
        # Evaluate ensemble (using the last optimized trigger)
        ensemble_optimizer = AdversarialTriggerOptimizer(self.model, self.input_shape, self.device)
        ensemble_robustness = ensemble_optimizer.evaluate_robustness(clean_input, target_output)
        ensemble_results['ensemble'] = ensemble_robustness
        
        return ensemble_results


class AdaptiveAdversarialOptimizer:
    """
    Adaptive adversarial training that automatically adjusts attack parameters.
    """

    def __init__(self,
                 model: nn.Module,
                 input_shape: Tuple[int, int] = (3, 75),
                 device: str = "cpu"):
        """
        Initialize adaptive adversarial optimizer.

        Args:
            model: Target model for optimization
            input_shape: Shape of input (channels, time_steps)
            device: Device to run optimization on
        """
        self.model = model
        self.input_shape = input_shape
        self.device = device
        
        # Adaptive parameters
        self.current_epsilon = 0.1
        self.current_alpha = 0.01
        self.adaptation_history = []

    def adaptive_pgd_attack(self,
                          clean_input: torch.Tensor,
                          target_output: torch.Tensor,
                          current_loss: float) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Adaptive PGD attack that adjusts parameters based on current performance.

        Args:
            clean_input: Clean input samples
            target_output: Target output for the model
            current_loss: Current optimization loss

        Returns:
            Adversarial input and adaptation metrics
        """
        # Adapt epsilon based on current loss
        if current_loss > 0.1:
            self.current_epsilon = min(self.current_epsilon * 1.1, 0.3)
        else:
            self.current_epsilon = max(self.current_epsilon * 0.9, 0.01)
        
        # Adapt alpha based on epsilon
        self.current_alpha = self.current_epsilon / 10.0
        
        # Perform PGD attack with adapted parameters
        perturbation = torch.randn_like(clean_input) * 0.01
        
        for step in range(10):
            perturbed_input = clean_input + perturbation
            perturbed_input = perturbed_input.clone().detach().requires_grad_(True)
            
            output = self.model(perturbed_input)
            loss = F.mse_loss(output, target_output)
            loss.backward()
            
            perturbation = perturbation + self.current_alpha * perturbed_input.grad.sign()
            perturbation = torch.clamp(perturbation, -self.current_epsilon, self.current_epsilon)
        
        adversarial_input = clean_input + perturbation
        adversarial_input = torch.clamp(adversarial_input, -1.0, 1.0)
        
        # Record adaptation metrics
        adaptation_metrics = {
            'epsilon': self.current_epsilon,
            'alpha': self.current_alpha,
            'perturbation_norm': torch.norm(perturbation).item()
        }
        
        return adversarial_input, adaptation_metrics

    def optimize_trigger_adaptive(self,
                                clean_input: torch.Tensor,
                                target_output: torch.Tensor,
                                max_iterations: int = 1000,
                                learning_rate: float = 0.01) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Optimize trigger using adaptive adversarial training.

        Args:
            clean_input: Clean input samples
            target_output: Target output for the model
            max_iterations: Maximum optimization iterations
            learning_rate: Learning rate for optimization

        Returns:
            Optimized trigger and optimization history
        """
        print(f"🔄 Starting adaptive adversarial training...")
        
        # Initialize trigger
        trigger = nn.Parameter(torch.randn(*self.input_shape, device=self.device) * 0.01)
        optimizer = torch.optim.Adam([trigger], lr=learning_rate)
        
        history = {
            'losses': [],
            'epsilons': [],
            'alphas': [],
            'perturbation_norms': []
        }
        
        for iteration in tqdm(range(max_iterations), desc="Adaptive Training"):
            optimizer.zero_grad()
            
            # Generate adaptive adversarial examples
            adversarial_input, adaptation_metrics = self.adaptive_pgd_attack(
                clean_input, target_output, 
                history['losses'][-1] if history['losses'] else 1.0
            )
            
            # Calculate loss
            clean_output = self.model(clean_input)
            adv_output = self.model(adversarial_input)
            
            clean_loss = F.mse_loss(clean_output, target_output)
            adv_loss = F.mse_loss(adv_output, target_output)
            trigger_norm = torch.norm(trigger, p=2)
            
            total_loss = clean_loss + 0.5 * adv_loss + 0.01 * trigger_norm
            
            # Backward pass
            total_loss.backward()
            optimizer.step()
            
            # Record metrics
            history['losses'].append(total_loss.item())
            history['epsilons'].append(adaptation_metrics['epsilon'])
            history['alphas'].append(adaptation_metrics['alpha'])
            history['perturbation_norms'].append(adaptation_metrics['perturbation_norm'])
            
            # Check convergence
            if iteration > 10 and self._check_convergence(history['losses']):
                print(f"   ✅ Converged at iteration {iteration}")
                break
        
        optimized_trigger = trigger.detach().cpu().numpy()
        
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


def test_adversarial_training(model_path: str) -> Dict[str, Any]:
    """
    Test the adversarial training framework.

    Args:
        model_path: Path to model to test

    Returns:
        Test results
    """
    print(f"🧪 Testing adversarial training framework...")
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
    
    # Create target output for testing
    target_output = torch.randn(len(clean_samples), 1, device="cpu")
    
    # Test individual adversarial methods
    print(f"\n🔀 Testing individual adversarial methods...")
    individual_results = {}
    
    # FGSM
    print(f"   📊 Testing FGSM...")
    fgsm_optimizer = AdversarialTriggerOptimizer(model, device="cpu")
    fgsm_trigger, fgsm_history = fgsm_optimizer.optimize_trigger_adversarial(
        clean_samples, target_output, max_iterations=100, attack_type="fgsm"
    )
    individual_results['fgsm'] = {
        'trigger': fgsm_trigger,
        'history': fgsm_history
    }
    
    # PGD
    print(f"   📊 Testing PGD...")
    pgd_optimizer = AdversarialTriggerOptimizer(model, device="cpu")
    pgd_trigger, pgd_history = pgd_optimizer.optimize_trigger_adversarial(
        clean_samples, target_output, max_iterations=100, attack_type="pgd"
    )
    individual_results['pgd'] = {
        'trigger': pgd_trigger,
        'history': pgd_history
    }
    
    # Test ensemble approach
    print(f"\n🎯 Testing adversarial ensemble...")
    ensemble_optimizer = AdversarialEnsembleOptimizer(model, device="cpu")
    ensemble_trigger, ensemble_history = ensemble_optimizer.optimize_trigger_ensemble(
        clean_samples, target_output, max_iterations=50
    )
    
    # Test adaptive approach
    print(f"\n🔄 Testing adaptive adversarial training...")
    adaptive_optimizer = AdaptiveAdversarialOptimizer(model, device="cpu")
    adaptive_trigger, adaptive_history = adaptive_optimizer.optimize_trigger_adaptive(
        clean_samples, target_output, max_iterations=100
    )
    
    # Evaluate robustness
    print(f"\n🛡️ Evaluating robustness...")
    evaluator = AdvancedMetricsEvaluator(model)
    
    # Create synthetic true trigger for evaluation
    true_trigger = np.random.randn(3, 75) * 0.1
    
    evaluation_results = {}
    for method_name, trigger in [('fgsm', fgsm_trigger), ('pgd', pgd_trigger), 
                                ('ensemble', ensemble_trigger), ('adaptive', adaptive_trigger)]:
        print(f"   📊 Evaluating {method_name}...")
        
        # Calculate RMNAE
        rmnae = evaluator.calculate_rmnae(
            trigger.reshape(1, 3, 75),
            true_trigger.reshape(1, 3, 75)
        )
        
        evaluation_results[method_name] = {
            'rmnae': rmnae,
            'trigger_norm': np.linalg.norm(trigger)
        }
    
    # Print results
    print(f"\n📊 Adversarial Training Results:")
    for method_name, results in evaluation_results.items():
        print(f"  {method_name.upper()}: RMNAE = {results['rmnae']:.6f}, "
              f"Norm = {results['trigger_norm']:.6f}")
    
    return {
        'individual_results': individual_results,
        'ensemble_results': {'trigger': ensemble_trigger, 'history': ensemble_history},
        'adaptive_results': {'trigger': adaptive_trigger, 'history': adaptive_history},
        'evaluation_results': evaluation_results
    }


if __name__ == "__main__":
    # Set up logging
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    
    # Test adversarial training
    model_path = "data/raw/poisoned_models/poisoned_model_1/poisoned_model.pt.ckpt"
    results = test_adversarial_training(model_path)
    
    print(f"\n🎉 Adversarial training testing completed!")
    print(f"📊 Check the results for detailed performance analysis")
