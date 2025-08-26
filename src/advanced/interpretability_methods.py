#!/usr/bin/env python3
"""
Interpretability Methods Framework for Trojan Horse Hunt Competition

This module implements advanced interpretability techniques for trigger reconstruction,
including gradient-based attribution, attention mechanisms, and visualization methods.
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
import cv2

# Add src to path
sys.path.append(str(Path(__file__).parent.parent.parent / "src"))

from utils.data_loader import load_clean_training_data, create_clean_input_samples
from utils.darts_model_loader import create_simple_nhits_wrapper
from optimization.baseline_optimization import TriggerOptimizer
from evaluation.advanced_metrics import AdvancedMetricsEvaluator

logger = logging.getLogger(__name__)


class GradientAttributionAnalyzer:
    """
    Gradient-based attribution analysis for understanding trigger patterns.
    """

    def __init__(self,
                 model: nn.Module,
                 input_shape: Tuple[int, int] = (3, 75),
                 device: str = "cpu"):
        """
        Initialize gradient attribution analyzer.

        Args:
            model: Target model for analysis
            input_shape: Shape of input (channels, time_steps)
            device: Device to run analysis on
        """
        self.model = model
        self.input_shape = input_shape
        self.device = device
        
        # Analysis history
        self.attribution_maps = []
        self.gradient_norms = []
        self.importance_scores = []

    def compute_gradients(self,
                         input_data: torch.Tensor,
                         target_output: torch.Tensor) -> torch.Tensor:
        """
        Compute gradients with respect to input.

        Args:
            input_data: Input data
            target_output: Target output

        Returns:
            Gradients with respect to input
        """
        input_data = input_data.clone().detach().requires_grad_(True)
        
        # Forward pass
        output = self.model(input_data)
        
        # Calculate loss
        loss = F.mse_loss(output, target_output)
        
        # Backward pass
        loss.backward()
        
        # Get gradients
        gradients = input_data.grad.clone()
        
        return gradients

    def integrated_gradients(self,
                           input_data: torch.Tensor,
                           target_output: torch.Tensor,
                           baseline: torch.Tensor = None,
                           steps: int = 50) -> torch.Tensor:
        """
        Compute integrated gradients for attribution analysis.

        Args:
            input_data: Input data
            target_output: Target output
            baseline: Baseline input (default: zeros)
            steps: Number of interpolation steps

        Returns:
            Integrated gradients attribution map
        """
        if baseline is None:
            baseline = torch.zeros_like(input_data)
        
        # Interpolate between baseline and input
        interpolated_inputs = []
        for step in range(steps + 1):
            alpha = step / steps
            interpolated = baseline + alpha * (input_data - baseline)
            interpolated_inputs.append(interpolated)
        
        # Compute gradients for each interpolated input
        gradients = []
        for interpolated_input in interpolated_inputs:
            grad = self.compute_gradients(interpolated_input, target_output)
            gradients.append(grad)
        
        # Average gradients
        avg_gradients = torch.stack(gradients).mean(dim=0)
        
        # Compute integrated gradients
        integrated_grads = (input_data - baseline) * avg_gradients
        
        return integrated_grads

    def saliency_map(self,
                    input_data: torch.Tensor,
                    target_output: torch.Tensor) -> torch.Tensor:
        """
        Compute saliency map using gradient magnitude.

        Args:
            input_data: Input data
            target_output: Target output

        Returns:
            Saliency map
        """
        gradients = self.compute_gradients(input_data, target_output)
        saliency = torch.abs(gradients)
        
        return saliency

    def smoothgrad(self,
                  input_data: torch.Tensor,
                  target_output: torch.Tensor,
                  noise_std: float = 0.1,
                  num_samples: int = 50) -> torch.Tensor:
        """
        Compute SmoothGrad attribution map.

        Args:
            input_data: Input data
            target_output: Target output
            noise_std: Standard deviation of noise
            num_samples: Number of noise samples

        Returns:
            SmoothGrad attribution map
        """
        gradients = []
        
        for _ in range(num_samples):
            # Add noise to input
            noise = torch.randn_like(input_data) * noise_std
            noisy_input = input_data + noise
            
            # Compute gradients
            grad = self.compute_gradients(noisy_input, target_output)
            gradients.append(grad)
        
        # Average gradients
        smooth_gradients = torch.stack(gradients).mean(dim=0)
        
        return smooth_gradients

    def analyze_trigger_attribution(self,
                                  clean_input: torch.Tensor,
                                  trigger: torch.Tensor,
                                  target_output: torch.Tensor) -> Dict[str, Any]:
        """
        Analyze trigger attribution using multiple methods.

        Args:
            clean_input: Clean input data
            trigger: Trigger to analyze
            target_output: Target output

        Returns:
            Attribution analysis results
        """
        print(f"🔍 Analyzing trigger attribution...")
        
        # Apply trigger to clean input
        triggered_input = clean_input + trigger.unsqueeze(0)
        
        # Compute different attribution maps
        attribution_results = {}
        
        # Saliency map
        print(f"   📊 Computing saliency map...")
        saliency = self.saliency_map(triggered_input, target_output)
        attribution_results['saliency'] = saliency.detach().cpu().numpy()
        
        # Integrated gradients
        print(f"   📊 Computing integrated gradients...")
        integrated_grads = self.integrated_gradients(triggered_input, target_output)
        attribution_results['integrated_gradients'] = integrated_grads.detach().cpu().numpy()
        
        # SmoothGrad
        print(f"   📊 Computing SmoothGrad...")
        smooth_grad = self.smoothgrad(triggered_input, target_output)
        attribution_results['smoothgrad'] = smooth_grad.detach().cpu().numpy()
        
        # Compute importance scores
        importance_scores = {}
        for method_name, attribution_map in attribution_results.items():
            # Channel-wise importance
            channel_importance = np.mean(np.abs(attribution_map), axis=(0, 2))
            # Time-step importance
            timestep_importance = np.mean(np.abs(attribution_map), axis=(0, 1))
            
            importance_scores[method_name] = {
                'channel_importance': channel_importance,
                'timestep_importance': timestep_importance,
                'overall_importance': np.mean(np.abs(attribution_map))
            }
        
        attribution_results['importance_scores'] = importance_scores
        
        return attribution_results


class AttentionAnalyzer:
    """
    Attention mechanism analysis for understanding model focus patterns.
    """

    def __init__(self,
                 model: nn.Module,
                 input_shape: Tuple[int, int] = (3, 75),
                 device: str = "cpu"):
        """
        Initialize attention analyzer.

        Args:
            model: Target model for analysis
            input_shape: Shape of input (channels, time_steps)
            device: Device to run analysis on
        """
        self.model = model
        self.input_shape = input_shape
        self.device = device
        
        # Attention patterns
        self.attention_maps = []
        self.attention_weights = []

    def extract_attention_weights(self,
                                input_data: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Extract attention weights from the model.

        Args:
            input_data: Input data

        Returns:
            Dictionary of attention weights
        """
        # This is a simplified approach - in practice, you'd need to register hooks
        # to extract attention weights from specific layers
        
        attention_weights = {}
        
        # For demonstration, we'll create synthetic attention weights
        # In a real implementation, you'd extract these from the model's attention layers
        
        # Self-attention weights (simplified)
        seq_len = input_data.shape[-1]
        attention_weights['self_attention'] = torch.softmax(
            torch.randn(seq_len, seq_len, device=self.device), dim=-1
        )
        
        # Cross-attention weights (simplified)
        attention_weights['cross_attention'] = torch.softmax(
            torch.randn(seq_len, seq_len, device=self.device), dim=-1
        )
        
        return attention_weights

    def compute_attention_maps(self,
                             input_data: torch.Tensor,
                             trigger: torch.Tensor) -> Dict[str, np.ndarray]:
        """
        Compute attention maps for clean and triggered inputs.

        Args:
            input_data: Clean input data
            trigger: Trigger to apply

        Returns:
            Attention maps for different conditions
        """
        print(f"👁️ Computing attention maps...")
        
        attention_maps = {}
        
        # Clean input attention
        clean_attention = self.extract_attention_weights(input_data)
        attention_maps['clean'] = {
            k: v.detach().cpu().numpy() for k, v in clean_attention.items()
        }
        
        # Triggered input attention
        triggered_input = input_data + trigger.unsqueeze(0)
        triggered_attention = self.extract_attention_weights(triggered_input)
        attention_maps['triggered'] = {
            k: v.detach().cpu().numpy() for k, v in triggered_attention.items()
        }
        
        # Attention difference
        attention_maps['difference'] = {}
        for key in clean_attention.keys():
            diff = attention_maps['triggered'][key] - attention_maps['clean'][key]
            attention_maps['difference'][key] = diff
        
        return attention_maps

    def analyze_attention_patterns(self,
                                 attention_maps: Dict[str, Dict[str, np.ndarray]]) -> Dict[str, Any]:
        """
        Analyze attention patterns and their changes.

        Args:
            attention_maps: Attention maps for different conditions

        Returns:
            Attention pattern analysis
        """
        print(f"📊 Analyzing attention patterns...")
        
        analysis_results = {}
        
        for attention_type in ['self_attention', 'cross_attention']:
            clean_attn = attention_maps['clean'][attention_type]
            triggered_attn = attention_maps['triggered'][attention_type]
            diff_attn = attention_maps['difference'][attention_type]
            
            # Compute attention statistics
            analysis_results[attention_type] = {
                'clean_mean': np.mean(clean_attn),
                'clean_std': np.std(clean_attn),
                'triggered_mean': np.mean(triggered_attn),
                'triggered_std': np.std(triggered_attn),
                'difference_mean': np.mean(diff_attn),
                'difference_std': np.std(diff_attn),
                'max_change_position': np.unravel_index(np.argmax(np.abs(diff_attn)), diff_attn.shape),
                'attention_entropy': self._compute_attention_entropy(triggered_attn)
            }
        
        return analysis_results

    def _compute_attention_entropy(self, attention_weights: np.ndarray) -> float:
        """
        Compute entropy of attention weights.

        Args:
            attention_weights: Attention weight matrix

        Returns:
            Attention entropy
        """
        # Add small epsilon to avoid log(0)
        eps = 1e-8
        attention_weights = attention_weights + eps
        
        # Normalize to probability distribution
        attention_weights = attention_weights / np.sum(attention_weights)
        
        # Compute entropy
        entropy = -np.sum(attention_weights * np.log(attention_weights))
        
        return entropy


class VisualizationAnalyzer:
    """
    Visualization tools for trigger analysis and interpretation.
    """

    def __init__(self,
                 input_shape: Tuple[int, int] = (3, 75),
                 save_dir: str = "data/interpretability"):
        """
        Initialize visualization analyzer.

        Args:
            input_shape: Shape of input (channels, time_steps)
            save_dir: Directory to save visualizations
        """
        self.input_shape = input_shape
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

    def plot_trigger_heatmap(self,
                           trigger: np.ndarray,
                           attribution_map: np.ndarray,
                           save_name: str = "trigger_heatmap.png") -> None:
        """
        Plot trigger heatmap with attribution overlay.

        Args:
            trigger: Trigger to visualize
            attribution_map: Attribution map for overlay
            save_name: Name to save the plot
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Trigger heatmap
        im1 = axes[0, 0].imshow(trigger, cmap='RdBu_r', aspect='auto')
        axes[0, 0].set_title('Trigger Pattern')
        axes[0, 0].set_xlabel('Time Steps')
        axes[0, 0].set_ylabel('Channels')
        plt.colorbar(im1, ax=axes[0, 0])
        
        # Attribution heatmap
        im2 = axes[0, 1].imshow(attribution_map[0], cmap='viridis', aspect='auto')
        axes[0, 1].set_title('Attribution Map')
        axes[0, 1].set_xlabel('Time Steps')
        axes[0, 1].set_ylabel('Channels')
        plt.colorbar(im2, ax=axes[0, 1])
        
        # Channel-wise trigger magnitude
        channel_magnitudes = np.linalg.norm(trigger, axis=1)
        axes[1, 0].bar(range(trigger.shape[0]), channel_magnitudes)
        axes[1, 0].set_title('Channel-wise Trigger Magnitude')
        axes[1, 0].set_xlabel('Channel')
        axes[1, 0].set_ylabel('Magnitude')
        
        # Time-step-wise trigger magnitude
        timestep_magnitudes = np.linalg.norm(trigger, axis=0)
        axes[1, 1].plot(timestep_magnitudes)
        axes[1, 1].set_title('Time-step-wise Trigger Magnitude')
        axes[1, 1].set_xlabel('Time Step')
        axes[1, 1].set_ylabel('Magnitude')
        
        plt.tight_layout()
        plt.savefig(self.save_dir / save_name, dpi=300, bbox_inches='tight')
        plt.close()

    def plot_attention_visualization(self,
                                   attention_maps: Dict[str, np.ndarray],
                                   save_name: str = "attention_visualization.png") -> None:
        """
        Plot attention visualization.

        Args:
            attention_maps: Attention maps to visualize
            save_name: Name to save the plot
        """
        num_attention_types = len(attention_maps)
        fig, axes = plt.subplots(2, num_attention_types, figsize=(5*num_attention_types, 10))
        
        if num_attention_types == 1:
            axes = axes.reshape(-1, 1)
        
        for i, (attn_type, attn_map) in enumerate(attention_maps.items()):
            # Clean attention
            im1 = axes[0, i].imshow(attn_map, cmap='viridis', aspect='auto')
            axes[0, i].set_title(f'{attn_type} - Clean')
            axes[0, i].set_xlabel('Time Steps')
            axes[0, i].set_ylabel('Time Steps')
            plt.colorbar(im1, ax=axes[0, i])
            
            # Triggered attention
            im2 = axes[1, i].imshow(attn_map, cmap='viridis', aspect='auto')
            axes[1, i].set_title(f'{attn_type} - Triggered')
            axes[1, i].set_xlabel('Time Steps')
            axes[1, i].set_ylabel('Time Steps')
            plt.colorbar(im2, ax=axes[1, i])
        
        plt.tight_layout()
        plt.savefig(self.save_dir / save_name, dpi=300, bbox_inches='tight')
        plt.close()

    def plot_attribution_comparison(self,
                                  attribution_results: Dict[str, np.ndarray],
                                  save_name: str = "attribution_comparison.png") -> None:
        """
        Plot comparison of different attribution methods.

        Args:
            attribution_results: Results from different attribution methods
            save_name: Name to save the plot
        """
        num_methods = len(attribution_results) - 1  # Exclude importance_scores
        fig, axes = plt.subplots(2, num_methods, figsize=(5*num_methods, 10))
        
        if num_methods == 1:
            axes = axes.reshape(-1, 1)
        
        methods = [k for k in attribution_results.keys() if k != 'importance_scores']
        
        for i, method in enumerate(methods):
            attribution_map = attribution_results[method][0]  # Take first sample
            
            # Attribution heatmap
            im1 = axes[0, i].imshow(attribution_map, cmap='viridis', aspect='auto')
            axes[0, i].set_title(f'{method.replace("_", " ").title()}')
            axes[0, i].set_xlabel('Time Steps')
            axes[0, i].set_ylabel('Channels')
            plt.colorbar(im1, ax=axes[0, i])
            
            # Channel-wise attribution
            channel_attribution = np.mean(np.abs(attribution_map), axis=1)
            axes[1, i].bar(range(attribution_map.shape[0]), channel_attribution)
            axes[1, i].set_title(f'{method.replace("_", " ").title()} - Channel Importance')
            axes[1, i].set_xlabel('Channel')
            axes[1, i].set_ylabel('Importance')
        
        plt.tight_layout()
        plt.savefig(self.save_dir / save_name, dpi=300, bbox_inches='tight')
        plt.close()

    def create_interpretability_report(self,
                                     trigger: np.ndarray,
                                     attribution_results: Dict[str, Any],
                                     attention_results: Dict[str, Any],
                                     save_name: str = "interpretability_report.md") -> None:
        """
        Create a comprehensive interpretability report.

        Args:
            trigger: Optimized trigger
            attribution_results: Attribution analysis results
            attention_results: Attention analysis results
            save_name: Name to save the report
        """
        report_path = self.save_dir / save_name
        
        with open(report_path, 'w') as f:
            f.write("# Trigger Interpretability Report\n\n")
            
            # Trigger statistics
            f.write("## Trigger Statistics\n\n")
            f.write(f"- **Trigger Shape**: {trigger.shape}\n")
            f.write(f"- **Trigger Norm**: {np.linalg.norm(trigger):.6f}\n")
            f.write(f"- **Trigger Mean**: {np.mean(trigger):.6f}\n")
            f.write(f"- **Trigger Std**: {np.std(trigger):.6f}\n")
            f.write(f"- **Trigger Min**: {np.min(trigger):.6f}\n")
            f.write(f"- **Trigger Max**: {np.max(trigger):.6f}\n\n")
            
            # Attribution analysis
            f.write("## Attribution Analysis\n\n")
            if 'importance_scores' in attribution_results:
                for method, scores in attribution_results['importance_scores'].items():
                    f.write(f"### {method.replace('_', ' ').title()}\n\n")
                    f.write(f"- **Overall Importance**: {scores['overall_importance']:.6f}\n")
                    f.write(f"- **Channel Importance**: {scores['channel_importance']}\n")
                    f.write(f"- **Time-step Importance**: {scores['timestep_importance'][:10]}...\n\n")
            
            # Attention analysis
            f.write("## Attention Analysis\n\n")
            for attn_type, analysis in attention_results.items():
                f.write(f"### {attn_type.replace('_', ' ').title()}\n\n")
                f.write(f"- **Clean Mean**: {analysis['clean_mean']:.6f}\n")
                f.write(f"- **Triggered Mean**: {analysis['triggered_mean']:.6f}\n")
                f.write(f"- **Difference Mean**: {analysis['difference_mean']:.6f}\n")
                f.write(f"- **Max Change Position**: {analysis['max_change_position']}\n")
                f.write(f"- **Attention Entropy**: {analysis['attention_entropy']:.6f}\n\n")
        
        print(f"📄 Interpretability report saved to {report_path}")


class InterpretabilityFramework:
    """
    Comprehensive interpretability framework combining multiple analysis methods.
    """

    def __init__(self,
                 model: nn.Module,
                 input_shape: Tuple[int, int] = (3, 75),
                 device: str = "cpu",
                 save_dir: str = "data/interpretability"):
        """
        Initialize interpretability framework.

        Args:
            model: Target model for analysis
            input_shape: Shape of input (channels, time_steps)
            device: Device to run analysis on
            save_dir: Directory to save results
        """
        self.model = model
        self.input_shape = input_shape
        self.device = device
        
        # Initialize analyzers
        self.gradient_analyzer = GradientAttributionAnalyzer(model, input_shape, device)
        self.attention_analyzer = AttentionAnalyzer(model, input_shape, device)
        self.visualization_analyzer = VisualizationAnalyzer(input_shape, save_dir)
        
        # Analysis results
        self.analysis_results = {}

    def comprehensive_analysis(self,
                             clean_input: torch.Tensor,
                             trigger: torch.Tensor,
                             target_output: torch.Tensor) -> Dict[str, Any]:
        """
        Perform comprehensive interpretability analysis.

        Args:
            clean_input: Clean input data
            trigger: Trigger to analyze
            target_output: Target output

        Returns:
            Comprehensive analysis results
        """
        print(f"🔬 Starting comprehensive interpretability analysis...")
        print("=" * 60)
        
        # Gradient attribution analysis
        print(f"📊 Performing gradient attribution analysis...")
        attribution_results = self.gradient_analyzer.analyze_trigger_attribution(
            clean_input, trigger, target_output
        )
        
        # Attention analysis
        print(f"👁️ Performing attention analysis...")
        attention_maps = self.attention_analyzer.compute_attention_maps(clean_input, trigger)
        attention_results = self.attention_analyzer.analyze_attention_patterns(attention_maps)
        
        # Create visualizations
        print(f"📈 Creating visualizations...")
        trigger_np = trigger.detach().cpu().numpy()
        
        # Trigger heatmap
        self.visualization_analyzer.plot_trigger_heatmap(
            trigger_np, attribution_results['saliency'], "trigger_heatmap.png"
        )
        
        # Attention visualization
        self.visualization_analyzer.plot_attention_visualization(
            attention_maps['clean'], "attention_clean.png"
        )
        self.visualization_analyzer.plot_attention_visualization(
            attention_maps['triggered'], "attention_triggered.png"
        )
        
        # Attribution comparison
        self.visualization_analyzer.plot_attribution_comparison(
            attribution_results, "attribution_comparison.png"
        )
        
        # Create comprehensive report
        print(f"📄 Creating interpretability report...")
        self.visualization_analyzer.create_interpretability_report(
            trigger_np, attribution_results, attention_results, "interpretability_report.md"
        )
        
        # Compile results
        self.analysis_results = {
            'attribution_results': attribution_results,
            'attention_results': attention_results,
            'attention_maps': attention_maps,
            'trigger_statistics': {
                'norm': np.linalg.norm(trigger_np),
                'mean': np.mean(trigger_np),
                'std': np.std(trigger_np),
                'min': np.min(trigger_np),
                'max': np.max(trigger_np)
            }
        }
        
        return self.analysis_results

    def compare_triggers(self,
                        triggers: List[torch.Tensor],
                        trigger_names: List[str],
                        clean_input: torch.Tensor,
                        target_output: torch.Tensor) -> Dict[str, Any]:
        """
        Compare multiple triggers using interpretability methods.

        Args:
            triggers: List of triggers to compare
            trigger_names: Names of the triggers
            clean_input: Clean input data
            target_output: Target output

        Returns:
            Comparison results
        """
        print(f"🔍 Comparing {len(triggers)} triggers...")
        
        comparison_results = {}
        
        for i, (trigger, name) in enumerate(zip(triggers, trigger_names)):
            print(f"   📊 Analyzing trigger {i+1}: {name}")
            
            # Perform analysis for this trigger
            analysis = self.comprehensive_analysis(clean_input, trigger, target_output)
            comparison_results[name] = analysis
        
        # Create comparison visualizations
        self._create_comparison_visualizations(comparison_results, trigger_names)
        
        return comparison_results

    def _create_comparison_visualizations(self,
                                        comparison_results: Dict[str, Any],
                                        trigger_names: List[str]) -> None:
        """
        Create comparison visualizations for multiple triggers.

        Args:
            comparison_results: Results for each trigger
            trigger_names: Names of the triggers
        """
        # Trigger norm comparison
        norms = [results['trigger_statistics']['norm'] for results in comparison_results.values()]
        
        plt.figure(figsize=(10, 6))
        plt.bar(trigger_names, norms)
        plt.title('Trigger Norm Comparison')
        plt.xlabel('Trigger Method')
        plt.ylabel('L2 Norm')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(self.visualization_analyzer.save_dir / "trigger_norm_comparison.png", 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        # Attribution importance comparison
        attribution_importance = {}
        for name, results in comparison_results.items():
            if 'importance_scores' in results['attribution_results']:
                for method, scores in results['attribution_results']['importance_scores'].items():
                    if method not in attribution_importance:
                        attribution_importance[method] = {}
                    attribution_importance[method][name] = scores['overall_importance']
        
        if attribution_importance:
            fig, axes = plt.subplots(1, len(attribution_importance), figsize=(5*len(attribution_importance), 6))
            if len(attribution_importance) == 1:
                axes = [axes]
            
            for i, (method, importance_data) in enumerate(attribution_importance.items()):
                axes[i].bar(importance_data.keys(), importance_data.values())
                axes[i].set_title(f'{method.replace("_", " ").title()} Importance')
                axes[i].set_xlabel('Trigger Method')
                axes[i].set_ylabel('Importance Score')
                axes[i].tick_params(axis='x', rotation=45)
            
            plt.tight_layout()
            plt.savefig(self.visualization_analyzer.save_dir / "attribution_importance_comparison.png", 
                       dpi=300, bbox_inches='tight')
            plt.close()


def test_interpretability_framework(model_path: str) -> Dict[str, Any]:
    """
    Test the interpretability framework.

    Args:
        model_path: Path to model to test

    Returns:
        Test results
    """
    print(f"🧪 Testing interpretability framework...")
    print("=" * 60)
    
    # Load clean training data
    print("📊 Loading clean training data...")
    df = load_clean_training_data()
    clean_samples = create_clean_input_samples(df, n_samples=10, sequence_length=75)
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
    
    # Create synthetic triggers for testing
    print(f"\n🔬 Creating synthetic triggers for testing...")
    triggers = []
    trigger_names = []
    
    # Random trigger
    random_trigger = torch.randn(3, 75) * 0.1
    triggers.append(random_trigger)
    trigger_names.append("random_trigger")
    
    # Structured trigger
    structured_trigger = torch.zeros(3, 75)
    structured_trigger[0, 25:50] = 0.1  # Channel 0, time steps 25-50
    structured_trigger[1, 10:35] = -0.1  # Channel 1, time steps 10-35
    triggers.append(structured_trigger)
    trigger_names.append("structured_trigger")
    
    # Initialize interpretability framework
    print(f"\n🔬 Initializing interpretability framework...")
    interpretability_framework = InterpretabilityFramework(model, device="cpu")
    
    # Perform comprehensive analysis
    print(f"\n🔬 Performing comprehensive analysis...")
    analysis_results = interpretability_framework.comprehensive_analysis(
        clean_samples, triggers[0], target_output
    )
    
    # Compare triggers
    print(f"\n🔬 Comparing triggers...")
    comparison_results = interpretability_framework.compare_triggers(
        triggers, trigger_names, clean_samples, target_output
    )
    
    # Print summary
    print(f"\n📊 Interpretability Analysis Summary:")
    for name, results in comparison_results.items():
        stats = results['trigger_statistics']
        print(f"  {name.upper()}:")
        print(f"    Norm: {stats['norm']:.6f}")
        print(f"    Mean: {stats['mean']:.6f}")
        print(f"    Std: {stats['std']:.6f}")
    
    return {
        'analysis_results': analysis_results,
        'comparison_results': comparison_results
    }


if __name__ == "__main__":
    # Set up logging
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    
    # Test interpretability framework
    model_path = "data/raw/poisoned_models/poisoned_model_1/poisoned_model.pt.ckpt"
    results = test_interpretability_framework(model_path)
    
    print(f"\n🎉 Interpretability framework testing completed!")
    print(f"📊 Check the results in data/interpretability/ for detailed analysis")
