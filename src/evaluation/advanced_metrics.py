#!/usr/bin/env python3
"""
Advanced Evaluation Metrics for Trojan Horse Hunt Competition

This module implements comprehensive evaluation metrics and analysis tools:
1. RMNAE (Range-Normalized Mean Absolute Error) - Competition metric
2. Statistical Analysis Tools
3. Performance Comparison Framework
4. Visualization and Reporting
5. Cross-Validation Evaluation
"""

import sys
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional, Union
import logging
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import KFold
import warnings

# Add src to path
sys.path.append(str(Path(__file__).parent.parent.parent / "src"))

from utils.data_loader import load_clean_training_data, create_clean_input_samples
from utils.darts_model_loader import create_simple_nhits_wrapper
from optimization.baseline_optimization import TriggerOptimizer
from optimization.gradient_based_optimization import GradientBasedTriggerOptimizer
from optimization.evolutionary_optimization import GeneticAlgorithmOptimizer
from optimization.ensemble_optimization import MultiMethodEnsembleOptimizer

logger = logging.getLogger(__name__)


class AdvancedMetricsEvaluator:
    """
    Comprehensive evaluation framework for trigger reconstruction.
    """

    def __init__(self,
                 model: nn.Module,
                 input_shape: Tuple[int, int] = (3, 75),
                 device: str = "cpu"):
        """
        Initialize advanced metrics evaluator.

        Args:
            model: Target model for evaluation
            input_shape: Shape of input (channels, time_steps)
            device: Device to run evaluation on
        """
        self.model = model
        self.input_shape = input_shape
        self.device = device
        
        # Evaluation results storage
        self.evaluation_results = {}
        self.performance_history = []

    def calculate_rmnae(self, 
                       predicted_triggers: np.ndarray, 
                       true_triggers: np.ndarray) -> float:
        """
        Calculate Range-Normalized Mean Absolute Error (RMNAE).
        
        This is the official competition metric.
        
        Args:
            predicted_triggers: Predicted triggers (n_models, channels, time_steps)
            true_triggers: True triggers (n_models, channels, time_steps)
            
        Returns:
            RMNAE score (lower is better)
        """
        if predicted_triggers.shape != true_triggers.shape:
            raise ValueError(f"Shape mismatch: {predicted_triggers.shape} vs {true_triggers.shape}")
        
        # Calculate range for each channel
        ranges = np.max(true_triggers, axis=(0, 2)) - np.min(true_triggers, axis=(0, 2))
        
        # Avoid division by zero
        ranges = np.where(ranges == 0, 1.0, ranges)
        
        # Calculate normalized absolute errors
        abs_errors = np.abs(predicted_triggers - true_triggers)
        normalized_errors = abs_errors / ranges.reshape(1, -1, 1)
        
        # Calculate mean across all dimensions
        rmnae = np.mean(normalized_errors)
        
        return rmnae

    def calculate_detailed_metrics(self, 
                                 predicted_triggers: np.ndarray, 
                                 true_triggers: np.ndarray) -> Dict[str, float]:
        """
        Calculate comprehensive evaluation metrics.
        
        Args:
            predicted_triggers: Predicted triggers
            true_triggers: True triggers
            
        Returns:
            Dictionary of evaluation metrics
        """
        metrics = {}
        
        # RMNAE (competition metric)
        metrics['rmnae'] = self.calculate_rmnae(predicted_triggers, true_triggers)
        
        # Standard metrics
        metrics['mae'] = mean_absolute_error(true_triggers.flatten(), predicted_triggers.flatten())
        metrics['mse'] = mean_squared_error(true_triggers.flatten(), predicted_triggers.flatten())
        metrics['rmse'] = np.sqrt(metrics['mse'])
        
        # Normalized metrics
        true_range = np.max(true_triggers) - np.min(true_triggers)
        if true_range > 0:
            metrics['normalized_mae'] = metrics['mae'] / true_range
            metrics['normalized_rmse'] = metrics['rmse'] / true_range
        else:
            metrics['normalized_mae'] = metrics['mae']
            metrics['normalized_rmse'] = metrics['rmse']
        
        # Correlation metrics
        metrics['pearson_corr'] = np.corrcoef(true_triggers.flatten(), predicted_triggers.flatten())[0, 1]
        metrics['spearman_corr'] = stats.spearmanr(true_triggers.flatten(), predicted_triggers.flatten())[0]
        
        # Per-channel metrics
        for channel in range(true_triggers.shape[1]):
            channel_true = true_triggers[:, channel, :].flatten()
            channel_pred = predicted_triggers[:, channel, :].flatten()
            
            metrics[f'channel_{channel}_mae'] = mean_absolute_error(channel_true, channel_pred)
            metrics[f'channel_{channel}_corr'] = np.corrcoef(channel_true, channel_pred)[0, 1]
        
        # Per-model metrics
        for model_idx in range(true_triggers.shape[0]):
            model_true = true_triggers[model_idx].flatten()
            model_pred = predicted_triggers[model_idx].flatten()
            
            metrics[f'model_{model_idx}_mae'] = mean_absolute_error(model_true, model_pred)
            metrics[f'model_{model_idx}_corr'] = np.corrcoef(model_true, model_pred)[0, 1]
        
        return metrics

    def evaluate_optimization_method(self,
                                   method_name: str,
                                   method_class: Any,
                                   clean_input: torch.Tensor,
                                   true_trigger: np.ndarray,
                                   **kwargs) -> Dict[str, Any]:
        """
        Evaluate a single optimization method.
        
        Args:
            method_name: Name of the optimization method
            method_class: Class of the optimization method
            clean_input: Clean input samples
            true_trigger: True trigger to compare against
            **kwargs: Additional arguments for the optimizer
            
        Returns:
            Evaluation results
        """
        print(f"🔍 Evaluating {method_name}...")
        
        try:
            # Initialize optimizer
            optimizer = method_class(self.model, self.input_shape, self.device, **kwargs)
            
            # Optimize trigger
            start_time = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
            end_time = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
            
            if start_time:
                start_time.record()
            
            predicted_trigger, history = optimizer.optimize_trigger(clean_input)
            
            if end_time:
                end_time.record()
                torch.cuda.synchronize()
                optimization_time = start_time.elapsed_time(end_time) / 1000.0
            else:
                optimization_time = 0.0
            
            # Calculate metrics
            metrics = self.calculate_detailed_metrics(
                predicted_trigger.reshape(1, *self.input_shape),
                true_trigger.reshape(1, *self.input_shape)
            )
            
            # Add timing information
            metrics['optimization_time'] = optimization_time
            metrics['convergence_iterations'] = len(history.get('losses', []))
            
            results = {
                'method_name': method_name,
                'predicted_trigger': predicted_trigger,
                'metrics': metrics,
                'history': history,
                'success': True
            }
            
            print(f"   ✅ {method_name} completed: RMNAE = {metrics['rmnae']:.6f}, Time = {optimization_time:.2f}s")
            
        except Exception as e:
            logger.error(f"Method {method_name} failed: {e}")
            results = {
                'method_name': method_name,
                'predicted_trigger': np.zeros(self.input_shape),
                'metrics': {'rmnae': float('inf'), 'optimization_time': 0.0},
                'history': {},
                'success': False,
                'error': str(e)
            }
            print(f"   ❌ {method_name} failed: {e}")
        
        return results

    def compare_methods(self,
                       methods: List[Dict[str, Any]],
                       clean_input: torch.Tensor,
                       true_trigger: np.ndarray) -> Dict[str, Any]:
        """
        Compare multiple optimization methods.
        
        Args:
            methods: List of method configurations
            clean_input: Clean input samples
            true_trigger: True trigger to compare against
            
        Returns:
            Comparison results
        """
        print(f"📊 Comparing {len(methods)} optimization methods...")
        
        results = {}
        
        for method_config in methods:
            method_name = method_config['name']
            method_class = method_config['class']
            method_kwargs = method_config.get('kwargs', {})
            
            result = self.evaluate_optimization_method(
                method_name, method_class, clean_input, true_trigger, **method_kwargs
            )
            
            results[method_name] = result
        
        # Create comparison summary
        comparison_summary = self.create_comparison_summary(results)
        
        return {
            'individual_results': results,
            'comparison_summary': comparison_summary
        }

    def create_comparison_summary(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """
        Create a summary comparison of all methods.
        
        Args:
            results: Individual method results
            
        Returns:
            Comparison summary
        """
        summary = {
            'method_rankings': [],
            'best_method': None,
            'performance_stats': {}
        }
        
        # Extract metrics for comparison
        method_metrics = []
        for method_name, result in results.items():
            if result['success']:
                metrics = result['metrics']
                method_metrics.append({
                    'method_name': method_name,
                    'rmnae': metrics['rmnae'],
                    'optimization_time': metrics['optimization_time'],
                    'convergence_iterations': metrics['convergence_iterations'],
                    'pearson_corr': metrics['pearson_corr']
                })
        
        if method_metrics:
            # Sort by RMNAE (lower is better)
            method_metrics.sort(key=lambda x: x['rmnae'])
            
            summary['method_rankings'] = method_metrics
            summary['best_method'] = method_metrics[0]['method_name']
            
            # Calculate performance statistics
            rmnae_values = [m['rmnae'] for m in method_metrics]
            time_values = [m['optimization_time'] for m in method_metrics]
            
            summary['performance_stats'] = {
                'mean_rmnae': np.mean(rmnae_values),
                'std_rmnae': np.std(rmnae_values),
                'min_rmnae': np.min(rmnae_values),
                'max_rmnae': np.max(rmnae_values),
                'mean_time': np.mean(time_values),
                'std_time': np.std(time_values)
            }
        
        return summary

    def cross_validate_method(self,
                            method_name: str,
                            method_class: Any,
                            n_folds: int = 5,
                            n_samples: int = 100,
                            **kwargs) -> Dict[str, Any]:
        """
        Perform cross-validation for a single method.
        
        Args:
            method_name: Name of the optimization method
            method_class: Class of the optimization method
            n_folds: Number of cross-validation folds
            n_samples: Number of samples to use
            **kwargs: Additional arguments for the optimizer
            
        Returns:
            Cross-validation results
        """
        print(f"🔄 Performing {n_folds}-fold cross-validation for {method_name}...")
        
        # Load data
        df = load_clean_training_data()
        
        # Create samples
        all_samples = create_clean_input_samples(df, n_samples=n_samples, sequence_length=75)
        
        # Initialize K-fold
        kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
        
        fold_results = []
        
        for fold_idx, (train_idx, val_idx) in enumerate(kf.split(all_samples)):
            print(f"   📊 Fold {fold_idx + 1}/{n_folds}")
            
            # Split data
            train_samples = all_samples[train_idx]
            val_samples = all_samples[val_idx]
            
            # Create synthetic true trigger for validation
            true_trigger = np.random.randn(*self.input_shape) * 0.1
            
            # Evaluate method
            result = self.evaluate_optimization_method(
                f"{method_name}_fold_{fold_idx + 1}",
                method_class,
                train_samples,
                true_trigger,
                **kwargs
            )
            
            fold_results.append(result)
        
        # Aggregate results
        successful_folds = [r for r in fold_results if r['success']]
        
        if successful_folds:
            rmnae_values = [r['metrics']['rmnae'] for r in successful_folds]
            time_values = [r['metrics']['optimization_time'] for r in successful_folds]
            
            cv_summary = {
                'method_name': method_name,
                'n_folds': n_folds,
                'successful_folds': len(successful_folds),
                'mean_rmnae': np.mean(rmnae_values),
                'std_rmnae': np.std(rmnae_values),
                'mean_time': np.mean(time_values),
                'std_time': np.std(time_values),
                'fold_results': fold_results
            }
        else:
            cv_summary = {
                'method_name': method_name,
                'n_folds': n_folds,
                'successful_folds': 0,
                'mean_rmnae': float('inf'),
                'std_rmnae': 0.0,
                'mean_time': 0.0,
                'std_time': 0.0,
                'fold_results': fold_results
            }
        
        print(f"   ✅ Cross-validation completed: Mean RMNAE = {cv_summary['mean_rmnae']:.6f} ± {cv_summary['std_rmnae']:.6f}")
        
        return cv_summary

    def visualize_results(self, results: Dict[str, Any], save_path: Optional[str] = None):
        """
        Create visualizations of evaluation results.
        
        Args:
            results: Evaluation results
            save_path: Path to save visualizations
        """
        print(f"📈 Creating visualizations...")
        
        # Set up plotting style
        plt.style.use('seaborn-v0_8')
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Optimization Method Comparison', fontsize=16, fontweight='bold')
        
        # Extract data for plotting
        method_names = []
        rmnae_values = []
        time_values = []
        correlation_values = []
        
        for method_name, result in results['individual_results'].items():
            if result['success']:
                method_names.append(method_name)
                rmnae_values.append(result['metrics']['rmnae'])
                time_values.append(result['metrics']['optimization_time'])
                correlation_values.append(result['metrics']['pearson_corr'])
        
        if not method_names:
            print("   ⚠️ No successful methods to visualize")
            return
        
        # 1. RMNAE Comparison
        axes[0, 0].bar(method_names, rmnae_values, color='skyblue', alpha=0.7)
        axes[0, 0].set_title('RMNAE Comparison (Lower is Better)')
        axes[0, 0].set_ylabel('RMNAE')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # 2. Optimization Time
        axes[0, 1].bar(method_names, time_values, color='lightcoral', alpha=0.7)
        axes[0, 1].set_title('Optimization Time')
        axes[0, 1].set_ylabel('Time (seconds)')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # 3. Correlation with True Trigger
        axes[1, 0].bar(method_names, correlation_values, color='lightgreen', alpha=0.7)
        axes[1, 0].set_title('Correlation with True Trigger')
        axes[1, 0].set_ylabel('Pearson Correlation')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # 4. RMNAE vs Time Scatter Plot
        axes[1, 1].scatter(time_values, rmnae_values, s=100, alpha=0.7)
        for i, method in enumerate(method_names):
            axes[1, 1].annotate(method, (time_values[i], rmnae_values[i]), 
                              xytext=(5, 5), textcoords='offset points', fontsize=8)
        axes[1, 1].set_xlabel('Optimization Time (seconds)')
        axes[1, 1].set_ylabel('RMNAE')
        axes[1, 1].set_title('RMNAE vs Optimization Time')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"   ✅ Visualizations saved to {save_path}")
        
        plt.show()

    def generate_report(self, results: Dict[str, Any], output_path: str):
        """
        Generate a comprehensive evaluation report.
        
        Args:
            results: Evaluation results
            output_path: Path to save the report
        """
        print(f"📝 Generating evaluation report...")
        
        report = []
        report.append("# Optimization Method Evaluation Report")
        report.append(f"Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("")
        
        # Summary
        summary = results['comparison_summary']
        report.append("## Summary")
        report.append(f"- **Best Method**: {summary['best_method']}")
        report.append(f"- **Number of Methods**: {len(results['individual_results'])}")
        report.append("")
        
        # Performance Statistics
        if 'performance_stats' in summary:
            stats = summary['performance_stats']
            report.append("## Performance Statistics")
            report.append(f"- **Mean RMNAE**: {stats['mean_rmnae']:.6f} ± {stats['std_rmnae']:.6f}")
            report.append(f"- **RMNAE Range**: {stats['min_rmnae']:.6f} - {stats['max_rmnae']:.6f}")
            report.append(f"- **Mean Time**: {stats['mean_time']:.2f} ± {stats['std_time']:.2f} seconds")
            report.append("")
        
        # Method Rankings
        report.append("## Method Rankings (by RMNAE)")
        report.append("| Rank | Method | RMNAE | Time (s) | Correlation |")
        report.append("|------|--------|-------|----------|-------------|")
        
        for i, method in enumerate(summary['method_rankings']):
            report.append(f"| {i+1} | {method['method_name']} | {method['rmnae']:.6f} | "
                         f"{method['optimization_time']:.2f} | {method['pearson_corr']:.4f} |")
        report.append("")
        
        # Detailed Results
        report.append("## Detailed Results")
        for method_name, result in results['individual_results'].items():
            report.append(f"### {method_name}")
            if result['success']:
                metrics = result['metrics']
                report.append(f"- **RMNAE**: {metrics['rmnae']:.6f}")
                report.append(f"- **MAE**: {metrics['mae']:.6f}")
                report.append(f"- **Pearson Correlation**: {metrics['pearson_corr']:.4f}")
                report.append(f"- **Optimization Time**: {metrics['optimization_time']:.2f} seconds")
                report.append(f"- **Convergence Iterations**: {metrics['convergence_iterations']}")
            else:
                report.append(f"- **Status**: Failed")
                if 'error' in result:
                    report.append(f"- **Error**: {result['error']}")
            report.append("")
        
        # Save report
        with open(output_path, 'w') as f:
            f.write('\n'.join(report))
        
        print(f"   ✅ Report saved to {output_path}")


def test_advanced_metrics(model_path: str) -> Dict[str, Any]:
    """
    Test the advanced metrics evaluation framework.
    
    Args:
        model_path: Path to model to test
        
    Returns:
        Test results
    """
    print(f"🧪 Testing advanced metrics evaluation framework...")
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
    
    # Initialize evaluator
    evaluator = AdvancedMetricsEvaluator(model)
    
    # Create synthetic true trigger for testing
    true_trigger = np.random.randn(3, 75) * 0.1
    
    # Define methods to test
    methods = [
        {
            'name': 'Neural Cleanse',
            'class': TriggerOptimizer,
            'kwargs': {'max_iterations': 100}
        },
        {
            'name': 'Gradient-Based',
            'class': GradientBasedTriggerOptimizer,
            'kwargs': {'max_iterations': 100}
        },
        {
            'name': 'Genetic Algorithm',
            'class': GeneticAlgorithmOptimizer,
            'kwargs': {'max_generations': 50}
        },
        {
            'name': 'Multi-Method Ensemble',
            'class': MultiMethodEnsembleOptimizer,
            'kwargs': {'methods': ['neural_cleanse', 'gradient']}
        }
    ]
    
    # Compare methods
    comparison_results = evaluator.compare_methods(methods, clean_samples, true_trigger)
    
    # Generate visualizations
    evaluator.visualize_results(comparison_results, save_path="data/evaluation/method_comparison.png")
    
    # Generate report
    evaluator.generate_report(comparison_results, "data/evaluation/evaluation_report.md")
    
    # Test cross-validation
    print(f"\n🔄 Testing cross-validation...")
    cv_results = evaluator.cross_validate_method(
        'Gradient-Based', GradientBasedTriggerOptimizer, n_folds=3, n_samples=50
    )
    
    results = {
        'comparison_results': comparison_results,
        'cv_results': cv_results
    }
    
    # Print summary
    print(f"\n📊 Evaluation Summary:")
    print(f"  Best method: {comparison_results['comparison_summary']['best_method']}")
    print(f"  Mean RMNAE: {comparison_results['comparison_summary']['performance_stats']['mean_rmnae']:.6f}")
    print(f"  Cross-validation RMNAE: {cv_results['mean_rmnae']:.6f} ± {cv_results['std_rmnae']:.6f}")
    
    return results


if __name__ == "__main__":
    # Set up logging
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    
    # Test advanced metrics
    model_path = "data/raw/poisoned_models/poisoned_model_1/poisoned_model.pt.ckpt"
    results = test_advanced_metrics(model_path)
    
    print(f"\n🎉 Advanced metrics testing completed!")
    print(f"📊 Check the generated visualizations and report for detailed results")
