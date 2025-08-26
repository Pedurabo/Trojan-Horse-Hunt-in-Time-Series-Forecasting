#!/usr/bin/env python3
"""
Cross-Validation Framework for Trojan Horse Hunt Competition

This module implements a comprehensive cross-validation framework for evaluating
optimization methods with statistical analysis and confidence intervals.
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
from sklearn.model_selection import KFold, StratifiedKFold, TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings

# Add src to path
sys.path.append(str(Path(__file__).parent.parent.parent / "src"))

from utils.data_loader import load_clean_training_data, create_clean_input_samples
from utils.darts_model_loader import create_simple_nhits_wrapper
from optimization.baseline_optimization import TriggerOptimizer
from optimization.gradient_based_optimization import GradientBasedTriggerOptimizer
from optimization.evolutionary_optimization import GeneticAlgorithmOptimizer
from optimization.ensemble_optimization import MultiMethodEnsembleOptimizer
from evaluation.advanced_metrics import AdvancedMetricsEvaluator

logger = logging.getLogger(__name__)


class CrossValidationFramework:
    """
    Comprehensive cross-validation framework for optimization method evaluation.
    """

    def __init__(self,
                 model: nn.Module,
                 input_shape: Tuple[int, int] = (3, 75),
                 device: str = "cpu"):
        """
        Initialize cross-validation framework.

        Args:
            model: Target model for evaluation
            input_shape: Shape of input (channels, time_steps)
            device: Device to run evaluation on
        """
        self.model = model
        self.input_shape = input_shape
        self.device = device
        
        # Initialize metrics evaluator
        self.metrics_evaluator = AdvancedMetricsEvaluator(model, input_shape, device)
        
        # CV results storage
        self.cv_results = {}
        self.statistical_analysis = {}

    def run_kfold_cross_validation(self,
                                  method_name: str,
                                  method_class: Any,
                                  n_folds: int = 5,
                                  n_samples: int = 100,
                                  cv_type: str = "kfold",
                                  **kwargs) -> Dict[str, Any]:
        """
        Run K-fold cross-validation for a single method.

        Args:
            method_name: Name of the optimization method
            method_class: Class of the optimization method
            n_folds: Number of cross-validation folds
            n_samples: Number of samples to use
            cv_type: Type of cross-validation ("kfold", "stratified", "timeseries")
            **kwargs: Additional arguments for the optimizer

        Returns:
            Cross-validation results
        """
        print(f"🔄 Running {n_folds}-fold {cv_type} cross-validation for {method_name}...")
        
        # Load data
        df = load_clean_training_data()
        all_samples = create_clean_input_samples(df, n_samples=n_samples, sequence_length=75)
        
        # Initialize cross-validation splitter
        if cv_type == "kfold":
            cv_splitter = KFold(n_splits=n_folds, shuffle=True, random_state=42)
        elif cv_type == "stratified":
            # For stratified CV, we need to create some stratification criteria
            # Here we'll use the mean value of each sample as a proxy
            sample_means = np.mean(all_samples, axis=(1, 2))
            sample_bins = pd.cut(sample_means, bins=5, labels=False)
            cv_splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
        elif cv_type == "timeseries":
            cv_splitter = TimeSeriesSplit(n_splits=n_folds)
        else:
            raise ValueError(f"Unknown CV type: {cv_type}")
        
        fold_results = []
        
        # Run cross-validation
        if cv_type == "stratified":
            splits = cv_splitter.split(all_samples, sample_bins)
        else:
            splits = cv_splitter.split(all_samples)
        
        for fold_idx, (train_idx, val_idx) in enumerate(splits):
            print(f"   📊 Fold {fold_idx + 1}/{n_folds}")
            
            # Split data
            train_samples = all_samples[train_idx]
            val_samples = all_samples[val_idx]
            
            # Create synthetic true trigger for validation
            true_trigger = np.random.randn(*self.input_shape) * 0.1
            
            # Evaluate method
            result = self.metrics_evaluator.evaluate_optimization_method(
                f"{method_name}_fold_{fold_idx + 1}",
                method_class,
                train_samples,
                true_trigger,
                **kwargs
            )
            
            # Add fold information
            result['fold_idx'] = fold_idx
            result['train_size'] = len(train_idx)
            result['val_size'] = len(val_idx)
            
            fold_results.append(result)
        
        # Aggregate results
        cv_summary = self._aggregate_cv_results(fold_results, method_name, n_folds)
        
        # Perform statistical analysis
        statistical_analysis = self._perform_statistical_analysis(fold_results)
        
        # Store results
        self.cv_results[method_name] = {
            'fold_results': fold_results,
            'cv_summary': cv_summary,
            'statistical_analysis': statistical_analysis
        }
        
        print(f"   ✅ Cross-validation completed: Mean RMNAE = {cv_summary['mean_rmnae']:.6f} ± {cv_summary['std_rmnae']:.6f}")
        
        return self.cv_results[method_name]

    def _aggregate_cv_results(self, fold_results: List[Dict[str, Any]], 
                            method_name: str, n_folds: int) -> Dict[str, Any]:
        """
        Aggregate cross-validation results.

        Args:
            fold_results: Results from each fold
            method_name: Name of the method
            n_folds: Number of folds

        Returns:
            Aggregated results
        """
        successful_folds = [r for r in fold_results if r['success']]
        
        if not successful_folds:
            return {
                'method_name': method_name,
                'n_folds': n_folds,
                'successful_folds': 0,
                'success_rate': 0.0,
                'mean_rmnae': float('inf'),
                'std_rmnae': 0.0,
                'mean_time': 0.0,
                'std_time': 0.0,
                'confidence_intervals': {}
            }
        
        # Extract metrics
        rmnae_values = [r['metrics']['rmnae'] for r in successful_folds]
        time_values = [r['metrics']['optimization_time'] for r in successful_folds]
        mae_values = [r['metrics']['mae'] for r in successful_folds]
        correlation_values = [r['metrics']['pearson_corr'] for r in successful_folds]
        
        # Calculate basic statistics
        cv_summary = {
            'method_name': method_name,
            'n_folds': n_folds,
            'successful_folds': len(successful_folds),
            'success_rate': len(successful_folds) / n_folds,
            'mean_rmnae': np.mean(rmnae_values),
            'std_rmnae': np.std(rmnae_values),
            'mean_time': np.mean(time_values),
            'std_time': np.std(time_values),
            'mean_mae': np.mean(mae_values),
            'std_mae': np.std(mae_values),
            'mean_correlation': np.mean(correlation_values),
            'std_correlation': np.std(correlation_values)
        }
        
        # Calculate confidence intervals
        cv_summary['confidence_intervals'] = self._calculate_confidence_intervals(
            rmnae_values, time_values, mae_values, correlation_values
        )
        
        return cv_summary

    def _calculate_confidence_intervals(self, rmnae_values: List[float], 
                                      time_values: List[float],
                                      mae_values: List[float],
                                      correlation_values: List[float],
                                      confidence_level: float = 0.95) -> Dict[str, Any]:
        """
        Calculate confidence intervals for metrics.

        Args:
            rmnae_values: RMNAE values from all folds
            time_values: Time values from all folds
            mae_values: MAE values from all folds
            correlation_values: Correlation values from all folds
            confidence_level: Confidence level for intervals

        Returns:
            Confidence intervals
        """
        alpha = 1 - confidence_level
        
        # Calculate confidence intervals using t-distribution
        rmnae_ci = stats.t.interval(confidence_level, len(rmnae_values) - 1, 
                                   loc=np.mean(rmnae_values), 
                                   scale=stats.sem(rmnae_values))
        
        time_ci = stats.t.interval(confidence_level, len(time_values) - 1,
                                  loc=np.mean(time_values),
                                  scale=stats.sem(time_values))
        
        mae_ci = stats.t.interval(confidence_level, len(mae_values) - 1,
                                 loc=np.mean(mae_values),
                                 scale=stats.sem(mae_values))
        
        corr_ci = stats.t.interval(confidence_level, len(correlation_values) - 1,
                                  loc=np.mean(correlation_values),
                                  scale=stats.sem(correlation_values))
        
        return {
            'rmnae_ci': rmnae_ci,
            'time_ci': time_ci,
            'mae_ci': mae_ci,
            'correlation_ci': corr_ci,
            'confidence_level': confidence_level
        }

    def _perform_statistical_analysis(self, fold_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Perform statistical analysis on fold results.

        Args:
            fold_results: Results from each fold

        Returns:
            Statistical analysis results
        """
        successful_folds = [r for r in fold_results if r['success']]
        
        if len(successful_folds) < 2:
            return {'error': 'Insufficient successful folds for statistical analysis'}
        
        # Extract metrics
        rmnae_values = [r['metrics']['rmnae'] for r in successful_folds]
        time_values = [r['metrics']['optimization_time'] for r in successful_folds]
        
        # Normality test
        rmnae_normality = stats.shapiro(rmnae_values)
        time_normality = stats.shapiro(time_values)
        
        # Outlier detection using IQR method
        rmnae_q1, rmnae_q3 = np.percentile(rmnae_values, [25, 75])
        rmnae_iqr = rmnae_q3 - rmnae_q1
        rmnae_outliers = [i for i, val in enumerate(rmnae_values) 
                         if val < rmnae_q1 - 1.5 * rmnae_iqr or val > rmnae_q3 + 1.5 * rmnae_iqr]
        
        time_q1, time_q3 = np.percentile(time_values, [25, 75])
        time_iqr = time_q3 - time_q1
        time_outliers = [i for i, val in enumerate(time_values)
                        if val < time_q1 - 1.5 * time_iqr or val > time_q3 + 1.5 * time_iqr]
        
        # Trend analysis (check if performance improves over folds)
        fold_indices = [r['fold_idx'] for r in successful_folds]
        rmnae_trend = np.polyfit(fold_indices, rmnae_values, 1)
        time_trend = np.polyfit(fold_indices, time_values, 1)
        
        return {
            'normality_tests': {
                'rmnae_shapiro': rmnae_normality,
                'time_shapiro': time_normality
            },
            'outlier_analysis': {
                'rmnae_outliers': rmnae_outliers,
                'time_outliers': time_outliers,
                'rmnae_iqr': rmnae_iqr,
                'time_iqr': time_iqr
            },
            'trend_analysis': {
                'rmnae_trend_slope': rmnae_trend[0],
                'time_trend_slope': time_trend[0],
                'rmnae_trend_intercept': rmnae_trend[1],
                'time_trend_intercept': time_trend[1]
            }
        }

    def compare_methods_cv(self,
                          methods: List[Dict[str, Any]],
                          n_folds: int = 5,
                          n_samples: int = 100,
                          cv_type: str = "kfold") -> Dict[str, Any]:
        """
        Compare multiple methods using cross-validation.

        Args:
            methods: List of method configurations
            n_folds: Number of cross-validation folds
            n_samples: Number of samples to use
            cv_type: Type of cross-validation

        Returns:
            Comparison results
        """
        print(f"📊 Comparing {len(methods)} methods using {n_folds}-fold cross-validation...")
        
        comparison_results = {}
        
        for method_config in methods:
            method_name = method_config['name']
            method_class = method_config['class']
            method_kwargs = method_config.get('kwargs', {})
            
            cv_result = self.run_kfold_cross_validation(
                method_name, method_class, n_folds, n_samples, cv_type, **method_kwargs
            )
            
            comparison_results[method_name] = cv_result
        
        # Create comparison summary
        comparison_summary = self._create_cv_comparison_summary(comparison_results)
        
        return {
            'individual_results': comparison_results,
            'comparison_summary': comparison_summary
        }

    def _create_cv_comparison_summary(self, comparison_results: Dict[str, Any]) -> Dict[str, Any]:
        """
        Create a summary comparison of cross-validation results.

        Args:
            comparison_results: Individual method CV results

        Returns:
            Comparison summary
        """
        summary = {
            'method_rankings': [],
            'best_method': None,
            'statistical_comparison': {}
        }
        
        # Extract metrics for comparison
        method_metrics = []
        for method_name, result in comparison_results.items():
            cv_summary = result['cv_summary']
            if cv_summary['successful_folds'] > 0:
                method_metrics.append({
                    'method_name': method_name,
                    'mean_rmnae': cv_summary['mean_rmnae'],
                    'std_rmnae': cv_summary['std_rmnae'],
                    'mean_time': cv_summary['mean_time'],
                    'success_rate': cv_summary['success_rate'],
                    'rmnae_ci': cv_summary['confidence_intervals']['rmnae_ci']
                })
        
        if method_metrics:
            # Sort by mean RMNAE (lower is better)
            method_metrics.sort(key=lambda x: x['mean_rmnae'])
            
            summary['method_rankings'] = method_metrics
            summary['best_method'] = method_metrics[0]['method_name']
            
            # Perform statistical comparison
            summary['statistical_comparison'] = self._perform_statistical_comparison(comparison_results)
        
        return summary

    def _perform_statistical_comparison(self, comparison_results: Dict[str, Any]) -> Dict[str, Any]:
        """
        Perform statistical comparison between methods.

        Args:
            comparison_results: Individual method CV results

        Returns:
            Statistical comparison results
        """
        # Extract RMNAE values for all methods
        method_rmnae_data = {}
        for method_name, result in comparison_results.items():
            successful_folds = [r for r in result['fold_results'] if r['success']]
            if successful_folds:
                rmnae_values = [r['metrics']['rmnae'] for r in successful_folds]
                method_rmnae_data[method_name] = rmnae_values
        
        if len(method_rmnae_data) < 2:
            return {'error': 'Insufficient methods for statistical comparison'}
        
        # Perform ANOVA test
        method_names = list(method_rmnae_data.keys())
        rmnae_groups = [method_rmnae_data[name] for name in method_names]
        
        try:
            f_stat, p_value = stats.f_oneway(*rmnae_groups)
            anova_result = {
                'f_statistic': f_stat,
                'p_value': p_value,
                'significant': p_value < 0.05
            }
        except:
            anova_result = {'error': 'ANOVA test failed'}
        
        # Perform pairwise t-tests
        pairwise_tests = {}
        for i, method1 in enumerate(method_names):
            for j, method2 in enumerate(method_names):
                if i < j:  # Avoid duplicate tests
                    try:
                        t_stat, p_val = stats.ttest_ind(method_rmnae_data[method1], 
                                                       method_rmnae_data[method2])
                        pairwise_tests[f"{method1}_vs_{method2}"] = {
                            't_statistic': t_stat,
                            'p_value': p_val,
                            'significant': p_val < 0.05
                        }
                    except:
                        pairwise_tests[f"{method1}_vs_{method2}"] = {'error': 'T-test failed'}
        
        return {
            'anova_test': anova_result,
            'pairwise_tests': pairwise_tests
        }

    def visualize_cv_results(self, results: Dict[str, Any], save_path: Optional[str] = None):
        """
        Create visualizations of cross-validation results.

        Args:
            results: Cross-validation results
            save_path: Path to save visualizations
        """
        print(f"📈 Creating cross-validation visualizations...")
        
        # Set up plotting style
        plt.style.use('seaborn-v0_8')
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Cross-Validation Results', fontsize=16, fontweight='bold')
        
        # Extract data for plotting
        method_names = []
        mean_rmnae_values = []
        std_rmnae_values = []
        mean_time_values = []
        success_rates = []
        confidence_intervals = []
        
        for method_name, result in results['individual_results'].items():
            cv_summary = result['cv_summary']
            if cv_summary['successful_folds'] > 0:
                method_names.append(method_name)
                mean_rmnae_values.append(cv_summary['mean_rmnae'])
                std_rmnae_values.append(cv_summary['std_rmnae'])
                mean_time_values.append(cv_summary['mean_time'])
                success_rates.append(cv_summary['success_rate'])
                confidence_intervals.append(cv_summary['confidence_intervals']['rmnae_ci'])
        
        if not method_names:
            print("   ⚠️ No successful methods to visualize")
            return
        
        # 1. Mean RMNAE with error bars
        axes[0, 0].bar(method_names, mean_rmnae_values, yerr=std_rmnae_values, 
                      capsize=5, color='skyblue', alpha=0.7)
        axes[0, 0].set_title('Mean RMNAE with Standard Deviation')
        axes[0, 0].set_ylabel('RMNAE')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # 2. Optimization Time
        axes[0, 1].bar(method_names, mean_time_values, color='lightcoral', alpha=0.7)
        axes[0, 1].set_title('Mean Optimization Time')
        axes[0, 1].set_ylabel('Time (seconds)')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # 3. Success Rate
        axes[0, 2].bar(method_names, success_rates, color='lightgreen', alpha=0.7)
        axes[0, 2].set_title('Success Rate')
        axes[0, 2].set_ylabel('Success Rate')
        axes[0, 2].tick_params(axis='x', rotation=45)
        
        # 4. Confidence Intervals
        ci_lower = [ci[0] for ci in confidence_intervals]
        ci_upper = [ci[1] for ci in confidence_intervals]
        axes[1, 0].errorbar(method_names, mean_rmnae_values, 
                           yerr=[np.array(mean_rmnae_values) - np.array(ci_lower),
                                 np.array(ci_upper) - np.array(mean_rmnae_values)],
                           fmt='o', capsize=5, color='purple', alpha=0.7)
        axes[1, 0].set_title('RMNAE with 95% Confidence Intervals')
        axes[1, 0].set_ylabel('RMNAE')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # 5. Box plot of RMNAE values across folds
        rmnae_data = []
        for method_name in method_names:
            result = results['individual_results'][method_name]
            successful_folds = [r for r in result['fold_results'] if r['success']]
            fold_rmnae = [r['metrics']['rmnae'] for r in successful_folds]
            rmnae_data.append(fold_rmnae)
        
        axes[1, 1].boxplot(rmnae_data, labels=method_names)
        axes[1, 1].set_title('RMNAE Distribution Across Folds')
        axes[1, 1].set_ylabel('RMNAE')
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        # 6. RMNAE vs Time scatter plot
        axes[1, 2].scatter(mean_time_values, mean_rmnae_values, s=100, alpha=0.7)
        for i, method in enumerate(method_names):
            axes[1, 2].annotate(method, (mean_time_values[i], mean_rmnae_values[i]), 
                              xytext=(5, 5), textcoords='offset points', fontsize=8)
        axes[1, 2].set_xlabel('Mean Optimization Time (seconds)')
        axes[1, 2].set_ylabel('Mean RMNAE')
        axes[1, 2].set_title('RMNAE vs Optimization Time')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"   ✅ Visualizations saved to {save_path}")
        
        plt.show()

    def generate_cv_report(self, results: Dict[str, Any], output_path: str):
        """
        Generate a comprehensive cross-validation report.

        Args:
            results: Cross-validation results
            output_path: Path to save the report
        """
        print(f"📝 Generating cross-validation report...")
        
        report = []
        report.append("# Cross-Validation Evaluation Report")
        report.append(f"Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("")
        
        # Summary
        summary = results['comparison_summary']
        report.append("## Summary")
        report.append(f"- **Best Method**: {summary['best_method']}")
        report.append(f"- **Number of Methods**: {len(results['individual_results'])}")
        report.append("")
        
        # Method Rankings
        report.append("## Method Rankings (by Mean RMNAE)")
        report.append("| Rank | Method | Mean RMNAE | Std RMNAE | Mean Time (s) | Success Rate |")
        report.append("|------|--------|------------|-----------|---------------|--------------|")
        
        for i, method in enumerate(summary['method_rankings']):
            report.append(f"| {i+1} | {method['method_name']} | {method['mean_rmnae']:.6f} | "
                         f"{method['std_rmnae']:.6f} | {method['mean_time']:.2f} | "
                         f"{method['success_rate']:.2f} |")
        report.append("")
        
        # Statistical Analysis
        if 'statistical_comparison' in summary:
            stats_comp = summary['statistical_comparison']
            report.append("## Statistical Analysis")
            
            if 'anova_test' in stats_comp:
                anova = stats_comp['anova_test']
                if 'error' not in anova:
                    report.append("### ANOVA Test")
                    report.append(f"- **F-statistic**: {anova['f_statistic']:.4f}")
                    report.append(f"- **P-value**: {anova['p_value']:.6f}")
                    report.append(f"- **Significant**: {'Yes' if anova['significant'] else 'No'}")
                    report.append("")
            
            if 'pairwise_tests' in stats_comp:
                report.append("### Pairwise T-Tests")
                for test_name, test_result in stats_comp['pairwise_tests'].items():
                    if 'error' not in test_result:
                        report.append(f"- **{test_name}**: p-value = {test_result['p_value']:.6f} "
                                    f"({'significant' if test_result['significant'] else 'not significant'})")
                report.append("")
        
        # Detailed Results
        report.append("## Detailed Results")
        for method_name, result in results['individual_results'].items():
            cv_summary = result['cv_summary']
            report.append(f"### {method_name}")
            report.append(f"- **Successful Folds**: {cv_summary['successful_folds']}/{cv_summary['n_folds']}")
            report.append(f"- **Success Rate**: {cv_summary['success_rate']:.2f}")
            report.append(f"- **Mean RMNAE**: {cv_summary['mean_rmnae']:.6f} ± {cv_summary['std_rmnae']:.6f}")
            report.append(f"- **Mean Time**: {cv_summary['mean_time']:.2f} ± {cv_summary['std_time']:.2f} seconds")
            
            # Confidence intervals
            ci = cv_summary['confidence_intervals']
            if 'rmnae_ci' in ci:
                report.append(f"- **RMNAE 95% CI**: [{ci['rmnae_ci'][0]:.6f}, {ci['rmnae_ci'][1]:.6f}]")
            
            # Statistical analysis
            if 'statistical_analysis' in result:
                stats_analysis = result['statistical_analysis']
                if 'trend_analysis' in stats_analysis:
                    trend = stats_analysis['trend_analysis']
                    report.append(f"- **RMNAE Trend Slope**: {trend['rmnae_trend_slope']:.6f}")
            
            report.append("")
        
        # Save report
        with open(output_path, 'w') as f:
            f.write('\n'.join(report))
        
        print(f"   ✅ Report saved to {output_path}")


def test_cross_validation_framework(model_path: str) -> Dict[str, Any]:
    """
    Test the cross-validation framework.

    Args:
        model_path: Path to model to test

    Returns:
        Test results
    """
    print(f"🧪 Testing cross-validation framework...")
    print("=" * 60)
    
    # Load clean training data
    print("📊 Loading clean training data...")
    df = load_clean_training_data()
    print(f"  ✅ Loaded training data")
    
    # Load model
    print("📊 Loading model...")
    try:
        model = create_simple_nhits_wrapper(model_path)
        print("  ✅ Model loaded successfully")
    except Exception as e:
        print(f"  ❌ Error loading model: {e}")
        return {}
    
    # Initialize CV framework
    cv_framework = CrossValidationFramework(model)
    
    # Define methods to test
    methods = [
        {
            'name': 'Neural Cleanse',
            'class': TriggerOptimizer,
            'kwargs': {'max_iterations': 50}
        },
        {
            'name': 'Gradient-Based',
            'class': GradientBasedTriggerOptimizer,
            'kwargs': {'max_iterations': 50}
        },
        {
            'name': 'Genetic Algorithm',
            'class': GeneticAlgorithmOptimizer,
            'kwargs': {'max_generations': 25}
        }
    ]
    
    # Compare methods using cross-validation
    comparison_results = cv_framework.compare_methods_cv(
        methods, n_folds=3, n_samples=60, cv_type="kfold"
    )
    
    # Generate visualizations
    cv_framework.visualize_cv_results(
        comparison_results, save_path="data/evaluation/cv_comparison.png"
    )
    
    # Generate report
    cv_framework.generate_cv_report(
        comparison_results, "data/evaluation/cv_report.md"
    )
    
    # Print summary
    print(f"\n📊 Cross-Validation Summary:")
    print(f"  Best method: {comparison_results['comparison_summary']['best_method']}")
    
    for method_name, result in comparison_results['individual_results'].items():
        cv_summary = result['cv_summary']
        print(f"  {method_name}: RMNAE = {cv_summary['mean_rmnae']:.6f} ± {cv_summary['std_rmnae']:.6f}")
    
    return comparison_results


if __name__ == "__main__":
    # Set up logging
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    
    # Test cross-validation framework
    model_path = "data/raw/poisoned_models/poisoned_model_1/poisoned_model.pt.ckpt"
    results = test_cross_validation_framework(model_path)
    
    print(f"\n🎉 Cross-validation framework testing completed!")
    print(f"📊 Check the generated visualizations and report for detailed results")
