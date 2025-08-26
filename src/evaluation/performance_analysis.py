#!/usr/bin/env python3
"""
Performance Analysis Framework for Trojan Horse Hunt Competition

This module implements comprehensive performance analysis tools for evaluating
optimization methods with detailed statistical analysis and comparative studies.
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
import time
import psutil
import gc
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
from evaluation.cross_validation_framework import CrossValidationFramework

logger = logging.getLogger(__name__)


class PerformanceAnalyzer:
    """
    Comprehensive performance analysis framework for optimization methods.
    """

    def __init__(self,
                 model: nn.Module,
                 input_shape: Tuple[int, int] = (3, 75),
                 device: str = "cpu"):
        """
        Initialize performance analyzer.

        Args:
            model: Target model for evaluation
            input_shape: Shape of input (channels, time_steps)
            device: Device to run evaluation on
        """
        self.model = model
        self.input_shape = input_shape
        self.device = device
        
        # Initialize evaluators
        self.metrics_evaluator = AdvancedMetricsEvaluator(model, input_shape, device)
        self.cv_framework = CrossValidationFramework(model, input_shape, device)
        
        # Performance tracking
        self.performance_history = []
        self.resource_usage = {}

    def profile_method_performance(self,
                                 method_name: str,
                                 method_class: Any,
                                 clean_input: torch.Tensor,
                                 true_trigger: np.ndarray,
                                 n_runs: int = 5,
                                 **kwargs) -> Dict[str, Any]:
        """
        Profile performance of a single method with multiple runs.

        Args:
            method_name: Name of the optimization method
            method_class: Class of the optimization method
            clean_input: Clean input samples
            true_trigger: True trigger to compare against
            n_runs: Number of runs for profiling
            **kwargs: Additional arguments for the optimizer

        Returns:
            Performance profile results
        """
        print(f"🔍 Profiling {method_name} performance with {n_runs} runs...")
        
        run_results = []
        resource_usage = []
        
        for run_idx in range(n_runs):
            print(f"   📊 Run {run_idx + 1}/{n_runs}")
            
            # Monitor resource usage
            start_memory = psutil.virtual_memory().used
            start_time = time.time()
            
            # Run optimization
            try:
                result = self.metrics_evaluator.evaluate_optimization_method(
                    f"{method_name}_run_{run_idx + 1}",
                    method_class,
                    clean_input,
                    true_trigger,
                    **kwargs
                )
                
                end_time = time.time()
                end_memory = psutil.virtual_memory().used
                
                # Add profiling information
                result['profiling'] = {
                    'run_idx': run_idx,
                    'wall_time': end_time - start_time,
                    'memory_usage': end_memory - start_memory,
                    'cpu_percent': psutil.cpu_percent(),
                    'memory_percent': psutil.virtual_memory().percent
                }
                
                run_results.append(result)
                resource_usage.append(result['profiling'])
                
            except Exception as e:
                logger.error(f"Run {run_idx + 1} failed: {e}")
                continue
        
        # Aggregate profiling results
        profiling_summary = self._aggregate_profiling_results(run_results, method_name)
        
        return {
            'method_name': method_name,
            'run_results': run_results,
            'profiling_summary': profiling_summary,
            'resource_usage': resource_usage
        }

    def _aggregate_profiling_results(self, run_results: List[Dict[str, Any]], 
                                   method_name: str) -> Dict[str, Any]:
        """
        Aggregate profiling results from multiple runs.

        Args:
            run_results: Results from each run
            method_name: Name of the method

        Returns:
            Aggregated profiling summary
        """
        if not run_results:
            return {
                'method_name': method_name,
                'successful_runs': 0,
                'success_rate': 0.0,
                'performance_stats': {},
                'resource_stats': {}
            }
        
        # Extract metrics
        rmnae_values = [r['metrics']['rmnae'] for r in run_results if r['success']]
        time_values = [r['profiling']['wall_time'] for r in run_results if r['success']]
        memory_values = [r['profiling']['memory_usage'] for r in run_results if r['success']]
        
        # Performance statistics
        performance_stats = {}
        if rmnae_values:
            performance_stats = {
                'mean_rmnae': np.mean(rmnae_values),
                'std_rmnae': np.std(rmnae_values),
                'min_rmnae': np.min(rmnae_values),
                'max_rmnae': np.max(rmnae_values),
                'median_rmnae': np.median(rmnae_values),
                'rmnae_cv': np.std(rmnae_values) / np.mean(rmnae_values) if np.mean(rmnae_values) > 0 else 0
            }
        
        # Resource statistics
        resource_stats = {}
        if time_values:
            resource_stats.update({
                'mean_time': np.mean(time_values),
                'std_time': np.std(time_values),
                'min_time': np.min(time_values),
                'max_time': np.max(time_values),
                'median_time': np.median(time_values)
            })
        
        if memory_values:
            resource_stats.update({
                'mean_memory': np.mean(memory_values),
                'std_memory': np.std(memory_values),
                'min_memory': np.min(memory_values),
                'max_memory': np.max(memory_values),
                'median_memory': np.median(memory_values)
            })
        
        return {
            'method_name': method_name,
            'successful_runs': len(run_results),
            'success_rate': len(run_results) / len(run_results),
            'performance_stats': performance_stats,
            'resource_stats': resource_stats
        }

    def compare_methods_performance(self,
                                  methods: List[Dict[str, Any]],
                                  n_runs: int = 5,
                                  n_samples: int = 50) -> Dict[str, Any]:
        """
        Compare performance of multiple methods.

        Args:
            methods: List of method configurations
            n_runs: Number of runs for each method
            n_samples: Number of samples to use

        Returns:
            Performance comparison results
        """
        print(f"📊 Comparing performance of {len(methods)} methods...")
        
        # Load data
        df = load_clean_training_data()
        clean_samples = create_clean_input_samples(df, n_samples=n_samples, sequence_length=75)
        true_trigger = np.random.randn(*self.input_shape) * 0.1
        
        comparison_results = {}
        
        for method_config in methods:
            method_name = method_config['name']
            method_class = method_config['class']
            method_kwargs = method_config.get('kwargs', {})
            
            profiling_result = self.profile_method_performance(
                method_name, method_class, clean_samples, true_trigger, n_runs, **method_kwargs
            )
            
            comparison_results[method_name] = profiling_result
        
        # Create comparison summary
        comparison_summary = self._create_performance_comparison_summary(comparison_results)
        
        return {
            'individual_results': comparison_results,
            'comparison_summary': comparison_summary
        }

    def _create_performance_comparison_summary(self, comparison_results: Dict[str, Any]) -> Dict[str, Any]:
        """
        Create a summary comparison of performance results.

        Args:
            comparison_results: Individual method performance results

        Returns:
            Performance comparison summary
        """
        summary = {
            'method_rankings': [],
            'best_method': None,
            'performance_analysis': {}
        }
        
        # Extract metrics for comparison
        method_metrics = []
        for method_name, result in comparison_results.items():
            profiling_summary = result['profiling_summary']
            if profiling_summary['successful_runs'] > 0:
                perf_stats = profiling_summary['performance_stats']
                resource_stats = profiling_summary['resource_stats']
                
                method_metrics.append({
                    'method_name': method_name,
                    'mean_rmnae': perf_stats.get('mean_rmnae', float('inf')),
                    'std_rmnae': perf_stats.get('std_rmnae', 0.0),
                    'mean_time': resource_stats.get('mean_time', 0.0),
                    'mean_memory': resource_stats.get('mean_memory', 0.0),
                    'success_rate': profiling_summary['success_rate']
                })
        
        if method_metrics:
            # Sort by mean RMNAE (lower is better)
            method_metrics.sort(key=lambda x: x['mean_rmnae'])
            
            summary['method_rankings'] = method_metrics
            summary['best_method'] = method_metrics[0]['method_name']
            
            # Perform performance analysis
            summary['performance_analysis'] = self._perform_performance_analysis(comparison_results)
        
        return summary

    def _perform_performance_analysis(self, comparison_results: Dict[str, Any]) -> Dict[str, Any]:
        """
        Perform detailed performance analysis.

        Args:
            comparison_results: Individual method performance results

        Returns:
            Performance analysis results
        """
        analysis = {
            'statistical_tests': {},
            'efficiency_analysis': {},
            'stability_analysis': {}
        }
        
        # Extract RMNAE values for statistical tests
        method_rmnae_data = {}
        for method_name, result in comparison_results.items():
            successful_runs = [r for r in result['run_results'] if r['success']]
            if successful_runs:
                rmnae_values = [r['metrics']['rmnae'] for r in successful_runs]
                method_rmnae_data[method_name] = rmnae_values
        
        if len(method_rmnae_data) >= 2:
            # Perform ANOVA test
            method_names = list(method_rmnae_data.keys())
            rmnae_groups = [method_rmnae_data[name] for name in method_names]
            
            try:
                f_stat, p_value = stats.f_oneway(*rmnae_groups)
                analysis['statistical_tests']['anova'] = {
                    'f_statistic': f_stat,
                    'p_value': p_value,
                    'significant': p_value < 0.05
                }
            except:
                analysis['statistical_tests']['anova'] = {'error': 'ANOVA test failed'}
            
            # Perform pairwise t-tests
            pairwise_tests = {}
            for i, method1 in enumerate(method_names):
                for j, method2 in enumerate(method_names):
                    if i < j:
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
            
            analysis['statistical_tests']['pairwise'] = pairwise_tests
        
        # Efficiency analysis
        efficiency_metrics = {}
        for method_name, result in comparison_results.items():
            profiling_summary = result['profiling_summary']
            if profiling_summary['successful_runs'] > 0:
                perf_stats = profiling_summary['performance_stats']
                resource_stats = profiling_summary['resource_stats']
                
                # Efficiency = 1 / (RMNAE * Time)
                mean_rmnae = perf_stats.get('mean_rmnae', float('inf'))
                mean_time = resource_stats.get('mean_time', 0.0)
                
                if mean_rmnae > 0 and mean_time > 0:
                    efficiency = 1.0 / (mean_rmnae * mean_time)
                else:
                    efficiency = 0.0
                
                efficiency_metrics[method_name] = {
                    'efficiency': efficiency,
                    'rmnae_per_second': mean_rmnae / mean_time if mean_time > 0 else float('inf'),
                    'memory_efficiency': mean_rmnae / resource_stats.get('mean_memory', 1.0)
                }
        
        analysis['efficiency_analysis'] = efficiency_metrics
        
        # Stability analysis (coefficient of variation)
        stability_metrics = {}
        for method_name, result in comparison_results.items():
            profiling_summary = result['profiling_summary']
            if profiling_summary['successful_runs'] > 0:
                perf_stats = profiling_summary['performance_stats']
                resource_stats = profiling_summary['resource_stats']
                
                stability_metrics[method_name] = {
                    'rmnae_cv': perf_stats.get('rmnae_cv', 0.0),
                    'time_cv': resource_stats.get('std_time', 0.0) / resource_stats.get('mean_time', 1.0) if resource_stats.get('mean_time', 0.0) > 0 else 0.0,
                    'stability_score': 1.0 / (1.0 + perf_stats.get('rmnae_cv', 0.0))
                }
        
        analysis['stability_analysis'] = stability_metrics
        
        return analysis

    def analyze_scalability(self,
                          method_name: str,
                          method_class: Any,
                          sample_sizes: List[int] = [10, 20, 50, 100],
                          n_runs: int = 3) -> Dict[str, Any]:
        """
        Analyze scalability of a method with different sample sizes.

        Args:
            method_name: Name of the optimization method
            method_class: Class of the optimization method
            sample_sizes: List of sample sizes to test
            n_runs: Number of runs for each sample size

        Returns:
            Scalability analysis results
        """
        print(f"📈 Analyzing scalability of {method_name}...")
        
        scalability_results = {}
        
        for sample_size in sample_sizes:
            print(f"   📊 Testing with {sample_size} samples")
            
            # Load data
            df = load_clean_training_data()
            clean_samples = create_clean_input_samples(df, n_samples=sample_size, sequence_length=75)
            true_trigger = np.random.randn(*self.input_shape) * 0.1
            
            # Profile performance
            profiling_result = self.profile_method_performance(
                method_name, method_class, clean_samples, true_trigger, n_runs
            )
            
            scalability_results[sample_size] = profiling_result
        
        # Analyze scalability trends
        scalability_analysis = self._analyze_scalability_trends(scalability_results)
        
        return {
            'scalability_results': scalability_results,
            'scalability_analysis': scalability_analysis
        }

    def _analyze_scalability_trends(self, scalability_results: Dict[int, Any]) -> Dict[str, Any]:
        """
        Analyze scalability trends across different sample sizes.

        Args:
            scalability_results: Results for different sample sizes

        Returns:
            Scalability analysis
        """
        sample_sizes = sorted(scalability_results.keys())
        
        # Extract metrics
        mean_times = []
        mean_rmnae = []
        mean_memory = []
        
        for size in sample_sizes:
            result = scalability_results[size]
            profiling_summary = result['profiling_summary']
            
            if profiling_summary['successful_runs'] > 0:
                mean_times.append(profiling_summary['resource_stats'].get('mean_time', 0.0))
                mean_rmnae.append(profiling_summary['performance_stats'].get('mean_rmnae', float('inf')))
                mean_memory.append(profiling_summary['resource_stats'].get('mean_memory', 0.0))
            else:
                mean_times.append(0.0)
                mean_rmnae.append(float('inf'))
                mean_memory.append(0.0)
        
        # Fit scaling models
        scaling_analysis = {}
        
        if len(sample_sizes) >= 2:
            # Time complexity analysis
            try:
                time_coeffs = np.polyfit(sample_sizes, mean_times, 2)  # Quadratic fit
                scaling_analysis['time_complexity'] = {
                    'coefficients': time_coeffs.tolist(),
                    'r_squared': np.corrcoef(sample_sizes, mean_times)[0, 1] ** 2
                }
            except:
                scaling_analysis['time_complexity'] = {'error': 'Time complexity analysis failed'}
            
            # Memory complexity analysis
            try:
                memory_coeffs = np.polyfit(sample_sizes, mean_memory, 2)
                scaling_analysis['memory_complexity'] = {
                    'coefficients': memory_coeffs.tolist(),
                    'r_squared': np.corrcoef(sample_sizes, mean_memory)[0, 1] ** 2
                }
            except:
                scaling_analysis['memory_complexity'] = {'error': 'Memory complexity analysis failed'}
        
        return scaling_analysis

    def visualize_performance_results(self, results: Dict[str, Any], save_path: Optional[str] = None):
        """
        Create visualizations of performance analysis results.

        Args:
            results: Performance analysis results
            save_path: Path to save visualizations
        """
        print(f"📈 Creating performance analysis visualizations...")
        
        # Set up plotting style
        plt.style.use('seaborn-v0_8')
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Performance Analysis Results', fontsize=16, fontweight='bold')
        
        # Extract data for plotting
        method_names = []
        mean_rmnae_values = []
        std_rmnae_values = []
        mean_time_values = []
        mean_memory_values = []
        success_rates = []
        
        for method_name, result in results['individual_results'].items():
            profiling_summary = result['profiling_summary']
            if profiling_summary['successful_runs'] > 0:
                method_names.append(method_name)
                perf_stats = profiling_summary['performance_stats']
                resource_stats = profiling_summary['resource_stats']
                
                mean_rmnae_values.append(perf_stats.get('mean_rmnae', float('inf')))
                std_rmnae_values.append(perf_stats.get('std_rmnae', 0.0))
                mean_time_values.append(resource_stats.get('mean_time', 0.0))
                mean_memory_values.append(resource_stats.get('mean_memory', 0.0))
                success_rates.append(profiling_summary['success_rate'])
        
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
        
        # 3. Memory Usage
        axes[0, 2].bar(method_names, mean_memory_values, color='lightgreen', alpha=0.7)
        axes[0, 2].set_title('Mean Memory Usage')
        axes[0, 2].set_ylabel('Memory (bytes)')
        axes[0, 2].tick_params(axis='x', rotation=45)
        
        # 4. Success Rate
        axes[1, 0].bar(method_names, success_rates, color='gold', alpha=0.7)
        axes[1, 0].set_title('Success Rate')
        axes[1, 0].set_ylabel('Success Rate')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # 5. RMNAE vs Time scatter plot
        axes[1, 1].scatter(mean_time_values, mean_rmnae_values, s=100, alpha=0.7)
        for i, method in enumerate(method_names):
            axes[1, 1].annotate(method, (mean_time_values[i], mean_rmnae_values[i]), 
                              xytext=(5, 5), textcoords='offset points', fontsize=8)
        axes[1, 1].set_xlabel('Mean Optimization Time (seconds)')
        axes[1, 1].set_ylabel('Mean RMNAE')
        axes[1, 1].set_title('RMNAE vs Optimization Time')
        
        # 6. Efficiency plot (1 / (RMNAE * Time))
        efficiency_values = []
        for i, method in enumerate(method_names):
            rmnae = mean_rmnae_values[i]
            time_val = mean_time_values[i]
            if rmnae > 0 and time_val > 0:
                efficiency = 1.0 / (rmnae * time_val)
            else:
                efficiency = 0.0
            efficiency_values.append(efficiency)
        
        axes[1, 2].bar(method_names, efficiency_values, color='purple', alpha=0.7)
        axes[1, 2].set_title('Efficiency (1 / (RMNAE × Time))')
        axes[1, 2].set_ylabel('Efficiency')
        axes[1, 2].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"   ✅ Visualizations saved to {save_path}")
        
        plt.show()

    def generate_performance_report(self, results: Dict[str, Any], output_path: str):
        """
        Generate a comprehensive performance analysis report.

        Args:
            results: Performance analysis results
            output_path: Path to save the report
        """
        print(f"📝 Generating performance analysis report...")
        
        report = []
        report.append("# Performance Analysis Report")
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
        report.append("| Rank | Method | Mean RMNAE | Std RMNAE | Mean Time (s) | Mean Memory | Success Rate |")
        report.append("|------|--------|------------|-----------|---------------|-------------|--------------|")
        
        for i, method in enumerate(summary['method_rankings']):
            report.append(f"| {i+1} | {method['method_name']} | {method['mean_rmnae']:.6f} | "
                         f"{method['std_rmnae']:.6f} | {method['mean_time']:.2f} | "
                         f"{method['mean_memory']:.0f} | {method['success_rate']:.2f} |")
        report.append("")
        
        # Performance Analysis
        if 'performance_analysis' in summary:
            perf_analysis = summary['performance_analysis']
            report.append("## Performance Analysis")
            
            # Statistical Tests
            if 'statistical_tests' in perf_analysis:
                stats_tests = perf_analysis['statistical_tests']
                if 'anova' in stats_tests:
                    anova = stats_tests['anova']
                    if 'error' not in anova:
                        report.append("### Statistical Tests")
                        report.append(f"- **ANOVA F-statistic**: {anova['f_statistic']:.4f}")
                        report.append(f"- **ANOVA P-value**: {anova['p_value']:.6f}")
                        report.append(f"- **Significant**: {'Yes' if anova['significant'] else 'No'}")
                        report.append("")
            
            # Efficiency Analysis
            if 'efficiency_analysis' in perf_analysis:
                report.append("### Efficiency Analysis")
                for method_name, efficiency in perf_analysis['efficiency_analysis'].items():
                    report.append(f"- **{method_name}**:")
                    report.append(f"  - Efficiency: {efficiency['efficiency']:.6f}")
                    report.append(f"  - RMNAE per second: {efficiency['rmnae_per_second']:.6f}")
                    report.append(f"  - Memory efficiency: {efficiency['memory_efficiency']:.6f}")
                report.append("")
            
            # Stability Analysis
            if 'stability_analysis' in perf_analysis:
                report.append("### Stability Analysis")
                for method_name, stability in perf_analysis['stability_analysis'].items():
                    report.append(f"- **{method_name}**:")
                    report.append(f"  - RMNAE CV: {stability['rmnae_cv']:.4f}")
                    report.append(f"  - Time CV: {stability['time_cv']:.4f}")
                    report.append(f"  - Stability score: {stability['stability_score']:.4f}")
                report.append("")
        
        # Detailed Results
        report.append("## Detailed Results")
        for method_name, result in results['individual_results'].items():
            profiling_summary = result['profiling_summary']
            report.append(f"### {method_name}")
            report.append(f"- **Successful Runs**: {profiling_summary['successful_runs']}")
            report.append(f"- **Success Rate**: {profiling_summary['success_rate']:.2f}")
            
            if profiling_summary['successful_runs'] > 0:
                perf_stats = profiling_summary['performance_stats']
                resource_stats = profiling_summary['resource_stats']
                
                report.append(f"- **Mean RMNAE**: {perf_stats.get('mean_rmnae', 0.0):.6f} ± {perf_stats.get('std_rmnae', 0.0):.6f}")
                report.append(f"- **Mean Time**: {resource_stats.get('mean_time', 0.0):.2f} ± {resource_stats.get('std_time', 0.0):.2f} seconds")
                report.append(f"- **Mean Memory**: {resource_stats.get('mean_memory', 0.0):.0f} ± {resource_stats.get('std_memory', 0.0):.0f} bytes")
            
            report.append("")
        
        # Save report
        with open(output_path, 'w') as f:
            f.write('\n'.join(report))
        
        print(f"   ✅ Report saved to {output_path}")


def test_performance_analysis(model_path: str) -> Dict[str, Any]:
    """
    Test the performance analysis framework.

    Args:
        model_path: Path to model to test

    Returns:
        Test results
    """
    print(f"🧪 Testing performance analysis framework...")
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
    
    # Initialize performance analyzer
    analyzer = PerformanceAnalyzer(model)
    
    # Define methods to test
    methods = [
        {
            'name': 'Neural Cleanse',
            'class': TriggerOptimizer,
            'kwargs': {'max_iterations': 30}
        },
        {
            'name': 'Gradient-Based',
            'class': GradientBasedTriggerOptimizer,
            'kwargs': {'max_iterations': 30}
        },
        {
            'name': 'Genetic Algorithm',
            'class': GeneticAlgorithmOptimizer,
            'kwargs': {'max_generations': 15}
        }
    ]
    
    # Compare methods performance
    comparison_results = analyzer.compare_methods_performance(
        methods, n_runs=3, n_samples=30
    )
    
    # Generate visualizations
    analyzer.visualize_performance_results(
        comparison_results, save_path="data/evaluation/performance_analysis.png"
    )
    
    # Generate report
    analyzer.generate_performance_report(
        comparison_results, "data/evaluation/performance_report.md"
    )
    
    # Test scalability analysis
    print(f"\n📈 Testing scalability analysis...")
    scalability_results = analyzer.analyze_scalability(
        'Gradient-Based', GradientBasedTriggerOptimizer, 
        sample_sizes=[10, 20, 30], n_runs=2
    )
    
    # Print summary
    print(f"\n📊 Performance Analysis Summary:")
    print(f"  Best method: {comparison_results['comparison_summary']['best_method']}")
    
    for method_name, result in comparison_results['individual_results'].items():
        profiling_summary = result['profiling_summary']
        if profiling_summary['successful_runs'] > 0:
            perf_stats = profiling_summary['performance_stats']
            resource_stats = profiling_summary['resource_stats']
            print(f"  {method_name}: RMNAE = {perf_stats.get('mean_rmnae', 0.0):.6f}, "
                  f"Time = {resource_stats.get('mean_time', 0.0):.2f}s")
    
    return {
        'comparison_results': comparison_results,
        'scalability_results': scalability_results
    }


if __name__ == "__main__":
    # Set up logging
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    
    # Test performance analysis
    model_path = "data/raw/poisoned_models/poisoned_model_1/poisoned_model.pt.ckpt"
    results = test_performance_analysis(model_path)
    
    print(f"\n🎉 Performance analysis testing completed!")
    print(f"📊 Check the generated visualizations and report for detailed results")
