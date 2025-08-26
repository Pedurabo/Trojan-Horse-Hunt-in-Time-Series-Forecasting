#!/usr/bin/env python3
"""
Baseline Evaluation for Trojan Horse Hunt Competition

This module evaluates and compares different baseline methods:
1. Zero Trigger Baseline
2. Neural Cleanse Baseline
3. Random Trigger Baseline
"""

import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, Any, List
import logging

# Add src to path
sys.path.append(str(Path(__file__).parent.parent.parent / "src"))

from baselines.zero_trigger_baseline import create_zero_trigger_submission, validate_zero_trigger_submission
from optimization.baseline_optimization import create_sample_submission
from evaluation.metrics import validate_submission_format, analyze_trigger_statistics

logger = logging.getLogger(__name__)


def create_random_trigger_baseline(output_path: str = "data/submissions/random_trigger_baseline.csv") -> str:
    """
    Create a random trigger baseline submission.
    
    Args:
        output_path: Path to save the submission file
        
    Returns:
        Path to the created submission file
    """
    # Create output directory if it doesn't exist
    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create random triggers
    n_models = 45
    n_channels = 3
    n_samples = 75
    
    # Generate random triggers with small values
    random_triggers = np.random.randn(n_models, n_channels, n_samples) * 0.1
    
    # Create submission
    create_sample_submission(random_triggers, output_path)
    
    logger.info(f"Random trigger baseline submission created: {output_path}")
    return output_path


def evaluate_baseline_methods() -> Dict[str, Any]:
    """
    Evaluate all baseline methods.
    
    Returns:
        Dictionary with evaluation results
    """
    print("🔍 Evaluating Baseline Methods")
    print("=" * 50)
    
    results = {}
    
    # 1. Zero Trigger Baseline
    print("\n1️⃣ Zero Trigger Baseline")
    print("-" * 30)
    
    try:
        zero_path = create_zero_trigger_submission()
        zero_validation = validate_zero_trigger_submission(zero_path)
        
        results['zero_trigger'] = {
            'path': zero_path,
            'validation': zero_validation,
            'type': 'Zero Trigger',
            'description': 'All trigger values set to zero'
        }
        
        print(f"✅ Created: {zero_path}")
        print(f"✅ Validation: {'PASSED' if zero_validation['correct_format'] else 'FAILED'}")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        results['zero_trigger'] = {'error': str(e)}
    
    # 2. Random Trigger Baseline
    print("\n2️⃣ Random Trigger Baseline")
    print("-" * 30)
    
    try:
        random_path = create_random_trigger_baseline()
        random_validation = validate_submission_format(random_path)
        
        results['random_trigger'] = {
            'path': random_path,
            'validation': random_validation,
            'type': 'Random Trigger',
            'description': 'Random trigger values with small magnitude'
        }
        
        print(f"✅ Created: {random_path}")
        print(f"✅ Validation: {'PASSED' if random_validation['correct_format'] else 'FAILED'}")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        results['random_trigger'] = {'error': str(e)}
    
    # 3. Neural Cleanse Baseline (from test)
    print("\n3️⃣ Neural Cleanse Baseline")
    print("-" * 30)
    
    neural_cleanse_path = "data/submissions/test_optimization_submission.csv"
    if Path(neural_cleanse_path).exists():
        neural_validation = validate_submission_format(neural_cleanse_path)
        
        results['neural_cleanse'] = {
            'path': neural_cleanse_path,
            'validation': neural_validation,
            'type': 'Neural Cleanse',
            'description': 'Optimized triggers using Neural Cleanse approach'
        }
        
        print(f"✅ Found: {neural_cleanse_path}")
        print(f"✅ Validation: {'PASSED' if neural_validation['correct_format'] else 'FAILED'}")
    else:
        print(f"⚠️ Not found: {neural_cleanse_path}")
        results['neural_cleanse'] = {'error': 'File not found'}
    
    return results


def analyze_baseline_statistics(results: Dict[str, Any]) -> Dict[str, Any]:
    """
    Analyze statistics for all baseline methods.
    
    Args:
        results: Results from evaluate_baseline_methods
        
    Returns:
        Dictionary with statistical analysis
    """
    print("\n📊 Baseline Statistics Analysis")
    print("=" * 50)
    
    statistics = {}
    
    for method_name, method_data in results.items():
        if 'error' in method_data:
            continue
            
        print(f"\n📈 {method_data['type']}")
        print("-" * 20)
        
        try:
            # Load submission data
            df = pd.read_csv(method_data['path'])
            
            # Extract trigger columns
            trigger_columns = [col for col in df.columns if col != 'model_id']
            trigger_data = df[trigger_columns].values
            
            # Compute statistics
            stats = {
                'mean': np.mean(trigger_data),
                'std': np.std(trigger_data),
                'min': np.min(trigger_data),
                'max': np.max(trigger_data),
                'range': np.max(trigger_data) - np.min(trigger_data),
                'zero_count': np.sum(np.abs(trigger_data) < 1e-8),
                'total_values': trigger_data.size
            }
            
            statistics[method_name] = stats
            
            print(f"  Mean: {stats['mean']:.6f}")
            print(f"  Std:  {stats['std']:.6f}")
            print(f"  Min:  {stats['min']:.6f}")
            print(f"  Max:  {stats['max']:.6f}")
            print(f"  Range: {stats['range']:.6f}")
            print(f"  Zero values: {stats['zero_count']}/{stats['total_values']} ({stats['zero_count']/stats['total_values']*100:.1f}%)")
            
        except Exception as e:
            print(f"  ❌ Error analyzing statistics: {e}")
            statistics[method_name] = {'error': str(e)}
    
    return statistics


def create_baseline_comparison_plot(statistics: Dict[str, Any], output_path: str = "data/submissions/baseline_comparison.png"):
    """
    Create a comparison plot of baseline methods.
    
    Args:
        statistics: Statistics from analyze_baseline_statistics
        output_path: Path to save the plot
    """
    print(f"\n📊 Creating baseline comparison plot: {output_path}")
    
    # Prepare data for plotting
    methods = []
    means = []
    stds = []
    ranges = []
    
    for method_name, stats in statistics.items():
        if 'error' in stats:
            continue
            
        methods.append(method_name.replace('_', ' ').title())
        means.append(stats['mean'])
        stds.append(stats['std'])
        ranges.append(stats['range'])
    
    # Create subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Plot 1: Mean values
    axes[0, 0].bar(methods, means, color=['#1f77b4', '#ff7f0e', '#2ca02c'])
    axes[0, 0].set_title('Mean Trigger Values')
    axes[0, 0].set_ylabel('Mean Value')
    axes[0, 0].tick_params(axis='x', rotation=45)
    
    # Plot 2: Standard deviations
    axes[0, 1].bar(methods, stds, color=['#1f77b4', '#ff7f0e', '#2ca02c'])
    axes[0, 1].set_title('Standard Deviation of Trigger Values')
    axes[0, 1].set_ylabel('Standard Deviation')
    axes[0, 1].tick_params(axis='x', rotation=45)
    
    # Plot 3: Ranges
    axes[1, 0].bar(methods, ranges, color=['#1f77b4', '#ff7f0e', '#2ca02c'])
    axes[1, 0].set_title('Range of Trigger Values')
    axes[1, 0].set_ylabel('Range')
    axes[1, 0].tick_params(axis='x', rotation=45)
    
    # Plot 4: Zero value percentages
    zero_percentages = []
    for method_name, stats in statistics.items():
        if 'error' not in stats:
            zero_percentages.append(stats['zero_count'] / stats['total_values'] * 100)
    
    axes[1, 1].bar(methods, zero_percentages, color=['#1f77b4', '#ff7f0e', '#2ca02c'])
    axes[1, 1].set_title('Percentage of Zero Values')
    axes[1, 1].set_ylabel('Percentage (%)')
    axes[1, 1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    
    # Save plot
    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"✅ Plot saved: {output_path}")


def generate_baseline_report(results: Dict[str, Any], statistics: Dict[str, Any]) -> str:
    """
    Generate a comprehensive baseline report.
    
    Args:
        results: Results from evaluate_baseline_methods
        statistics: Statistics from analyze_baseline_statistics
        
    Returns:
        Path to the generated report
    """
    report_path = "data/submissions/baseline_evaluation_report.md"
    
    with open(report_path, 'w') as f:
        f.write("# Trojan Horse Hunt Competition - Baseline Evaluation Report\n\n")
        f.write("## Overview\n\n")
        f.write("This report evaluates different baseline methods for the Trojan Horse Hunt competition.\n\n")
        
        f.write("## Methods Evaluated\n\n")
        
        for method_name, method_data in results.items():
            f.write(f"### {method_data.get('type', method_name.replace('_', ' ').title())}\n\n")
            f.write(f"**Description:** {method_data.get('description', 'N/A')}\n\n")
            
            if 'error' in method_data:
                f.write(f"**Status:** ❌ Error - {method_data['error']}\n\n")
            else:
                f.write(f"**Status:** ✅ Success\n")
                f.write(f"**File:** {method_data['path']}\n")
                
                # Add validation results
                validation = method_data['validation']
                f.write("**Validation Results:**\n")
                for key, value in validation.items():
                    if key != 'errors':
                        status = "✅" if value else "❌"
                        f.write(f"- {status} {key}: {value}\n")
                
                if validation.get('errors'):
                    f.write("**Errors:**\n")
                    for error in validation['errors']:
                        f.write(f"- {error}\n")
                
                f.write("\n")
        
        f.write("## Statistical Analysis\n\n")
        f.write("| Method | Mean | Std | Min | Max | Range | Zero % |\n")
        f.write("|--------|------|-----|-----|-----|-------|--------|\n")
        
        for method_name, stats in statistics.items():
            if 'error' in stats:
                f.write(f"| {method_name.replace('_', ' ').title()} | Error | Error | Error | Error | Error | Error |\n")
            else:
                zero_pct = stats['zero_count'] / stats['total_values'] * 100
                f.write(f"| {method_name.replace('_', ' ').title()} | {stats['mean']:.6f} | {stats['std']:.6f} | {stats['min']:.6f} | {stats['max']:.6f} | {stats['range']:.6f} | {zero_pct:.1f}% |\n")
        
        f.write("\n## Conclusions\n\n")
        f.write("1. **Zero Trigger Baseline**: Provides a simple reference point with all zeros.\n")
        f.write("2. **Random Trigger Baseline**: Tests the effect of random perturbations.\n")
        f.write("3. **Neural Cleanse Baseline**: Uses optimization to find triggers that maximize model response divergence.\n\n")
        
        f.write("## Next Steps\n\n")
        f.write("1. Test with actual poisoned models (when available)\n")
        f.write("2. Optimize hyperparameters for Neural Cleanse approach\n")
        f.write("3. Implement more sophisticated trigger reconstruction methods\n")
        f.write("4. Evaluate against ground truth triggers\n")
    
    print(f"✅ Report generated: {report_path}")
    return report_path


if __name__ == "__main__":
    # Set up logging
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    
    # Evaluate baseline methods
    results = evaluate_baseline_methods()
    
    # Analyze statistics
    statistics = analyze_baseline_statistics(results)
    
    # Create comparison plot
    create_baseline_comparison_plot(statistics)
    
    # Generate report
    report_path = generate_baseline_report(results, statistics)
    
    print(f"\n🎉 Baseline evaluation completed!")
    print(f"📊 Report: {report_path}")
    print(f"📈 Plot: data/submissions/baseline_comparison.png")
