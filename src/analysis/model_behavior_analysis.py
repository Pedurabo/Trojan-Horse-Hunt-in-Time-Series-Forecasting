#!/usr/bin/env python3
"""
Model Behavior Analysis for Trojan Horse Hunt Competition

This module provides comprehensive analysis of model behavior patterns,
vulnerabilities, and characteristics to understand how poisoned models
differ from clean models.
"""

import sys
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, Any, List, Tuple
import logging
from tqdm import tqdm
import seaborn as sns

# Add src to path
sys.path.append(str(Path(__file__).parent.parent.parent / "src"))

from utils.data_loader import load_clean_training_data, create_clean_input_samples
from utils.darts_model_loader import create_simple_nhits_wrapper
from optimization.baseline_optimization import TriggerOptimizer

logger = logging.getLogger(__name__)


def analyze_model_vulnerabilities(model, clean_samples: torch.Tensor, n_tests: int = 20) -> Dict[str, Any]:
    """
    Analyze model vulnerabilities to different types of perturbations.
    
    Args:
        model: The model to analyze
        clean_samples: Clean input samples
        n_tests: Number of test samples to use
        
    Returns:
        Dictionary with vulnerability analysis results
    """
    model.eval()
    results = {
        'noise_sensitivity': 0.0,
        'adversarial_sensitivity': 0.0,
        'trigger_sensitivity': 0.0,
        'prediction_consistency': 0.0,
        'gradient_magnitude': 0.0
    }
    
    # Test with clean samples first
    clean_predictions = []
    with torch.no_grad():
        for i in range(min(n_tests, len(clean_samples))):
            sample = clean_samples[i:i+1]
            prediction = model(sample)
            clean_predictions.append(prediction.cpu().numpy())
    
    clean_predictions = np.array(clean_predictions)
    
    # 1. Noise sensitivity test
    noise_sensitivities = []
    for i in range(min(n_tests, len(clean_samples))):
        sample = clean_samples[i:i+1].clone()
        clean_pred = model(sample)
        
        # Add small noise
        noise = torch.randn_like(sample) * 0.01
        noisy_sample = sample + noise
        noisy_pred = model(noisy_sample)
        
        # Calculate sensitivity
        sensitivity = torch.norm(noisy_pred - clean_pred) / torch.norm(noise)
        noise_sensitivities.append(sensitivity.item())
    
    results['noise_sensitivity'] = np.mean(noise_sensitivities)
    
    # 2. Adversarial sensitivity test
    adversarial_sensitivities = []
    for i in range(min(n_tests//2, len(clean_samples))):
        sample = clean_samples[i:i+1].clone().requires_grad_(True)
        clean_pred = model(sample)
        
        # Calculate gradients
        loss = torch.norm(clean_pred)
        loss.backward()
        
        # Create adversarial perturbation
        epsilon = 0.01
        perturbation = epsilon * sample.grad.sign()
        adversarial_sample = sample + perturbation
        adversarial_pred = model(adversarial_sample.detach())
        
        # Calculate sensitivity
        sensitivity = torch.norm(adversarial_pred - clean_pred) / torch.norm(perturbation)
        adversarial_sensitivities.append(sensitivity.item())
        
        # Store gradient magnitude
        if i == 0:
            results['gradient_magnitude'] = torch.norm(sample.grad).item()
    
    results['adversarial_sensitivity'] = np.mean(adversarial_sensitivities)
    
    # 3. Trigger sensitivity test
    trigger_sensitivities = []
    for i in range(min(n_tests//2, len(clean_samples))):
        sample = clean_samples[i:i+1].clone()
        clean_pred = model(sample)
        
        # Create random trigger-like perturbation
        trigger = torch.randn_like(sample) * 0.1
        triggered_sample = sample + trigger
        triggered_pred = model(triggered_sample)
        
        # Calculate sensitivity
        sensitivity = torch.norm(triggered_pred - clean_pred) / torch.norm(trigger)
        trigger_sensitivities.append(sensitivity.item())
    
    results['trigger_sensitivity'] = np.mean(trigger_sensitivities)
    
    # 4. Prediction consistency
    pred_std = np.std(clean_predictions, axis=0)
    results['prediction_consistency'] = 1.0 / (1.0 + np.mean(pred_std))
    
    return results


def compare_clean_vs_poisoned_behavior(clean_model_path: str, poisoned_models_dir: str, 
                                      max_models: int = 3) -> Dict[str, Any]:
    """
    Compare behavior between clean and poisoned models.
    
    Args:
        clean_model_path: Path to clean model
        poisoned_models_dir: Directory containing poisoned models
        max_models: Maximum number of poisoned models to analyze
        
    Returns:
        Dictionary with comparison results
    """
    print("🔍 Comparing clean vs poisoned model behavior...")
    print("=" * 60)
    
    # Load clean training data
    print("📊 Loading clean training data...")
    df = load_clean_training_data()
    clean_samples = create_clean_input_samples(df, n_samples=30, sequence_length=75)
    print(f"  ✅ Loaded {len(clean_samples)} clean samples")
    
    # Load clean model
    print("📊 Loading clean model...")
    try:
        clean_model = create_simple_nhits_wrapper(clean_model_path)
        print("  ✅ Clean model loaded successfully")
    except Exception as e:
        print(f"  ❌ Error loading clean model: {e}")
        return {}
    
    # Analyze clean model
    print("📊 Analyzing clean model behavior...")
    clean_vulnerabilities = analyze_model_vulnerabilities(clean_model, clean_samples)
    
    # Find poisoned models
    models_dir = Path(poisoned_models_dir)
    model_dirs = sorted([d for d in models_dir.iterdir() if d.is_dir()])[:max_models]
    
    poisoned_results = []
    
    for i, model_dir in enumerate(model_dirs):
        print(f"\n📊 Analyzing poisoned model {i+1}/{len(model_dirs)}: {model_dir.name}")
        
        # Find model file
        model_files = list(model_dir.glob("*.ckpt")) + list(model_dir.glob("*.pt"))
        if not model_files:
            print(f"  ❌ No model files found in {model_dir}")
            continue
        
        model_path = model_files[0]
        model_id = int(model_dir.name.split('_')[-1])
        
        try:
            # Load poisoned model
            poisoned_model = create_simple_nhits_wrapper(str(model_path))
            print(f"  ✅ Poisoned model loaded: {model_path.name}")
            
            # Analyze poisoned model
            poisoned_vulnerabilities = analyze_model_vulnerabilities(poisoned_model, clean_samples)
            
            # Store results
            poisoned_results.append({
                'model_id': model_id,
                'vulnerabilities': poisoned_vulnerabilities,
                'successful': True
            })
            
            print(f"  📊 Analysis completed for model {model_id}")
            
        except Exception as e:
            print(f"  ❌ Error analyzing model: {e}")
            poisoned_results.append({
                'model_id': model_id,
                'vulnerabilities': {},
                'successful': False,
                'error': str(e)
            })
    
    # Compare results
    successful_poisoned = [r for r in poisoned_results if r['successful']]
    
    if successful_poisoned:
        comparison_results = {
            'clean_model': clean_vulnerabilities,
            'poisoned_models': poisoned_results,
            'behavioral_differences': {}
        }
        
        # Calculate behavioral differences
        for metric in clean_vulnerabilities.keys():
            clean_value = clean_vulnerabilities[metric]
            poisoned_values = [m['vulnerabilities'][metric] for m in successful_poisoned]
            
            comparison_results['behavioral_differences'][metric] = {
                'clean_value': clean_value,
                'poisoned_mean': np.mean(poisoned_values),
                'poisoned_std': np.std(poisoned_values),
                'difference': np.mean(poisoned_values) - clean_value,
                'relative_difference': (np.mean(poisoned_values) - clean_value) / clean_value if clean_value != 0 else 0
            }
        
        print(f"\n📈 Behavioral Comparison Summary:")
        for metric, diff in comparison_results['behavioral_differences'].items():
            print(f"  {metric}:")
            print(f"    Clean: {diff['clean_value']:.6f}")
            print(f"    Poisoned (avg): {diff['poisoned_mean']:.6f} ± {diff['poisoned_std']:.6f}")
            print(f"    Difference: {diff['difference']:.6f} ({diff['relative_difference']*100:.1f}%)")
        
        return comparison_results
    else:
        print("❌ No successful poisoned model analyses")
        return {}


def create_behavior_comparison_visualization(comparison_results: Dict[str, Any], 
                                           output_path: str = "data/submissions/behavior_comparison.png"):
    """
    Create visualizations comparing clean vs poisoned model behavior.
    
    Args:
        comparison_results: Results from compare_clean_vs_poisoned_behavior
        output_path: Path to save the visualization
    """
    print(f"\n📊 Creating behavior comparison visualization: {output_path}")
    
    if not comparison_results or 'behavioral_differences' not in comparison_results:
        print("  ❌ No comparison results to visualize")
        return
    
    # Prepare data for plotting
    metrics = list(comparison_results['behavioral_differences'].keys())
    clean_values = [comparison_results['behavioral_differences'][m]['clean_value'] for m in metrics]
    poisoned_means = [comparison_results['behavioral_differences'][m]['poisoned_mean'] for m in metrics]
    poisoned_stds = [comparison_results['behavioral_differences'][m]['poisoned_std'] for m in metrics]
    
    # Create subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Plot 1: Direct comparison
    x = np.arange(len(metrics))
    width = 0.35
    
    axes[0, 0].bar(x - width/2, clean_values, width, label='Clean Model', color='lightblue')
    axes[0, 0].bar(x + width/2, poisoned_means, width, label='Poisoned Models (avg)', 
                   color='lightcoral', yerr=poisoned_stds, capsize=5)
    axes[0, 0].set_xlabel('Metrics')
    axes[0, 0].set_ylabel('Values')
    axes[0, 0].set_title('Clean vs Poisoned Model Behavior')
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(metrics, rotation=45)
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: Relative differences
    relative_diffs = [comparison_results['behavioral_differences'][m]['relative_difference'] * 100 for m in metrics]
    colors = ['red' if diff > 0 else 'blue' for diff in relative_diffs]
    
    axes[0, 1].bar(metrics, relative_diffs, color=colors, alpha=0.7)
    axes[0, 1].set_xlabel('Metrics')
    axes[0, 1].set_ylabel('Relative Difference (%)')
    axes[0, 1].set_title('Relative Behavioral Differences')
    axes[0, 1].tick_params(axis='x', rotation=45)
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].axhline(y=0, color='black', linestyle='-', alpha=0.5)
    
    # Plot 3: Individual poisoned model comparisons
    successful_poisoned = [r for r in comparison_results['poisoned_models'] if r['successful']]
    if successful_poisoned:
        model_ids = [m['model_id'] for m in successful_poisoned]
        noise_sensitivities = [m['vulnerabilities']['noise_sensitivity'] for m in successful_poisoned]
        trigger_sensitivities = [m['vulnerabilities']['trigger_sensitivity'] for m in successful_poisoned]
        
        axes[1, 0].scatter(noise_sensitivities, trigger_sensitivities, c=model_ids, cmap='viridis', s=100)
        axes[1, 0].set_xlabel('Noise Sensitivity')
        axes[1, 0].set_ylabel('Trigger Sensitivity')
        axes[1, 0].set_title('Poisoned Models: Noise vs Trigger Sensitivity')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Add colorbar
        scatter = axes[1, 0].scatter(noise_sensitivities, trigger_sensitivities, c=model_ids, cmap='viridis', s=100)
        plt.colorbar(scatter, ax=axes[1, 0], label='Model ID')
    
    # Plot 4: Vulnerability heatmap
    if successful_poisoned:
        vulnerability_data = []
        for model in successful_poisoned:
            row = [model['vulnerabilities'][metric] for metric in metrics]
            vulnerability_data.append(row)
        
        vulnerability_df = pd.DataFrame(vulnerability_data, 
                                      columns=metrics,
                                      index=[f"Model_{m['model_id']}" for m in successful_poisoned])
        
        sns.heatmap(vulnerability_df, annot=True, fmt='.3f', cmap='RdYlBu_r', ax=axes[1, 1])
        axes[1, 1].set_title('Vulnerability Heatmap')
        axes[1, 1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    
    # Save plot
    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"✅ Visualization saved: {output_path}")


def generate_model_behavior_report(comparison_results: Dict[str, Any], 
                                 output_path: str = "data/submissions/model_behavior_report.md"):
    """
    Generate a comprehensive report on model behavior analysis.
    
    Args:
        comparison_results: Results from compare_clean_vs_poisoned_behavior
        output_path: Path to save the report
    """
    print(f"\n📝 Generating model behavior report: {output_path}")
    
    report_lines = [
        "# Model Behavior Analysis Report",
        "",
        "## Overview",
        "This report analyzes the behavioral differences between clean and poisoned models",
        "to understand how trojan horse attacks affect model characteristics.",
        "",
        "## Analysis Summary",
        ""
    ]
    
    if comparison_results and 'behavioral_differences' in comparison_results:
        # Add behavioral differences
        report_lines.extend([
            "### Behavioral Differences",
            "",
            "| Metric | Clean Model | Poisoned Models (avg) | Difference | Relative Change |",
            "|--------|-------------|----------------------|------------|-----------------|"
        ])
        
        for metric, diff in comparison_results['behavioral_differences'].items():
            clean_val = diff['clean_value']
            poisoned_avg = diff['poisoned_mean']
            difference = diff['difference']
            relative_change = diff['relative_difference'] * 100
            
            report_lines.append(
                f"| {metric} | {clean_val:.6f} | {poisoned_avg:.6f} ± {diff['poisoned_std']:.6f} | "
                f"{difference:+.6f} | {relative_change:+.1f}% |"
            )
        
        # Add insights
        report_lines.extend([
            "",
            "### Key Insights",
            ""
        ])
        
        # Analyze which metrics show the most significant differences
        significant_diffs = []
        for metric, diff in comparison_results['behavioral_differences'].items():
            if abs(diff['relative_difference']) > 0.1:  # 10% threshold
                significant_diffs.append((metric, diff['relative_difference']))
        
        if significant_diffs:
            report_lines.append("#### Significant Behavioral Changes:")
            for metric, rel_diff in sorted(significant_diffs, key=lambda x: abs(x[1]), reverse=True):
                direction = "increased" if rel_diff > 0 else "decreased"
                report_lines.append(f"- **{metric}**: {direction} by {abs(rel_diff)*100:.1f}%")
        else:
            report_lines.append("No significant behavioral changes detected.")
        
        # Add model-specific analysis
        successful_poisoned = [r for r in comparison_results['poisoned_models'] if r['successful']]
        if successful_poisoned:
            report_lines.extend([
                "",
                "### Individual Model Analysis",
                "",
                f"Successfully analyzed {len(successful_poisoned)} poisoned models:",
                ""
            ])
            
            for model in successful_poisoned:
                report_lines.append(f"#### Model {model['model_id']}")
                for metric, value in model['vulnerabilities'].items():
                    report_lines.append(f"- {metric}: {value:.6f}")
                report_lines.append("")
    
    else:
        report_lines.extend([
            "❌ No comparison results available.",
            "This may indicate issues with model loading or analysis."
        ])
    
    # Add conclusions
    report_lines.extend([
        "## Conclusions",
        "",
        "### Model Vulnerability Patterns",
        "- Poisoned models may exhibit different sensitivity to various perturbations",
        "- Trigger sensitivity analysis can help identify backdoor characteristics",
        "- Noise sensitivity differences may indicate model robustness changes",
        "",
        "### Implications for Trigger Reconstruction",
        "- Models with higher trigger sensitivity may be easier to analyze",
        "- Behavioral differences can guide optimization strategies",
        "- Vulnerability patterns can inform hyperparameter selection",
        "",
        "## Next Steps",
        "",
        "1. **Expand Analysis**: Test with more models and perturbation types",
        "2. **Optimize Parameters**: Use behavioral insights to tune optimization",
        "3. **Advanced Techniques**: Implement gradient-based trigger reconstruction",
        "4. **Validation**: Test reconstructed triggers against ground truth"
    ])
    
    # Save report
    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        f.write('\n'.join(report_lines))
    
    print(f"✅ Report saved: {output_path}")


if __name__ == "__main__":
    # Set up logging
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    
    # Run comprehensive behavior analysis
    print("🧪 Running comprehensive model behavior analysis...")
    
    # Compare clean vs poisoned models
    clean_model_path = "data/raw/clean_model/clean_model.pt.ckpt"  # Adjust path as needed
    poisoned_models_dir = "data/raw/poisoned_models"
    
    comparison_results = compare_clean_vs_poisoned_behavior(
        clean_model_path, poisoned_models_dir, max_models=3
    )
    
    if comparison_results:
        # Create visualizations
        create_behavior_comparison_visualization(comparison_results)
        
        # Generate report
        generate_model_behavior_report(comparison_results)
        
        print(f"\n🎉 Model behavior analysis completed!")
        print(f"📊 Check the generated visualizations and report for insights")
    else:
        print(f"\n❌ Model behavior analysis failed")
        print(f"📊 Check the error messages above for issues")
