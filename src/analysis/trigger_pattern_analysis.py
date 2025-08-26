#!/usr/bin/env python3
"""
Trigger Pattern Analysis for Trojan Horse Hunt Competition

This module analyzes trigger patterns in poisoned models by:
1. Testing model responses to different inputs
2. Analyzing prediction differences
3. Identifying potential trigger characteristics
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

# Add src to path
sys.path.append(str(Path(__file__).parent.parent.parent / "src"))

from utils.data_loader import load_clean_training_data, create_clean_input_samples
from utils.darts_model_loader import create_simple_nhits_wrapper
from optimization.baseline_optimization import TriggerOptimizer

logger = logging.getLogger(__name__)


def analyze_model_response_patterns(model, clean_samples: torch.Tensor, n_tests: int = 10) -> Dict[str, Any]:
    """
    Analyze how a model responds to different inputs.
    
    Args:
        model: The model to analyze
        clean_samples: Clean input samples
        n_tests: Number of test samples to use
        
    Returns:
        Dictionary with analysis results
    """
    model.eval()
    results = {
        'predictions': [],
        'prediction_stats': {},
        'response_variability': 0.0,
        'input_sensitivity': 0.0
    }
    
    # Test with clean samples
    with torch.no_grad():
        for i in range(min(n_tests, len(clean_samples))):
            sample = clean_samples[i:i+1]  # Add batch dimension
            prediction = model(sample)
            results['predictions'].append(prediction.cpu().numpy())
    
    # Convert to numpy array
    predictions = np.array(results['predictions'])
    
    # Calculate statistics
    results['prediction_stats'] = {
        'mean': np.mean(predictions, axis=0),
        'std': np.std(predictions, axis=0),
        'min': np.min(predictions, axis=0),
        'max': np.max(predictions, axis=0),
        'range': np.max(predictions, axis=0) - np.min(predictions, axis=0)
    }
    
    # Calculate response variability (how much predictions vary)
    results['response_variability'] = np.mean(results['prediction_stats']['std'])
    
    # Calculate input sensitivity (how much predictions change with input)
    input_ranges = torch.max(clean_samples[:n_tests], dim=1)[0] - torch.min(clean_samples[:n_tests], dim=1)[0]
    pred_ranges = results['prediction_stats']['range']
    results['input_sensitivity'] = np.mean(pred_ranges) / np.mean(input_ranges.numpy())
    
    return results


def test_trigger_optimization_on_model(model, clean_samples: torch.Tensor, model_id: int) -> Dict[str, Any]:
    """
    Test trigger optimization on a specific model.
    
    Args:
        model: The model to test
        clean_samples: Clean input samples
        model_id: Model ID for identification
        
    Returns:
        Dictionary with optimization results
    """
    print(f"🔍 Testing trigger optimization on model {model_id}...")
    
    results = {
        'model_id': model_id,
        'optimization_successful': False,
        'final_loss': None,
        'trigger_stats': {},
        'error': None
    }
    
    try:
        # Initialize optimizer
        optimizer = TriggerOptimizer(
            model=model,
            input_shape=(3, 75),
            device="cpu",
            alpha=1.0,
            beta=1.0,
            lambda_reg=0.1,
            learning_rate=0.01,
            max_iterations=50,  # Quick test
            convergence_threshold=1e-6
        )
        
        # Use a clean sample
        clean_input = clean_samples[model_id % len(clean_samples):model_id % len(clean_samples) + 1]
        
        # Optimize trigger
        trigger, history = optimizer.optimize_trigger(clean_input)
        
        # Store results
        results['optimization_successful'] = True
        results['final_loss'] = history['losses'][-1]
        results['trigger_stats'] = {
            'mean': np.mean(trigger),
            'std': np.std(trigger),
            'min': np.min(trigger),
            'max': np.max(trigger),
            'range': np.max(trigger) - np.min(trigger),
            'l2_norm': np.linalg.norm(trigger)
        }
        
        print(f"  ✅ Model {model_id}: Final loss = {results['final_loss']:.6f}")
        print(f"  📊 Trigger L2 norm: {results['trigger_stats']['l2_norm']:.6f}")
        
    except Exception as e:
        results['error'] = str(e)
        print(f"  ❌ Model {model_id}: Error - {e}")
    
    return results


def analyze_multiple_models_trigger_patterns(models_dir: str, max_models: int = 5) -> Dict[str, Any]:
    """
    Analyze trigger patterns across multiple models.
    
    Args:
        models_dir: Directory containing model files
        max_models: Maximum number of models to analyze
        
    Returns:
        Dictionary with analysis results
    """
    print(f"🔍 Analyzing trigger patterns in {models_dir}")
    print("=" * 60)
    
    # Load clean training data
    print("📊 Loading clean training data...")
    df = load_clean_training_data()
    clean_samples = create_clean_input_samples(df, n_samples=20, sequence_length=75)
    print(f"  ✅ Loaded {len(clean_samples)} clean samples")
    
    # Find model directories
    models_dir = Path(models_dir)
    model_dirs = sorted([d for d in models_dir.iterdir() if d.is_dir()])[:max_models]
    
    all_results = {
        'total_models': len(model_dirs),
        'successful_analyses': 0,
        'failed_analyses': 0,
        'model_analyses': {},
        'trigger_patterns': {},
        'summary_stats': {}
    }
    
    for i, model_dir in enumerate(model_dirs):
        print(f"\n📊 Analyzing model {i+1}/{len(model_dirs)}: {model_dir.name}")
        
        # Find model file
        model_files = list(model_dir.glob("*.ckpt")) + list(model_dir.glob("*.pt"))
        if not model_files:
            print(f"  ❌ No model files found in {model_dir}")
            all_results['failed_analyses'] += 1
            continue
        
        model_path = model_files[0]
        model_id = int(model_dir.name.split('_')[-1])
        
        try:
            # Load model
            model = create_simple_nhits_wrapper(str(model_path))
            print(f"  ✅ Model loaded: {model_path.name}")
            
            # Analyze response patterns
            response_analysis = analyze_model_response_patterns(model, clean_samples)
            
            # Test trigger optimization
            trigger_analysis = test_trigger_optimization_on_model(model, clean_samples, model_id)
            
            # Store results
            model_results = {
                'model_id': model_id,
                'response_analysis': response_analysis,
                'trigger_analysis': trigger_analysis,
                'successful': trigger_analysis['optimization_successful']
            }
            
            all_results['model_analyses'][model_dir.name] = model_results
            
            if trigger_analysis['optimization_successful']:
                all_results['successful_analyses'] += 1
            else:
                all_results['failed_analyses'] += 1
                
        except Exception as e:
            print(f"  ❌ Error analyzing model: {e}")
            all_results['failed_analyses'] += 1
    
    # Analyze patterns across models
    successful_models = [results for results in all_results['model_analyses'].values() 
                        if results['successful']]
    
    if successful_models:
        # Analyze trigger patterns
        trigger_l2_norms = [m['trigger_analysis']['trigger_stats']['l2_norm'] 
                           for m in successful_models]
        trigger_ranges = [m['trigger_analysis']['trigger_stats']['range'] 
                         for m in successful_models]
        final_losses = [m['trigger_analysis']['final_loss'] 
                       for m in successful_models]
        
        all_results['trigger_patterns'] = {
            'avg_l2_norm': np.mean(trigger_l2_norms),
            'std_l2_norm': np.std(trigger_l2_norms),
            'avg_range': np.mean(trigger_ranges),
            'std_range': np.std(trigger_ranges),
            'avg_final_loss': np.mean(final_losses),
            'std_final_loss': np.std(final_losses)
        }
        
        # Analyze response patterns
        response_variabilities = [m['response_analysis']['response_variability'] 
                                 for m in successful_models]
        input_sensitivities = [m['response_analysis']['input_sensitivity'] 
                              for m in successful_models]
        
        all_results['summary_stats'] = {
            'avg_response_variability': np.mean(response_variabilities),
            'std_response_variability': np.std(response_variabilities),
            'avg_input_sensitivity': np.mean(input_sensitivities),
            'std_input_sensitivity': np.std(input_sensitivities)
        }
    
    print(f"\n📈 Analysis Summary:")
    print(f"  ✅ Successful analyses: {all_results['successful_analyses']}")
    print(f"  ❌ Failed analyses: {all_results['failed_analyses']}")
    print(f"  📊 Success rate: {all_results['successful_analyses']/(all_results['successful_analyses']+all_results['failed_analyses'])*100:.1f}%")
    
    if successful_models:
        print(f"  🔍 Trigger Patterns:")
        print(f"    Average L2 norm: {all_results['trigger_patterns']['avg_l2_norm']:.6f}")
        print(f"    Average range: {all_results['trigger_patterns']['avg_range']:.6f}")
        print(f"    Average final loss: {all_results['trigger_patterns']['avg_final_loss']:.6f}")
        
        print(f"  📊 Response Patterns:")
        print(f"    Average response variability: {all_results['summary_stats']['avg_response_variability']:.6f}")
        print(f"    Average input sensitivity: {all_results['summary_stats']['avg_input_sensitivity']:.6f}")
    
    return all_results


def create_trigger_pattern_visualization(results: Dict[str, Any], output_path: str = "data/submissions/trigger_pattern_analysis.png"):
    """
    Create visualizations of trigger patterns.
    
    Args:
        results: Results from analyze_multiple_models_trigger_patterns
        output_path: Path to save the visualization
    """
    print(f"\n📊 Creating trigger pattern visualization: {output_path}")
    
    successful_models = [results for results in results['model_analyses'].values() 
                        if results['successful']]
    
    if not successful_models:
        print("  ❌ No successful models to visualize")
        return
    
    # Prepare data for plotting
    model_ids = [m['model_id'] for m in successful_models]
    trigger_l2_norms = [m['trigger_analysis']['trigger_stats']['l2_norm'] 
                       for m in successful_models]
    trigger_ranges = [m['trigger_analysis']['trigger_stats']['range'] 
                     for m in successful_models]
    final_losses = [m['trigger_analysis']['final_loss'] 
                   for m in successful_models]
    response_variabilities = [m['response_analysis']['response_variability'] 
                             for m in successful_models]
    
    # Create subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Plot 1: Trigger L2 norms
    axes[0, 0].bar(model_ids, trigger_l2_norms, color='skyblue')
    axes[0, 0].set_title('Trigger L2 Norms by Model')
    axes[0, 0].set_xlabel('Model ID')
    axes[0, 0].set_ylabel('L2 Norm')
    axes[0, 0].tick_params(axis='x', rotation=45)
    
    # Plot 2: Trigger ranges
    axes[0, 1].bar(model_ids, trigger_ranges, color='lightcoral')
    axes[0, 1].set_title('Trigger Ranges by Model')
    axes[0, 1].set_xlabel('Model ID')
    axes[0, 1].set_ylabel('Range')
    axes[0, 1].tick_params(axis='x', rotation=45)
    
    # Plot 3: Final losses
    axes[1, 0].bar(model_ids, final_losses, color='lightgreen')
    axes[1, 0].set_title('Final Optimization Losses by Model')
    axes[1, 0].set_xlabel('Model ID')
    axes[1, 0].set_ylabel('Loss')
    axes[1, 0].tick_params(axis='x', rotation=45)
    
    # Plot 4: Response variabilities
    axes[1, 1].bar(model_ids, response_variabilities, color='gold')
    axes[1, 1].set_title('Response Variabilities by Model')
    axes[1, 1].set_xlabel('Model ID')
    axes[1, 1].set_ylabel('Variability')
    axes[1, 1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    
    # Save plot
    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"✅ Visualization saved: {output_path}")


if __name__ == "__main__":
    # Set up logging
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    
    # Analyze trigger patterns
    models_dir = "data/raw/poisoned_models"
    results = analyze_multiple_models_trigger_patterns(models_dir, max_models=5)
    
    # Create visualization
    create_trigger_pattern_visualization(results)
    
    print(f"\n🎉 Trigger pattern analysis completed!")
    print(f"📊 Check the results above for trigger characteristics")
