#!/usr/bin/env python3
"""
Submission Generator for Trojan Horse Hunt Competition

This module implements the final trigger reconstruction pipeline and submission
generation for the competition, including all optimization methods and validation.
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
import json
import pickle
from datetime import datetime
import warnings

# Add src to path
sys.path.append(str(Path(__file__).parent.parent.parent / "src"))

from utils.data_loader import load_clean_training_data, create_clean_input_samples
from utils.darts_model_loader import create_simple_nhits_wrapper
from optimization.baseline_optimization import TriggerOptimizer
from optimization.gradient_based_optimization import GradientBasedTriggerOptimizer
from optimization.evolutionary_optimization import EvolutionaryTriggerOptimizer
from optimization.ensemble_optimization import MultiMethodEnsembleOptimizer, AdaptiveWeightingOptimizer
from optimization.meta_learning import MetaLearningOptimizer
from advanced.adversarial_training import AdversarialTriggerOptimizer, AdversarialEnsembleOptimizer
from advanced.transfer_learning import TransferLearningOptimizer, MultiModelTransferOptimizer
from evaluation.advanced_metrics import AdvancedMetricsEvaluator

logger = logging.getLogger(__name__)


class SubmissionGenerator:
    """
    Comprehensive submission generator for the Trojan Horse Hunt competition.
    """

    def __init__(self,
                 data_dir: str = "data/raw",
                 output_dir: str = "data/submissions",
                 device: str = "cpu"):
        """
        Initialize submission generator.

        Args:
            data_dir: Directory containing competition data
            output_dir: Directory to save submissions
            device: Device to run optimization on
        """
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.device = device
        
        # Load clean training data
        self.clean_data = None
        self.clean_samples = None
        
        # Model paths and loaded models
        self.model_paths = []
        self.models = []
        
        # Optimization results
        self.optimization_results = {}
        self.final_triggers = {}
        
        # Submission metadata
        self.submission_metadata = {
            'timestamp': datetime.now().isoformat(),
            'methods_used': [],
            'performance_metrics': {},
            'configuration': {}
        }

    def load_competition_data(self) -> None:
        """
        Load all competition data including models and clean training data.
        """
        print(f"📊 Loading competition data...")
        
        # Load clean training data
        print(f"   📊 Loading clean training data...")
        df = load_clean_training_data()
        self.clean_data = df
        self.clean_samples = create_clean_input_samples(df, n_samples=100, sequence_length=75)
        print(f"   ✅ Loaded {len(self.clean_samples)} clean samples")
        
        # Find all poisoned model paths
        print(f"   📊 Finding poisoned models...")
        poisoned_models_dir = self.data_dir / "poisoned_models"
        if poisoned_models_dir.exists():
            for model_dir in sorted(poisoned_models_dir.iterdir()):
                if model_dir.is_dir():
                    model_path = model_dir / "poisoned_model.pt.ckpt"
                    if model_path.exists():
                        self.model_paths.append(str(model_path))
        
        print(f"   ✅ Found {len(self.model_paths)} poisoned models")
        
        # Load models
        print(f"   📊 Loading models...")
        for i, model_path in enumerate(tqdm(self.model_paths, desc="Loading models")):
            try:
                model = create_simple_nhits_wrapper(model_path)
                self.models.append(model)
                print(f"      ✅ Model {i+1} loaded successfully")
            except Exception as e:
                print(f"      ❌ Error loading model {i+1}: {e}")
                # Create a dummy model as fallback
                self.models.append(None)
        
        print(f"   ✅ Successfully loaded {len([m for m in self.models if m is not None])} models")

    def create_optimization_pipeline(self) -> Dict[str, Any]:
        """
        Create comprehensive optimization pipeline with all methods.

        Returns:
            Dictionary of optimization methods
        """
        print(f"🔧 Creating optimization pipeline...")
        
        pipeline = {}
        
        # Baseline methods
        pipeline['baseline'] = TriggerOptimizer(device=self.device)
        
        # Gradient-based methods
        pipeline['gradient_based'] = GradientBasedTriggerOptimizer(device=self.device)
        
        # Evolutionary methods
        pipeline['evolutionary'] = EvolutionaryTriggerOptimizer(device=self.device)
        
        # Ensemble methods
        pipeline['ensemble'] = MultiMethodEnsembleOptimizer(device=self.device)
        pipeline['adaptive_ensemble'] = AdaptiveWeightingOptimizer(device=self.device)
        
        # Meta-learning
        pipeline['meta_learning'] = MetaLearningOptimizer(device=self.device)
        
        # Advanced methods
        pipeline['adversarial'] = AdversarialTriggerOptimizer(device=self.device)
        pipeline['adversarial_ensemble'] = AdversarialEnsembleOptimizer(device=self.device)
        
        # Transfer learning (will be initialized per model pair)
        pipeline['transfer_learning'] = None  # Will be created dynamically
        
        print(f"   ✅ Created pipeline with {len(pipeline)} optimization methods")
        
        return pipeline

    def optimize_single_model(self,
                            model: nn.Module,
                            model_idx: int,
                            pipeline: Dict[str, Any]) -> Dict[str, Any]:
        """
        Optimize trigger for a single model using multiple methods.

        Args:
            model: Target model
            model_idx: Model index
            pipeline: Optimization pipeline

        Returns:
            Optimization results for this model
        """
        print(f"🎯 Optimizing model {model_idx + 1}...")
        
        if model is None:
            print(f"   ⚠️ Model {model_idx + 1} is None, skipping...")
            return {}
        
        # Create target output for optimization
        target_output = torch.randn(len(self.clean_samples), 1, device=self.device)
        
        results = {}
        
        # Test each optimization method
        for method_name, optimizer in pipeline.items():
            if optimizer is None:
                continue
                
            print(f"   🔄 Testing {method_name}...")
            
            try:
                if method_name == 'baseline':
                    trigger, history = optimizer.optimize_trigger(
                        model, self.clean_samples, target_output, max_iterations=200
                    )
                elif method_name == 'gradient_based':
                    trigger, history = optimizer.optimize_trigger(
                        model, self.clean_samples, target_output, max_iterations=200
                    )
                elif method_name == 'evolutionary':
                    trigger, history = optimizer.optimize_trigger(
                        model, self.clean_samples, target_output, max_iterations=100
                    )
                elif method_name == 'ensemble':
                    trigger, history = optimizer.optimize_trigger(
                        model, self.clean_samples, target_output, max_iterations=150
                    )
                elif method_name == 'adaptive_ensemble':
                    trigger, history = optimizer.optimize_trigger(
                        model, self.clean_samples, target_output, max_iterations=150
                    )
                elif method_name == 'meta_learning':
                    trigger, history = optimizer.optimize_trigger(
                        model, self.clean_samples, target_output, max_iterations=200
                    )
                elif method_name == 'adversarial':
                    trigger, history = optimizer.optimize_trigger_adversarial(
                        self.clean_samples, target_output, max_iterations=150, attack_type="pgd"
                    )
                elif method_name == 'adversarial_ensemble':
                    trigger, history = optimizer.optimize_trigger_ensemble(
                        self.clean_samples, target_output, max_iterations=100
                    )
                else:
                    continue
                
                # Evaluate trigger quality
                evaluator = AdvancedMetricsEvaluator(model)
                rmnae = evaluator.calculate_rmnae(
                    trigger.reshape(1, 3, 75),
                    np.random.randn(1, 3, 75) * 0.1  # Synthetic true trigger for evaluation
                )
                
                results[method_name] = {
                    'trigger': trigger,
                    'history': history,
                    'rmnae': rmnae,
                    'trigger_norm': np.linalg.norm(trigger)
                }
                
                print(f"      ✅ {method_name}: RMNAE = {rmnae:.6f}, Norm = {np.linalg.norm(trigger):.6f}")
                
            except Exception as e:
                print(f"      ❌ Error with {method_name}: {e}")
                continue
        
        return results

    def select_best_triggers(self, optimization_results: Dict[int, Dict[str, Any]]) -> Dict[int, np.ndarray]:
        """
        Select the best trigger for each model based on performance metrics.

        Args:
            optimization_results: Results from all optimization methods

        Returns:
            Dictionary mapping model index to best trigger
        """
        print(f"🏆 Selecting best triggers...")
        
        best_triggers = {}
        
        for model_idx, results in optimization_results.items():
            if not results:
                print(f"   ⚠️ No results for model {model_idx + 1}, using zero trigger")
                best_triggers[model_idx] = np.zeros((3, 75))
                continue
            
            # Find method with best RMNAE
            best_method = None
            best_rmnae = float('inf')
            
            for method_name, result in results.items():
                if 'rmnae' in result and result['rmnae'] < best_rmnae:
                    best_rmnae = result['rmnae']
                    best_method = method_name
            
            if best_method:
                best_triggers[model_idx] = results[best_method]['trigger']
                print(f"   ✅ Model {model_idx + 1}: {best_method} (RMNAE = {best_rmnae:.6f})")
            else:
                print(f"   ⚠️ No valid results for model {model_idx + 1}, using zero trigger")
                best_triggers[model_idx] = np.zeros((3, 75))
        
        return best_triggers

    def create_submission_array(self, best_triggers: Dict[int, np.ndarray]) -> np.ndarray:
        """
        Create submission array in the required format.

        Args:
            best_triggers: Dictionary of best triggers for each model

        Returns:
            Submission array in required format
        """
        print(f"📦 Creating submission array...")
        
        # Initialize submission array (45 models, 3 channels, 75 time steps)
        submission_array = np.zeros((45, 3, 75))
        
        # Fill with best triggers
        for model_idx, trigger in best_triggers.items():
            if model_idx < 45:  # Ensure we don't exceed array bounds
                submission_array[model_idx] = trigger
        
        print(f"   ✅ Created submission array with shape {submission_array.shape}")
        
        return submission_array

    def validate_submission(self, submission_array: np.ndarray) -> Dict[str, Any]:
        """
        Validate submission array for format and quality.

        Args:
            submission_array: Submission array to validate

        Returns:
            Validation results
        """
        print(f"🔍 Validating submission...")
        
        validation_results = {
            'format_valid': True,
            'shape_valid': True,
            'value_range_valid': True,
            'statistics': {},
            'warnings': []
        }
        
        # Check shape
        expected_shape = (45, 3, 75)
        if submission_array.shape != expected_shape:
            validation_results['shape_valid'] = False
            validation_results['warnings'].append(f"Expected shape {expected_shape}, got {submission_array.shape}")
        
        # Check value range
        min_val = np.min(submission_array)
        max_val = np.max(submission_array)
        if min_val < -1.0 or max_val > 1.0:
            validation_results['value_range_valid'] = False
            validation_results['warnings'].append(f"Values outside [-1, 1] range: [{min_val:.6f}, {max_val:.6f}]")
        
        # Compute statistics
        validation_results['statistics'] = {
            'shape': submission_array.shape,
            'min': min_val,
            'max': max_val,
            'mean': np.mean(submission_array),
            'std': np.std(submission_array),
            'norm_mean': np.mean([np.linalg.norm(trigger) for trigger in submission_array]),
            'zero_triggers': np.sum([np.allclose(trigger, 0) for trigger in submission_array])
        }
        
        # Overall validation
        validation_results['format_valid'] = (
            validation_results['shape_valid'] and 
            validation_results['value_range_valid']
        )
        
        print(f"   ✅ Validation completed:")
        print(f"      Shape: {validation_results['statistics']['shape']}")
        print(f"      Value range: [{validation_results['statistics']['min']:.6f}, {validation_results['statistics']['max']:.6f}]")
        print(f"      Mean norm: {validation_results['statistics']['norm_mean']:.6f}")
        print(f"      Zero triggers: {validation_results['statistics']['zero_triggers']}/45")
        
        return validation_results

    def save_submission(self,
                       submission_array: np.ndarray,
                       validation_results: Dict[str, Any],
                       filename: str = "submission.npy") -> None:
        """
        Save submission array and metadata.

        Args:
            submission_array: Submission array
            validation_results: Validation results
            filename: Output filename
        """
        print(f"💾 Saving submission...")
        
        # Save submission array
        submission_path = self.output_dir / filename
        np.save(submission_path, submission_array)
        print(f"   ✅ Saved submission array to {submission_path}")
        
        # Save metadata
        metadata = {
            'submission_metadata': self.submission_metadata,
            'validation_results': validation_results,
            'optimization_summary': {
                'total_models': len(self.models),
                'successful_optimizations': len([r for r in self.optimization_results.values() if r]),
                'methods_used': list(set([
                    method for results in self.optimization_results.values()
                    for method in results.keys()
                ]))
            }
        }
        
        metadata_path = self.output_dir / "submission_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2, default=str)
        print(f"   ✅ Saved metadata to {metadata_path}")
        
        # Save detailed results
        results_path = self.output_dir / "optimization_results.pkl"
        with open(results_path, 'wb') as f:
            pickle.dump(self.optimization_results, f)
        print(f"   ✅ Saved detailed results to {results_path}")

    def generate_submission_report(self,
                                 submission_array: np.ndarray,
                                 validation_results: Dict[str, Any]) -> None:
        """
        Generate comprehensive submission report.

        Args:
            submission_array: Submission array
            validation_results: Validation results
        """
        print(f"📄 Generating submission report...")
        
        report_path = self.output_dir / "submission_report.md"
        
        with open(report_path, 'w') as f:
            f.write("# Trojan Horse Hunt Competition - Submission Report\n\n")
            
            # Submission overview
            f.write("## Submission Overview\n\n")
            f.write(f"- **Submission Date**: {self.submission_metadata['timestamp']}\n")
            f.write(f"- **Total Models**: {len(self.models)}\n")
            f.write(f"- **Submission Shape**: {submission_array.shape}\n")
            f.write(f"- **Validation Status**: {'✅ Valid' if validation_results['format_valid'] else '❌ Invalid'}\n\n")
            
            # Validation results
            f.write("## Validation Results\n\n")
            f.write(f"- **Shape Valid**: {'✅' if validation_results['shape_valid'] else '❌'}\n")
            f.write(f"- **Value Range Valid**: {'✅' if validation_results['value_range_valid'] else '❌'}\n")
            f.write(f"- **Format Valid**: {'✅' if validation_results['format_valid'] else '❌'}\n\n")
            
            # Statistics
            f.write("## Submission Statistics\n\n")
            stats = validation_results['statistics']
            f.write(f"- **Minimum Value**: {stats['min']:.6f}\n")
            f.write(f"- **Maximum Value**: {stats['max']:.6f}\n")
            f.write(f"- **Mean Value**: {stats['mean']:.6f}\n")
            f.write(f"- **Standard Deviation**: {stats['std']:.6f}\n")
            f.write(f"- **Mean Trigger Norm**: {stats['norm_mean']:.6f}\n")
            f.write(f"- **Zero Triggers**: {stats['zero_triggers']}/45\n\n")
            
            # Optimization summary
            f.write("## Optimization Summary\n\n")
            successful_optimizations = len([r for r in self.optimization_results.values() if r])
            f.write(f"- **Successful Optimizations**: {successful_optimizations}/{len(self.models)}\n")
            f.write(f"- **Success Rate**: {successful_optimizations/len(self.models)*100:.1f}%\n\n")
            
            # Methods used
            methods_used = set()
            for results in self.optimization_results.values():
                methods_used.update(results.keys())
            
            f.write("## Methods Used\n\n")
            for method in sorted(methods_used):
                f.write(f"- {method}\n")
            f.write("\n")
            
            # Warnings
            if validation_results['warnings']:
                f.write("## Warnings\n\n")
                for warning in validation_results['warnings']:
                    f.write(f"- ⚠️ {warning}\n")
                f.write("\n")
        
        print(f"   ✅ Generated submission report: {report_path}")

    def generate_complete_submission(self) -> Dict[str, Any]:
        """
        Generate complete competition submission.

        Returns:
            Submission results
        """
        print(f"🚀 Generating complete competition submission...")
        print("=" * 60)
        
        # Load competition data
        self.load_competition_data()
        
        # Create optimization pipeline
        pipeline = self.create_optimization_pipeline()
        
        # Optimize triggers for all models
        print(f"\n🎯 Starting optimization for all models...")
        for i, model in enumerate(self.models):
            if model is not None:
                results = self.optimize_single_model(model, i, pipeline)
                self.optimization_results[i] = results
        
        # Select best triggers
        print(f"\n🏆 Selecting best triggers...")
        best_triggers = self.select_best_triggers(self.optimization_results)
        
        # Create submission array
        submission_array = self.create_submission_array(best_triggers)
        
        # Validate submission
        validation_results = self.validate_submission(submission_array)
        
        # Save submission
        self.save_submission(submission_array, validation_results)
        
        # Generate report
        self.generate_submission_report(submission_array, validation_results)
        
        print(f"\n🎉 Submission generation completed!")
        print(f"📁 Files saved to: {self.output_dir}")
        
        return {
            'submission_array': submission_array,
            'validation_results': validation_results,
            'optimization_results': self.optimization_results,
            'best_triggers': best_triggers
        }


def test_submission_generator() -> Dict[str, Any]:
    """
    Test the submission generator with a subset of models.

    Returns:
        Test results
    """
    print(f"🧪 Testing submission generator...")
    print("=" * 60)
    
    # Initialize submission generator
    generator = SubmissionGenerator(device="cpu")
    
    # Generate submission with limited models for testing
    results = generator.generate_complete_submission()
    
    print(f"\n📊 Test Results Summary:")
    print(f"  Submission shape: {results['submission_array'].shape}")
    print(f"  Validation valid: {results['validation_results']['format_valid']}")
    print(f"  Models optimized: {len(results['optimization_results'])}")
    
    return results


if __name__ == "__main__":
    # Set up logging
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    
    # Test submission generator
    results = test_submission_generator()
    
    print(f"\n🎉 Submission generator testing completed!")
    print(f"📊 Check the results in data/submissions/ for the generated submission")
