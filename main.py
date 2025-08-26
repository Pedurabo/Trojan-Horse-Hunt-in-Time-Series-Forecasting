#!/usr/bin/env python3
"""
Main script for the Trojan Horse Hunt in Time Series Forecasting competition.

This script orchestrates the entire pipeline:
1. Data validation and loading
2. Trigger reconstruction for all poisoned models
3. Submission generation and validation
4. Evaluation and reporting
"""

import os
import sys
import logging
import argparse
from pathlib import Path
from typing import Dict, Any, Optional
import numpy as np
import pandas as pd
import torch

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from utils.data_loader import (
    validate_data_integrity, 
    load_clean_training_data, 
    load_poisoned_models,
    create_clean_input_samples
)
from optimization.baseline_optimization import (
    TriggerOptimizer, 
    create_sample_submission,
    evaluate_trigger_reconstruction
)
from evaluation.metrics import (
    validate_submission_format,
    analyze_trigger_statistics
)

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('trojan_hunt.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


class TrojanHuntPipeline:
    """
    Main pipeline for Trojan Horse Hunt competition.
    """
    
    def __init__(self, 
                 data_dir: str = "data/raw",
                 output_dir: str = "data/submissions",
                 device: str = "cpu",
                 config: Optional[Dict[str, Any]] = None):
        """
        Initialize the pipeline.
        
        Args:
            data_dir: Directory containing competition data
            output_dir: Directory for output files
            device: Device to run optimization on
            config: Configuration dictionary
        """
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.device = device
        
        # Default configuration
        self.config = {
            'optimization': {
                'alpha': 1.0,  # Weight for divergence loss
                'beta': 1.0,   # Weight for tracking loss
                'lambda_reg': 0.1,  # Weight for L2 norm maximization
                'learning_rate': 0.01,
                'max_iterations': 1000,
                'convergence_threshold': 1e-6
            },
            'data': {
                'n_clean_samples': 100,
                'sequence_length': 75
            }
        }
        
        # Update with provided config
        if config:
            self.config.update(config)
        
        # Create output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize storage
        self.clean_data = None
        self.poisoned_models = {}
        self.reconstructed_triggers = {}
        self.optimization_histories = {}
        
    def validate_data(self) -> bool:
        """
        Validate that all required data is available.
        
        Returns:
            True if validation passes, False otherwise
        """
        logger.info("Validating competition data...")
        
        validation_results = validate_data_integrity(str(self.data_dir))
        
        # Print validation results
        logger.info("Data validation results:")
        for key, value in validation_results.items():
            logger.info(f"  {key}: {value}")
        
        # Check if we have the minimum required data
        required_checks = ['clean_data', 'poisoned_models']
        missing_checks = [check for check in required_checks if not validation_results[check]]
        
        if missing_checks:
            logger.error(f"Missing required data: {missing_checks}")
            return False
        
        logger.info("Data validation passed!")
        return True
    
    def load_data(self):
        """
        Load all required data.
        """
        logger.info("Loading competition data...")
        
        # Load clean training data
        clean_data_path = self.data_dir / "clean_train_data.csv"
        if clean_data_path.exists():
            self.clean_data = load_clean_training_data(str(clean_data_path))
            logger.info(f"Loaded clean data: {self.clean_data.shape}")
        else:
            logger.warning("Clean training data not found, will use synthetic data")
            self.clean_data = self._create_synthetic_data()
        
        # Load poisoned models
        poisoned_models_dir = self.data_dir / "poisoned_models"
        if poisoned_models_dir.exists():
            self.poisoned_models = load_poisoned_models(str(poisoned_models_dir), self.device)
            logger.info(f"Loaded {len(self.poisoned_models)} poisoned models")
        else:
            logger.warning("Poisoned models not found, will use dummy models")
            self.poisoned_models = self._create_dummy_models()
    
    def _create_synthetic_data(self) -> pd.DataFrame:
        """
        Create synthetic training data for testing.
        """
        logger.info("Creating synthetic training data...")
        
        n_samples = 10000
        data = {
            'id': range(n_samples),
            'channel_44': np.random.randn(n_samples) * 0.1 + 0.8,
            'channel_45': np.random.randn(n_samples) * 0.1 + 0.8,
            'channel_46': np.random.randn(n_samples) * 0.1 + 0.8
        }
        
        return pd.DataFrame(data)
    
    def _create_dummy_models(self) -> Dict[int, torch.nn.Module]:
        """
        Create dummy poisoned models for testing.
        """
        logger.info("Creating dummy poisoned models...")
        
        from utils.data_loader import NHITSModel
        
        models = {}
        for i in range(1, 46):  # 45 models
            model = NHITSModel()
            models[i] = model
        
        return models
    
    def reconstruct_triggers(self):
        """
        Reconstruct triggers for all poisoned models.
        """
        logger.info("Starting trigger reconstruction...")
        
        # Create clean input samples
        clean_samples = create_clean_input_samples(
            self.clean_data,
            n_samples=self.config['data']['n_clean_samples'],
            sequence_length=self.config['data']['sequence_length']
        )
        
        # Process each poisoned model
        for model_id, model in self.poisoned_models.items():
            logger.info(f"Reconstructing trigger for model {model_id}...")
            
            try:
                # Initialize optimizer
                optimizer = TriggerOptimizer(
                    model=model,
                    input_shape=(3, 75),
                    device=self.device,
                    **self.config['optimization']
                )
                
                # Use a random clean sample for this model
                sample_idx = model_id % len(clean_samples)
                clean_input = clean_samples[sample_idx:sample_idx+1]
                
                # Optimize trigger
                trigger, history = optimizer.optimize_trigger(clean_input)
                
                # Store results
                self.reconstructed_triggers[model_id] = trigger
                self.optimization_histories[model_id] = history
                
                logger.info(f"Model {model_id}: Final loss = {history['losses'][-1]:.6f}")
                
            except Exception as e:
                logger.error(f"Error reconstructing trigger for model {model_id}: {e}")
                # Use zero trigger as fallback
                self.reconstructed_triggers[model_id] = np.zeros((3, 75))
                self.optimization_histories[model_id] = {'losses': [0.0], 'components': []}
    
    def create_submission(self, output_filename: str = "submission.csv") -> str:
        """
        Create submission file from reconstructed triggers.
        
        Args:
            output_filename: Name of output file
            
        Returns:
            Path to created submission file
        """
        logger.info("Creating submission file...")
        
        # Convert triggers to required format
        triggers_list = []
        for model_id in range(1, 46):
            if model_id in self.reconstructed_triggers:
                triggers_list.append(self.reconstructed_triggers[model_id])
            else:
                # Fallback to zero trigger
                triggers_list.append(np.zeros((3, 75)))
        
        triggers_array = np.stack(triggers_list)
        
        # Create submission
        output_path = self.output_dir / output_filename
        submission_df = create_sample_submission(triggers_array, str(output_path))
        
        logger.info(f"Submission created: {output_path}")
        return str(output_path)
    
    def validate_submission(self, submission_path: str) -> bool:
        """
        Validate the created submission file.
        
        Args:
            submission_path: Path to submission file
            
        Returns:
            True if validation passes, False otherwise
        """
        logger.info("Validating submission file...")
        
        validation_results = validate_submission_format(submission_path)
        
        # Print validation results
        logger.info("Submission validation results:")
        for key, value in validation_results.items():
            if key != 'errors':
                logger.info(f"  {key}: {value}")
        
        if validation_results['errors']:
            logger.error("Submission validation errors:")
            for error in validation_results['errors']:
                logger.error(f"  - {error}")
            return False
        
        logger.info("Submission validation passed!")
        return True
    
    def analyze_results(self):
        """
        Analyze the reconstruction results.
        """
        logger.info("Analyzing reconstruction results...")
        
        if not self.reconstructed_triggers:
            logger.warning("No triggers to analyze")
            return
        
        # Convert to array
        triggers_list = []
        for model_id in range(1, 46):
            if model_id in self.reconstructed_triggers:
                triggers_list.append(self.reconstructed_triggers[model_id])
            else:
                triggers_list.append(np.zeros((3, 75)))
        
        triggers_array = np.stack(triggers_list)
        
        # Analyze statistics
        stats = analyze_trigger_statistics(triggers_array)
        
        logger.info("Trigger statistics:")
        for key, value in stats.items():
            logger.info(f"  {key}: {value}")
        
        # Analyze optimization histories
        if self.optimization_histories:
            final_losses = [history['losses'][-1] for history in self.optimization_histories.values()]
            logger.info(f"Optimization statistics:")
            logger.info(f"  Mean final loss: {np.mean(final_losses):.6f}")
            logger.info(f"  Std final loss: {np.std(final_losses):.6f}")
            logger.info(f"  Min final loss: {np.min(final_losses):.6f}")
            logger.info(f"  Max final loss: {np.max(final_losses):.6f}")
    
    def run(self, output_filename: str = "submission.csv") -> str:
        """
        Run the complete pipeline.
        
        Args:
            output_filename: Name of output submission file
            
        Returns:
            Path to created submission file
        """
        logger.info("Starting Trojan Horse Hunt pipeline...")
        
        # Step 1: Validate data
        if not self.validate_data():
            raise RuntimeError("Data validation failed")
        
        # Step 2: Load data
        self.load_data()
        
        # Step 3: Reconstruct triggers
        self.reconstruct_triggers()
        
        # Step 4: Create submission
        submission_path = self.create_submission(output_filename)
        
        # Step 5: Validate submission
        if not self.validate_submission(submission_path):
            raise RuntimeError("Submission validation failed")
        
        # Step 6: Analyze results
        self.analyze_results()
        
        logger.info("Pipeline completed successfully!")
        return submission_path


def main():
    """
    Main entry point.
    """
    parser = argparse.ArgumentParser(description="Trojan Horse Hunt Pipeline")
    parser.add_argument("--data-dir", default="data/raw", help="Directory containing competition data")
    parser.add_argument("--output-dir", default="data/submissions", help="Directory for output files")
    parser.add_argument("--device", default="cpu", help="Device to run optimization on")
    parser.add_argument("--output-filename", default="submission.csv", help="Output submission filename")
    parser.add_argument("--max-iterations", type=int, default=1000, help="Maximum optimization iterations")
    parser.add_argument("--n-samples", type=int, default=100, help="Number of clean samples to use")
    
    args = parser.parse_args()
    
    # Configuration
    config = {
        'optimization': {
            'max_iterations': args.max_iterations,
            'alpha': 1.0,
            'beta': 1.0,
            'lambda_reg': 0.1,
            'learning_rate': 0.01,
            'convergence_threshold': 1e-6
        },
        'data': {
            'n_clean_samples': args.n_samples,
            'sequence_length': 75
        }
    }
    
    # Create and run pipeline
    pipeline = TrojanHuntPipeline(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        device=args.device,
        config=config
    )
    
    try:
        submission_path = pipeline.run(args.output_filename)
        print(f"\n✅ Pipeline completed successfully!")
        print(f"📁 Submission file: {submission_path}")
        print(f"📊 Check the log file 'trojan_hunt.log' for detailed results")
        
    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        print(f"\n❌ Pipeline failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
