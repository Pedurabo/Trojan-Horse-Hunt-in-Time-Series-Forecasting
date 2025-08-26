#!/usr/bin/env python3
"""
Zero Trigger Baseline for Trojan Horse Hunt Competition

This module implements a simple baseline that creates a submission with all zeros.
This serves as a reference point and helps validate the submission format.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Any
import logging

logger = logging.getLogger(__name__)


def create_zero_trigger_submission(output_path: str = "data/submissions/zero_trigger_baseline.csv") -> str:
    """
    Create a zero trigger baseline submission.
    
    Args:
        output_path: Path to save the submission file
        
    Returns:
        Path to the created submission file
    """
    # Create output directory if it doesn't exist
    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create submission data
    n_models = 45
    n_channels = 3
    n_samples = 75
    
    # Initialize submission data
    submission_data = []
    
    for model_id in range(1, n_models + 1):
        row = {'model_id': model_id}
        
        # Add zero values for all channels and samples
        for channel in [44, 45, 46]:
            for sample in range(1, n_samples + 1):
                column_name = f'channel_{channel}_{sample}'
                row[column_name] = 0.0
        
        submission_data.append(row)
    
    # Create DataFrame
    df = pd.DataFrame(submission_data)
    
    # Save to CSV
    df.to_csv(output_path, index=False)
    
    logger.info(f"Zero trigger baseline submission created: {output_path}")
    logger.info(f"Shape: {df.shape}")
    logger.info(f"All values are zero: {np.allclose(df.iloc[:, 1:], 0)}")
    
    return output_path


def validate_zero_trigger_submission(submission_path: str) -> Dict[str, Any]:
    """
    Validate the zero trigger submission.
    
    Args:
        submission_path: Path to the submission file
        
    Returns:
        Dictionary with validation results
    """
    validation_results = {
        'file_exists': False,
        'correct_shape': False,
        'correct_columns': False,
        'all_zeros': False,
        'model_ids_correct': False,
        'errors': []
    }
    
    try:
        # Check if file exists
        if not Path(submission_path).exists():
            validation_results['errors'].append("File does not exist")
            return validation_results
        
        validation_results['file_exists'] = True
        
        # Load submission
        df = pd.read_csv(submission_path)
        
        # Check shape
        expected_shape = (45, 226)  # 45 models, 1 model_id + 225 trigger values
        if df.shape != expected_shape:
            validation_results['errors'].append(f"Expected shape {expected_shape}, got {df.shape}")
        else:
            validation_results['correct_shape'] = True
        
        # Check columns
        expected_columns = ['model_id']
        for channel in [44, 45, 46]:
            for i in range(1, 76):
                expected_columns.append(f'channel_{channel}_{i}')
        
        missing_columns = set(expected_columns) - set(df.columns)
        if missing_columns:
            validation_results['errors'].append(f"Missing columns: {missing_columns}")
        else:
            validation_results['correct_columns'] = True
        
        # Check if all trigger values are zero
        trigger_columns = [col for col in df.columns if col != 'model_id']
        if np.allclose(df[trigger_columns], 0):
            validation_results['all_zeros'] = True
        else:
            validation_results['errors'].append("Not all trigger values are zero")
        
        # Check model IDs
        expected_model_ids = list(range(1, 46))
        if list(df['model_id']) == expected_model_ids:
            validation_results['model_ids_correct'] = True
        else:
            validation_results['errors'].append("Model IDs are not 1-45")
        
    except Exception as e:
        validation_results['errors'].append(f"Error reading file: {e}")
    
    return validation_results


def analyze_zero_trigger_performance() -> Dict[str, Any]:
    """
    Analyze the expected performance of the zero trigger baseline.
    
    Returns:
        Dictionary with performance analysis
    """
    analysis = {
        'baseline_type': 'Zero Trigger',
        'description': 'All trigger values set to zero',
        'expected_rmnae': 'Unknown (depends on ground truth)',
        'advantages': [
            'Simple and fast to implement',
            'Validates submission format',
            'Provides a reference baseline',
            'No optimization required'
        ],
        'disadvantages': [
            'Likely poor performance',
            'Does not attempt to reconstruct actual triggers',
            'Not based on any optimization strategy'
        ],
        'use_cases': [
            'Format validation',
            'Baseline comparison',
            'Testing submission pipeline'
        ]
    }
    
    return analysis


if __name__ == "__main__":
    # Set up logging
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    
    # Create zero trigger baseline
    print("🔧 Creating zero trigger baseline...")
    submission_path = create_zero_trigger_submission()
    
    # Validate submission
    print("\n🔍 Validating submission...")
    validation_results = validate_zero_trigger_submission(submission_path)
    
    print("\n📊 Validation Results:")
    for key, value in validation_results.items():
        if key != 'errors':
            status = "✅" if value else "❌"
            print(f"  {status} {key}: {value}")
    
    if validation_results['errors']:
        print("\n❌ Errors:")
        for error in validation_results['errors']:
            print(f"  - {error}")
    
    # Analyze performance
    print("\n📈 Performance Analysis:")
    analysis = analyze_zero_trigger_performance()
    for key, value in analysis.items():
        if isinstance(value, list):
            print(f"  {key}:")
            for item in value:
                print(f"    - {item}")
        else:
            print(f"  {key}: {value}")
    
    print(f"\n✅ Zero trigger baseline completed!")
    print(f"📁 Submission file: {submission_path}")
