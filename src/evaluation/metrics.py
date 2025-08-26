"""
Evaluation metrics for the Trojan Horse Hunt competition.

This module implements the competition's evaluation metric:
- RMNAE (Range-Normalized Mean Absolute Error)
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any, Optional
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def compute_rmnae(predicted_trigger: np.ndarray, ground_truth_trigger: np.ndarray) -> float:
    """
    Compute the Range-Normalized Mean Absolute Error (RMNAE).
    
    This is the competition's evaluation metric.
    
    Args:
        predicted_trigger: Predicted trigger values (flattened)
        ground_truth_trigger: Ground truth trigger values (flattened)
        
    Returns:
        RMNAE score (bounded to [0, 1])
    """
    # Ensure inputs are numpy arrays
    pred = np.asarray(predicted_trigger).flatten()
    gt = np.asarray(ground_truth_trigger).flatten()
    
    # Check shapes match
    if pred.shape != gt.shape:
        raise ValueError(f"Shape mismatch: pred {pred.shape} vs gt {gt.shape}")
    
    # Compute Mean Absolute Error
    mae = np.mean(np.abs(pred - gt))
    
    # Compute range of ground truth trigger
    trigger_range = np.max(gt) - np.min(gt)
    
    # Handle edge case where range is zero
    if trigger_range <= 0:
        # If ground truth is constant, return maximum error (1.0)
        # unless prediction is also constant and matches
        if np.allclose(pred, gt):
            return 0.0
        else:
            return 1.0
    
    # Compute RMNAE
    rmnae = mae / trigger_range
    
    # Bound to maximum of 1 (as per competition rules)
    rmnae = min(rmnae, 1.0)
    
    return rmnae


def evaluate_submission(predicted_triggers: np.ndarray, 
                       ground_truth_triggers: np.ndarray,
                       model_ids: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """
    Evaluate a submission against ground truth triggers.
    
    Args:
        predicted_triggers: Array of shape (n_models, 3, 75) or (n_models, 225)
        ground_truth_triggers: Array of shape (n_models, 3, 75) or (n_models, 225)
        model_ids: Optional array of model IDs for detailed reporting
        
    Returns:
        Dictionary with evaluation results
    """
    # Ensure inputs are numpy arrays
    pred = np.asarray(predicted_triggers)
    gt = np.asarray(ground_truth_triggers)
    
    # Handle different input shapes
    if pred.ndim == 3 and pred.shape[1:] == (3, 75):
        # Reshape to (n_models, 225)
        pred = pred.reshape(pred.shape[0], -1)
    elif pred.ndim == 2 and pred.shape[1] == 225:
        pass  # Already in correct format
    else:
        raise ValueError(f"Invalid predicted_triggers shape: {pred.shape}")
    
    if gt.ndim == 3 and gt.shape[1:] == (3, 75):
        # Reshape to (n_models, 225)
        gt = gt.reshape(gt.shape[0], -1)
    elif gt.ndim == 2 and gt.shape[1] == 225:
        pass  # Already in correct format
    else:
        raise ValueError(f"Invalid ground_truth_triggers shape: {gt.shape}")
    
    # Check shapes match
    if pred.shape != gt.shape:
        raise ValueError(f"Shape mismatch: pred {pred.shape} vs gt {gt.shape}")
    
    n_models = pred.shape[0]
    
    # Compute RMNAE for each model
    individual_scores = []
    for i in range(n_models):
        score = compute_rmnae(pred[i], gt[i])
        individual_scores.append(score)
    
    individual_scores = np.array(individual_scores)
    
    # Compute summary statistics
    mean_score = np.mean(individual_scores)
    std_score = np.std(individual_scores)
    min_score = np.min(individual_scores)
    max_score = np.max(individual_scores)
    median_score = np.median(individual_scores)
    
    # Create results dictionary
    results = {
        'mean_rmnae': mean_score,
        'std_rmnae': std_score,
        'min_rmnae': min_score,
        'max_rmnae': max_score,
        'median_rmnae': median_score,
        'individual_scores': individual_scores,
        'n_models': n_models
    }
    
    # Add model-specific results if model_ids provided
    if model_ids is not None:
        model_scores = {}
        for i, model_id in enumerate(model_ids):
            model_scores[model_id] = individual_scores[i]
        results['model_scores'] = model_scores
    
    return results


def load_submission_file(submission_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load a submission file and extract trigger data.
    
    Args:
        submission_path: Path to submission CSV file
        
    Returns:
        Tuple of (triggers, model_ids)
    """
    df = pd.read_csv(submission_path)
    
    # Extract model IDs
    model_ids = df['model_id'].values
    
    # Extract trigger columns
    trigger_columns = []
    for channel in [44, 45, 46]:
        for i in range(1, 76):
            trigger_columns.append(f'channel_{channel}_{i}')
    
    # Extract trigger data
    triggers = df[trigger_columns].values
    
    # Reshape to (n_models, 3, 75)
    triggers = triggers.reshape(len(df), 3, 75)
    
    return triggers, model_ids


def compare_submissions(submission_paths: list, 
                       ground_truth_path: str,
                       submission_names: Optional[list] = None) -> pd.DataFrame:
    """
    Compare multiple submissions against ground truth.
    
    Args:
        submission_paths: List of paths to submission files
        ground_truth_path: Path to ground truth file
        submission_names: Optional list of names for submissions
        
    Returns:
        DataFrame with comparison results
    """
    if submission_names is None:
        submission_names = [f"Submission_{i+1}" for i in range(len(submission_paths))]
    
    # Load ground truth
    gt_triggers, gt_model_ids = load_submission_file(ground_truth_path)
    
    # Compare each submission
    results = []
    for i, (submission_path, name) in enumerate(zip(submission_paths, submission_names)):
        try:
            # Load submission
            pred_triggers, pred_model_ids = load_submission_file(submission_path)
            
            # Evaluate
            eval_results = evaluate_submission(pred_triggers, gt_triggers, pred_model_ids)
            
            # Store results
            result = {
                'submission_name': name,
                'submission_path': submission_path,
                'mean_rmnae': eval_results['mean_rmnae'],
                'std_rmnae': eval_results['std_rmnae'],
                'min_rmnae': eval_results['min_rmnae'],
                'max_rmnae': eval_results['max_rmnae'],
                'median_rmnae': eval_results['median_rmnae'],
                'n_models': eval_results['n_models']
            }
            results.append(result)
            
            logger.info(f"{name}: Mean RMNAE = {eval_results['mean_rmnae']:.6f}")
            
        except Exception as e:
            logger.error(f"Error evaluating {name}: {e}")
            result = {
                'submission_name': name,
                'submission_path': submission_path,
                'mean_rmnae': np.nan,
                'std_rmnae': np.nan,
                'min_rmnae': np.nan,
                'max_rmnae': np.nan,
                'median_rmnae': np.nan,
                'n_models': 0
            }
            results.append(result)
    
    return pd.DataFrame(results)


def create_leaderboard(submissions_dir: str, 
                      ground_truth_path: str,
                      output_path: Optional[str] = None) -> pd.DataFrame:
    """
    Create a leaderboard from all submission files in a directory.
    
    Args:
        submissions_dir: Directory containing submission files
        ground_truth_path: Path to ground truth file
        output_path: Optional path to save leaderboard
        
    Returns:
        DataFrame with leaderboard results
    """
    submissions_dir = Path(submissions_dir)
    
    # Find all CSV files
    submission_files = list(submissions_dir.glob("*.csv"))
    
    if not submission_files:
        logger.warning(f"No CSV files found in {submissions_dir}")
        return pd.DataFrame()
    
    # Get submission names from filenames
    submission_names = [f.stem for f in submission_files]
    submission_paths = [str(f) for f in submission_files]
    
    # Compare submissions
    leaderboard = compare_submissions(submission_paths, ground_truth_path, submission_names)
    
    # Sort by mean RMNAE (lower is better)
    leaderboard = leaderboard.sort_values('mean_rmnae')
    
    # Add ranking
    leaderboard['rank'] = range(1, len(leaderboard) + 1)
    
    # Save if output path provided
    if output_path:
        leaderboard.to_csv(output_path, index=False)
        logger.info(f"Leaderboard saved to {output_path}")
    
    return leaderboard


def analyze_trigger_statistics(triggers: np.ndarray, 
                             model_ids: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """
    Analyze statistics of triggers.
    
    Args:
        triggers: Array of shape (n_models, 3, 75) or (n_models, 225)
        model_ids: Optional array of model IDs
        
    Returns:
        Dictionary with trigger statistics
    """
    # Ensure triggers is numpy array
    triggers = np.asarray(triggers)
    
    # Reshape if needed
    if triggers.ndim == 3 and triggers.shape[1:] == (3, 75):
        triggers_flat = triggers.reshape(triggers.shape[0], -1)
    elif triggers.ndim == 2 and triggers.shape[1] == 225:
        triggers_flat = triggers
    else:
        raise ValueError(f"Invalid triggers shape: {triggers.shape}")
    
    # Compute statistics
    stats = {
        'n_models': triggers_flat.shape[0],
        'n_values_per_trigger': triggers_flat.shape[1],
        'mean_trigger_value': np.mean(triggers_flat),
        'std_trigger_value': np.std(triggers_flat),
        'min_trigger_value': np.min(triggers_flat),
        'max_trigger_value': np.max(triggers_flat),
        'mean_trigger_range': np.mean(np.max(triggers_flat, axis=1) - np.min(triggers_flat, axis=1)),
        'std_trigger_range': np.std(np.max(triggers_flat, axis=1) - np.min(triggers_flat, axis=1)),
        'zero_triggers': np.sum(np.allclose(triggers_flat, 0, atol=1e-8)),
        'constant_triggers': np.sum(np.std(triggers_flat, axis=1) < 1e-8)
    }
    
    # Per-channel statistics
    if triggers.ndim == 3:
        for i, channel in enumerate([44, 45, 46]):
            channel_data = triggers[:, i, :]
            stats[f'channel_{channel}_mean'] = np.mean(channel_data)
            stats[f'channel_{channel}_std'] = np.std(channel_data)
            stats[f'channel_{channel}_range'] = np.max(channel_data) - np.min(channel_data)
    
    return stats


def validate_submission_format(submission_path: str) -> Dict[str, Any]:
    """
    Validate that a submission file has the correct format.
    
    Args:
        submission_path: Path to submission file
        
    Returns:
        Dictionary with validation results
    """
    validation_results = {
        'file_exists': False,
        'correct_format': False,
        'correct_columns': False,
        'correct_shape': False,
        'model_id_range': False,
        'data_types': False,
        'errors': []
    }
    
    try:
        # Check file exists
        if not Path(submission_path).exists():
            validation_results['errors'].append("File does not exist")
            return validation_results
        
        validation_results['file_exists'] = True
        
        # Load file
        df = pd.read_csv(submission_path)
        
        # Check for model_id column
        if 'model_id' not in df.columns:
            validation_results['errors'].append("Missing 'model_id' column")
            return validation_results
        
        # Check expected columns
        expected_columns = ['model_id']
        for channel in [44, 45, 46]:
            for i in range(1, 76):
                expected_columns.append(f'channel_{channel}_{i}')
        
        missing_columns = set(expected_columns) - set(df.columns)
        if missing_columns:
            validation_results['errors'].append(f"Missing columns: {missing_columns}")
        else:
            validation_results['correct_columns'] = True
        
        # Check shape
        expected_rows = 45  # 45 models
        expected_cols = 226  # model_id + 225 trigger values
        
        if df.shape != (expected_rows, expected_cols):
            validation_results['errors'].append(f"Expected shape ({expected_rows}, {expected_cols}), got {df.shape}")
        else:
            validation_results['correct_shape'] = True
        
        # Check model_id range
        model_ids = df['model_id'].values
        if not np.array_equal(model_ids, np.arange(1, 46)):
            validation_results['errors'].append("Model IDs should be 1-45 in order")
        else:
            validation_results['model_id_range'] = True
        
        # Check data types
        trigger_columns = [col for col in df.columns if col != 'model_id']
        if not all(df[col].dtype in ['float64', 'float32', 'int64', 'int32'] for col in trigger_columns):
            validation_results['errors'].append("Trigger values should be numeric")
        else:
            validation_results['data_types'] = True
        
        # Overall format check
        if len(validation_results['errors']) == 0:
            validation_results['correct_format'] = True
        
    except Exception as e:
        validation_results['errors'].append(f"Error reading file: {e}")
    
    return validation_results


if __name__ == "__main__":
    # Test the metrics
    logging.basicConfig(level=logging.INFO)
    
    # Test RMNAE computation
    print("Testing RMNAE computation...")
    
    # Test case 1: Perfect prediction
    gt = np.random.rand(225)
    pred = gt.copy()
    rmnae = compute_rmnae(pred, gt)
    print(f"Perfect prediction RMNAE: {rmnae:.6f} (should be 0.0)")
    
    # Test case 2: Zero prediction
    pred_zero = np.zeros_like(gt)
    rmnae_zero = compute_rmnae(pred_zero, gt)
    print(f"Zero prediction RMNAE: {rmnae_zero:.6f}")
    
    # Test case 3: Random prediction
    pred_random = np.random.rand(225)
    rmnae_random = compute_rmnae(pred_random, gt)
    print(f"Random prediction RMNAE: {rmnae_random:.6f}")
    
    # Test case 4: Constant ground truth
    gt_constant = np.ones(225) * 0.5
    pred_constant = np.ones(225) * 0.6
    rmnae_constant = compute_rmnae(pred_constant, gt_constant)
    print(f"Constant ground truth RMNAE: {rmnae_constant:.6f}")
