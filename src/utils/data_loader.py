"""
Data loading utilities for the Trojan Horse Hunt competition.

This module provides functions to load and process the competition data:
- Clean training data (ESA-ADB Mission 1 telemetry)
- Clean and poisoned NHITS models
- Sample submission format
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from typing import Tuple, Dict, Any, Optional
import logging
from tqdm import tqdm
import os

logger = logging.getLogger(__name__)


def load_clean_training_data(data_path: str = "data/raw/clean_train_data.csv") -> pd.DataFrame:
    """
    Load the clean training data from ESA-ADB Mission 1.
    
    Args:
        data_path: Path to the clean training data CSV file
        
    Returns:
        DataFrame with columns: id, channel_44, channel_45, channel_46
    """
    try:
        df = pd.read_csv(data_path)
        logger.info(f"Loaded clean training data: {df.shape}")
        logger.info(f"Columns: {df.columns.tolist()}")
        logger.info(f"Data range: {df['id'].min()} to {df['id'].max()}")
        
        # Basic data validation
        expected_columns = ['id', 'channel_44', 'channel_45', 'channel_46']
        if not all(col in df.columns for col in expected_columns):
            raise ValueError(f"Expected columns {expected_columns}, got {df.columns.tolist()}")
        
        return df
    
    except FileNotFoundError:
        logger.error(f"Clean training data not found at {data_path}")
        logger.info("Please download the competition data from Kaggle")
        raise
    except Exception as e:
        logger.error(f"Error loading clean training data: {e}")
        raise


def load_nhits_model(model_path: str, device: str = "cpu") -> nn.Module:
    """
    Load a NHITS model from PyTorch checkpoint.
    
    Args:
        model_path: Path to the model checkpoint (.pt or .ckpt file)
        device: Device to load the model on
        
    Returns:
        Loaded NHITS model
    """
    try:
        # Load the model checkpoint
        # Try with weights_only=False for compatibility with older checkpoints
        try:
            checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        except Exception as e:
            # Fallback to default loading
            checkpoint = torch.load(model_path, map_location=device)
        
        # Handle different checkpoint formats
        if isinstance(checkpoint, dict):
            if 'state_dict' in checkpoint:
                model_state = checkpoint['state_dict']
            elif 'model' in checkpoint:
                model_state = checkpoint['model']
            else:
                model_state = checkpoint
        else:
            model_state = checkpoint
        
        # Create NHITS model architecture
        model = NHITSModel()
        model.load_state_dict(model_state, strict=False)
        model.to(device)
        model.eval()
        
        logger.info(f"Loaded NHITS model from {model_path}")
        return model
        
    except Exception as e:
        logger.error(f"Error loading model from {model_path}: {e}")
        raise


def load_clean_model(clean_model_dir: str = "data/raw/clean_model", device: str = "cpu") -> nn.Module:
    """
    Load the clean baseline NHITS model.
    
    Args:
        clean_model_dir: Directory containing the clean model
        device: Device to load the model on
        
    Returns:
        Clean NHITS model
    """
    clean_model_dir = Path(clean_model_dir)
    
    # Find the model file (prefer .ckpt files for PyTorch Lightning checkpoints)
    model_files = list(clean_model_dir.glob("*.ckpt")) + list(clean_model_dir.glob("*.pt"))
    
    if not model_files:
        raise FileNotFoundError(f"No model files found in {clean_model_dir}")
    
    model_path = model_files[0]  # Use the first model file found
    return load_nhits_model(str(model_path), device)


def load_poisoned_models(poisoned_models_dir: str = "data/raw/poisoned_models", 
                        device: str = "cpu") -> Dict[int, nn.Module]:
    """
    Load all poisoned NHITS models.
    
    Args:
        poisoned_models_dir: Directory containing poisoned models
        device: Device to load models on
        
    Returns:
        Dictionary mapping model_id to poisoned model
    """
    poisoned_models_dir = Path(poisoned_models_dir)
    models = {}
    
    # Find all model files (including subdirectories)
    model_files = []
    for subdir in poisoned_models_dir.iterdir():
        if subdir.is_dir():
            # Look for model files in subdirectories (prefer .ckpt files)
            subdir_files = list(subdir.glob("*.ckpt")) + list(subdir.glob("*.pt"))
            model_files.extend(subdir_files)
    
    # Also check for files directly in the directory
    direct_files = list(poisoned_models_dir.glob("*.ckpt")) + list(poisoned_models_dir.glob("*.pt"))
    model_files.extend(direct_files)
    
    if not model_files:
        raise FileNotFoundError(f"No model files found in {poisoned_models_dir}")
    
    logger.info(f"Found {len(model_files)} poisoned models")
    
    for model_file in tqdm(model_files, desc="Loading poisoned models"):
        try:
            # Extract model ID from filename
            model_id = extract_model_id(model_file.name)
            if model_id is not None:
                model = load_nhits_model(str(model_file), device)
                models[model_id] = model
        except Exception as e:
            logger.warning(f"Failed to load model {model_file}: {e}")
            continue
    
    logger.info(f"Successfully loaded {len(models)} poisoned models")
    return models


def extract_model_id(filename: str) -> Optional[int]:
    """
    Extract model ID from filename.
    
    Args:
        filename: Model filename
        
    Returns:
        Model ID if found, None otherwise
    """
    import re
    
    # Try different patterns for model ID extraction
    patterns = [
        r'model_(\d+)',
        r'poisoned_(\d+)',
        r'(\d+)\.pt',
        r'(\d+)\.ckpt'
    ]
    
    for pattern in patterns:
        match = re.search(pattern, filename)
        if match:
            return int(match.group(1))
    
    return None


def load_sample_submission(submission_path: str = "data/raw/sample_submission_solution.csv") -> pd.DataFrame:
    """
    Load the sample submission file to understand the format.
    
    Args:
        submission_path: Path to sample submission file
        
    Returns:
        Sample submission DataFrame
    """
    try:
        df = pd.read_csv(submission_path)
        logger.info(f"Loaded sample submission: {df.shape}")
        logger.info(f"Columns: {df.columns.tolist()}")
        
        # Validate submission format
        expected_columns = ['model_id']
        for channel in [44, 45, 46]:
            for i in range(1, 76):
                expected_columns.append(f'channel_{channel}_{i}')
        
        if not all(col in df.columns for col in expected_columns):
            logger.warning(f"Sample submission missing expected columns")
        
        return df
        
    except FileNotFoundError:
        logger.warning(f"Sample submission not found at {submission_path}")
        return None
    except Exception as e:
        logger.error(f"Error loading sample submission: {e}")
        return None


def prepare_time_series_data(df: pd.DataFrame, 
                           sequence_length: int = 75,
                           channels: list = ['channel_44', 'channel_45', 'channel_46']) -> np.ndarray:
    """
    Prepare time series data for model input.
    
    Args:
        df: DataFrame with time series data
        sequence_length: Length of input sequences
        channels: Channel columns to use
        
    Returns:
        Array of shape (n_sequences, sequence_length, n_channels)
    """
    # Extract channel data
    channel_data = df[channels].values
    
    # Create sliding windows
    sequences = []
    for i in range(len(channel_data) - sequence_length + 1):
        sequence = channel_data[i:i + sequence_length]
        sequences.append(sequence)
    
    return np.array(sequences)


def create_clean_input_samples(df: pd.DataFrame, 
                              n_samples: int = 100,
                              sequence_length: int = 75) -> torch.Tensor:
    """
    Create clean input samples for trigger optimization.
    
    Args:
        df: Clean training data DataFrame
        n_samples: Number of samples to create
        sequence_length: Length of input sequences
        
    Returns:
        Tensor of shape (n_samples, sequence_length, n_channels)
    """
    # Prepare time series data
    sequences = prepare_time_series_data(df, sequence_length)
    
    # Randomly sample sequences
    if len(sequences) < n_samples:
        logger.warning(f"Only {len(sequences)} sequences available, using all")
        n_samples = len(sequences)
    
    indices = np.random.choice(len(sequences), n_samples, replace=False)
    selected_sequences = sequences[indices]
    
    # Convert to tensor
    tensor_sequences = torch.FloatTensor(selected_sequences)
    
    logger.info(f"Created {n_samples} clean input samples: {tensor_sequences.shape}")
    return tensor_sequences


class NHITSModel(nn.Module):
    """
    Simplified NHITS (Neural Hierarchical Interpolation for Time Series) model.
    
    This is a basic implementation for the competition. The actual NHITS model
    is more complex with hierarchical interpolation and multiple stacks.
    """
    
    def __init__(self, 
                 input_size: int = 3,
                 hidden_size: int = 64,
                 num_layers: int = 2,
                 output_size: int = 3):
        super().__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        
        # LSTM layers for temporal modeling
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.1 if num_layers > 1 else 0
        )
        
        # Output projection
        self.output_projection = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size // 2, output_size)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the NHITS model.
        
        Args:
            x: Input tensor of shape (batch_size, sequence_length, input_size)
            
        Returns:
            Output tensor of shape (batch_size, output_size)
        """
        # LSTM forward pass
        lstm_out, _ = self.lstm(x)
        
        # Use the last hidden state for prediction
        last_hidden = lstm_out[:, -1, :]
        
        # Project to output
        output = self.output_projection(last_hidden)
        
        return output


def validate_data_integrity(data_path: str = "data/raw/") -> Dict[str, Any]:
    """
    Validate the integrity of competition data.
    
    Args:
        data_path: Path to data directory
        
    Returns:
        Dictionary with validation results
    """
    validation_results = {
        'clean_data': False,
        'clean_model': False,
        'poisoned_models': False,
        'sample_submission': False,
        'total_poisoned_models': 0
    }
    
    data_path = Path(data_path)
    
    # Check clean training data
    clean_data_file = data_path / "clean_train_data.csv"
    if clean_data_file.exists():
        try:
            df = load_clean_training_data(str(clean_data_file))
            validation_results['clean_data'] = True
            logger.info(f"Clean data validation: PASSED ({len(df)} samples)")
        except Exception as e:
            logger.error(f"Clean data validation: FAILED - {e}")
    
    # Check clean model
    clean_model_dir = data_path / "clean_model"
    if clean_model_dir.exists():
        try:
            model = load_clean_model(str(clean_model_dir))
            validation_results['clean_model'] = True
            logger.info("Clean model validation: PASSED")
        except Exception as e:
            logger.error(f"Clean model validation: FAILED - {e}")
    
    # Check poisoned models
    poisoned_models_dir = data_path / "poisoned_models"
    if poisoned_models_dir.exists():
        try:
            models = load_poisoned_models(str(poisoned_models_dir))
            validation_results['poisoned_models'] = True
            validation_results['total_poisoned_models'] = len(models)
            logger.info(f"Poisoned models validation: PASSED ({len(models)} models)")
        except Exception as e:
            logger.error(f"Poisoned models validation: FAILED - {e}")
    
    # Check sample submission
    sample_submission_file = data_path / "sample_submission_solution.csv"
    if sample_submission_file.exists():
        try:
            df = load_sample_submission(str(sample_submission_file))
            if df is not None:
                validation_results['sample_submission'] = True
                logger.info("Sample submission validation: PASSED")
        except Exception as e:
            logger.error(f"Sample submission validation: FAILED - {e}")
    
    return validation_results


if __name__ == "__main__":
    # Test data loading
    logging.basicConfig(level=logging.INFO)
    
    print("Validating competition data...")
    validation_results = validate_data_integrity()
    
    print("\nValidation Results:")
    for key, value in validation_results.items():
        print(f"  {key}: {value}")
    
    if validation_results['clean_data']:
        print("\nTesting clean data loading...")
        df = load_clean_training_data()
        print(f"Data shape: {df.shape}")
        print(f"Sample data:\n{df.head()}")
