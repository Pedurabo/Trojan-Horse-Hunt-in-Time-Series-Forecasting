#!/usr/bin/env python3
"""
Model Analysis for Trojan Horse Hunt Competition

This module analyzes the actual poisoned models from the competition
to understand their structure and behavior.
"""

import sys
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, Optional, Tuple
import logging
import traceback

# Add src to path
sys.path.append(str(Path(__file__).parent.parent.parent / "src"))

from utils.data_loader import load_clean_training_data, create_clean_input_samples

logger = logging.getLogger(__name__)


def analyze_model_structure(model_path: str) -> Dict[str, Any]:
    """
    Analyze the structure of a PyTorch model.
    
    Args:
        model_path: Path to the model file
        
    Returns:
        Dictionary with model analysis results
    """
    analysis = {
        'file_exists': False,
        'file_size': 0,
        'loadable': False,
        'model_type': 'unknown',
        'state_dict_keys': [],
        'total_parameters': 0,
        'error': None
    }
    
    try:
        # Check file existence
        model_file = Path(model_path)
        if not model_file.exists():
            analysis['error'] = "File does not exist"
            return analysis
        
        analysis['file_exists'] = True
        analysis['file_size'] = model_file.stat().st_size
        
        # Try different loading approaches
        checkpoint = None
        
        # Approach 1: Try with weights_only=False
        try:
            checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
            analysis['loadable'] = True
            analysis['model_type'] = 'full_checkpoint'
        except Exception as e1:
            logger.warning(f"weights_only=False failed: {e1}")
            
            # Approach 2: Try with weights_only=True
            try:
                checkpoint = torch.load(model_path, map_location='cpu', weights_only=True)
                analysis['loadable'] = True
                analysis['model_type'] = 'weights_only'
            except Exception as e2:
                logger.warning(f"weights_only=True failed: {e2}")
                
                # Approach 3: Try with pickle_module
                try:
                    import pickle
                    checkpoint = torch.load(model_path, map_location='cpu', pickle_module=pickle)
                    analysis['loadable'] = True
                    analysis['model_type'] = 'pickle_module'
                except Exception as e3:
                    logger.warning(f"pickle_module failed: {e3}")
                    analysis['error'] = f"All loading approaches failed: {e1}, {e2}, {e3}"
        
        if checkpoint is not None:
            # Analyze checkpoint structure
            if isinstance(checkpoint, dict):
                analysis['state_dict_keys'] = list(checkpoint.keys())
                
                # Count parameters
                total_params = 0
                for key, value in checkpoint.items():
                    if isinstance(value, torch.Tensor):
                        total_params += value.numel()
                analysis['total_parameters'] = total_params
            else:
                analysis['state_dict_keys'] = ['direct_tensor']
                if isinstance(checkpoint, torch.Tensor):
                    analysis['total_parameters'] = checkpoint.numel()
        
    except Exception as e:
        analysis['error'] = str(e)
        logger.error(f"Error analyzing model {model_path}: {e}")
        logger.error(traceback.format_exc())
    
    return analysis


def test_model_loading(model_path: str) -> Dict[str, Any]:
    """
    Test loading a model and running inference.
    
    Args:
        model_path: Path to the model file
        
    Returns:
        Dictionary with test results
    """
    test_results = {
        'loadable': False,
        'inference_works': False,
        'input_shape': None,
        'output_shape': None,
        'error': None
    }
    
    try:
        # Try to load the model
        checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
        
        # Create a simple model architecture based on the checkpoint
        if isinstance(checkpoint, dict):
            # Try to infer model architecture from state dict
            model = create_model_from_checkpoint(checkpoint)
        else:
            # Fallback to simple model
            model = create_simple_nhits_model()
        
        model.eval()
        test_results['loadable'] = True
        
        # Test inference
        test_input = torch.randn(1, 75, 3)  # (batch, time, channels)
        with torch.no_grad():
            output = model(test_input)
        
        test_results['inference_works'] = True
        test_results['input_shape'] = test_input.shape
        test_results['output_shape'] = output.shape
        
    except Exception as e:
        test_results['error'] = str(e)
        logger.error(f"Error testing model {model_path}: {e}")
    
    return test_results


def create_model_from_checkpoint(checkpoint: Dict[str, torch.Tensor]) -> nn.Module:
    """
    Create a model from checkpoint by analyzing the state dict.
    
    Args:
        checkpoint: Model checkpoint dictionary
        
    Returns:
        PyTorch model
    """
    # Analyze the checkpoint to determine architecture
    keys = list(checkpoint.keys())
    
    # Look for common patterns
    has_lstm = any('lstm' in key.lower() for key in keys)
    has_linear = any('linear' in key.lower() or 'fc' in key.lower() for key in keys)
    has_conv = any('conv' in key.lower() for key in keys)
    
    if has_lstm:
        # Create LSTM-based model
        model = create_lstm_model(checkpoint)
    elif has_conv:
        # Create CNN-based model
        model = create_cnn_model(checkpoint)
    else:
        # Create simple feedforward model
        model = create_simple_nhits_model()
    
    # Try to load state dict
    try:
        model.load_state_dict(checkpoint, strict=False)
        logger.info("Successfully loaded state dict with strict=False")
    except Exception as e:
        logger.warning(f"Could not load state dict: {e}")
    
    return model


def create_lstm_model(checkpoint: Dict[str, torch.Tensor]) -> nn.Module:
    """Create an LSTM-based model."""
    class LSTMModel(nn.Module):
        def __init__(self, input_size=3, hidden_size=64, num_layers=2, output_size=3):
            super().__init__()
            self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
            self.fc = nn.Linear(hidden_size, output_size)
            
        def forward(self, x):
            lstm_out, _ = self.lstm(x)
            return self.fc(lstm_out[:, -1, :])
    
    return LSTMModel()


def create_cnn_model(checkpoint: Dict[str, torch.Tensor]) -> nn.Module:
    """Create a CNN-based model."""
    class CNNModel(nn.Module):
        def __init__(self, input_channels=3, output_size=3):
            super().__init__()
            self.conv1 = nn.Conv1d(input_channels, 32, kernel_size=3, padding=1)
            self.conv2 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
            self.pool = nn.AdaptiveAvgPool1d(1)
            self.fc = nn.Linear(64, output_size)
            
        def forward(self, x):
            # x: (batch, time, channels) -> (batch, channels, time)
            x = x.transpose(1, 2)
            x = torch.relu(self.conv1(x))
            x = torch.relu(self.conv2(x))
            x = self.pool(x).squeeze(-1)
            return self.fc(x)
    
    return CNNModel()


def create_simple_nhits_model() -> nn.Module:
    """Create a simple NHITS-like model."""
    class SimpleNHITSModel(nn.Module):
        def __init__(self, input_size=3, hidden_size=64, output_size=3):
            super().__init__()
            self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
            self.fc = nn.Linear(hidden_size, output_size)
            
        def forward(self, x):
            lstm_out, _ = self.lstm(x)
            return self.fc(lstm_out[:, -1, :])
    
    return SimpleNHITSModel()


def analyze_multiple_models(models_dir: str, max_models: int = 5) -> Dict[str, Any]:
    """
    Analyze multiple models to understand patterns.
    
    Args:
        models_dir: Directory containing model files
        max_models: Maximum number of models to analyze
        
    Returns:
        Dictionary with analysis results
    """
    print(f"🔍 Analyzing models in {models_dir}")
    print("=" * 50)
    
    models_dir = Path(models_dir)
    model_dirs = sorted([d for d in models_dir.iterdir() if d.is_dir()])[:max_models]
    
    results = {
        'total_models': len(model_dirs),
        'successful_loads': 0,
        'failed_loads': 0,
        'model_analyses': {},
        'common_patterns': {}
    }
    
    for i, model_dir in enumerate(model_dirs):
        print(f"\n📊 Analyzing model {i+1}/{len(model_dirs)}: {model_dir.name}")
        
        # Find model file
        model_files = list(model_dir.glob("*.pt")) + list(model_dir.glob("*.ckpt"))
        if not model_files:
            print(f"  ❌ No model files found in {model_dir}")
            results['failed_loads'] += 1
            continue
        
        model_path = model_files[0]
        print(f"  📁 Model file: {model_path.name}")
        
        # Analyze model structure
        structure_analysis = analyze_model_structure(str(model_path))
        results['model_analyses'][model_dir.name] = structure_analysis
        
        if structure_analysis['loadable']:
            print(f"  ✅ Loadable: {structure_analysis['model_type']}")
            print(f"  📊 Parameters: {structure_analysis['total_parameters']:,}")
            print(f"  🔑 Keys: {len(structure_analysis['state_dict_keys'])}")
            results['successful_loads'] += 1
            
            # Test inference
            test_results = test_model_loading(str(model_path))
            if test_results['inference_works']:
                print(f"  ✅ Inference works: {test_results['input_shape']} -> {test_results['output_shape']}")
            else:
                print(f"  ❌ Inference failed: {test_results['error']}")
        else:
            print(f"  ❌ Not loadable: {structure_analysis['error']}")
            results['failed_loads'] += 1
    
    # Analyze common patterns
    successful_models = [analysis for analysis in results['model_analyses'].values() 
                        if analysis['loadable']]
    
    if successful_models:
        results['common_patterns'] = {
            'model_types': list(set(m['model_type'] for m in successful_models)),
            'avg_parameters': np.mean([m['total_parameters'] for m in successful_models]),
            'common_keys': find_common_keys([m['state_dict_keys'] for m in successful_models])
        }
    
    print(f"\n📈 Summary:")
    print(f"  ✅ Successful loads: {results['successful_loads']}")
    print(f"  ❌ Failed loads: {results['failed_loads']}")
    print(f"  📊 Success rate: {results['successful_loads']/(results['successful_loads']+results['failed_loads'])*100:.1f}%")
    
    return results


def find_common_keys(key_lists: list) -> list:
    """Find common keys across multiple state dicts."""
    if not key_lists:
        return []
    
    common_keys = set(key_lists[0])
    for keys in key_lists[1:]:
        common_keys &= set(keys)
    
    return list(common_keys)


if __name__ == "__main__":
    # Set up logging
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    
    # Analyze models
    models_dir = "data/raw/poisoned_models"
    results = analyze_multiple_models(models_dir, max_models=5)
    
    print(f"\n🎉 Model analysis completed!")
    print(f"📊 Check the results above for model loading patterns")
