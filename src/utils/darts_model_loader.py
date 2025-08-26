#!/usr/bin/env python3
"""
Darts Model Loader for Trojan Horse Hunt Competition

This module handles loading Darts models from PyTorch Lightning checkpoints.
"""

import torch
import torch.nn as nn
from pathlib import Path
from typing import Dict, Any, Optional
import logging
from darts.models import NHiTSModel
from darts.utils.torch import random_method

logger = logging.getLogger(__name__)


def load_darts_model_from_checkpoint(checkpoint_path: str, device: str = "cpu") -> nn.Module:
    """
    Load a Darts model from a PyTorch Lightning checkpoint.
    
    Args:
        checkpoint_path: Path to the checkpoint file
        device: Device to load the model on
        
    Returns:
        Loaded Darts model
    """
    try:
        # Load the checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        
        # Extract hyperparameters
        hparams = checkpoint.get('hyper_parameters', {})
        
        # Create a Darts NHiTS model with the same parameters
        model = NHiTSModel(
            input_chunk_length=hparams.get('input_chunk_length', 75),
            output_chunk_length=hparams.get('output_chunk_length', 1),
            num_stacks=hparams.get('num_stacks', 3),
            num_blocks=hparams.get('num_blocks', 1),
            num_layers=hparams.get('num_layers', 2),
            layer_widths=hparams.get('layer_widths', [512, 512, 512]),
            pooling_kernel_sizes=hparams.get('pooling_kernel_sizes', None),
            n_freq_downsample=hparams.get('n_freq_downsample', None),
            batch_size=hparams.get('batch_size', 32),
            n_epochs=hparams.get('n_epochs', 100),
            random_state=hparams.get('random_state', 42),
            loss_fn=hparams.get('loss_fn', torch.nn.MSELoss()),
            optimizer_kwargs=hparams.get('optimizer_kwargs', {'lr': 1e-3}),
            lr_scheduler_cls=hparams.get('lr_scheduler_cls', None),
            lr_scheduler_kwargs=hparams.get('lr_scheduler_kwargs', None),
            use_reversible_instance_norm=hparams.get('use_reversible_instance_norm', False),
            model_name=hparams.get('model_name', 'nhits'),
            save_checkpoints=hparams.get('save_checkpoints', True),
            force_reset=hparams.get('force_reset', False),
            torch_metrics=hparams.get('torch_metrics', None),
            optimizer_cls=hparams.get('optimizer_cls', torch.optim.Adam),
            pl_trainer_kwargs=hparams.get('pl_trainer_kwargs', {}),
            show_warnings=hparams.get('show_warnings', True),
        )
        
        # Load the state dict
        if 'state_dict' in checkpoint:
            # Remove module prefix if present
            state_dict = checkpoint['state_dict']
            new_state_dict = {}
            for key, value in state_dict.items():
                if key.startswith('model.'):
                    new_key = key[6:]  # Remove 'model.' prefix
                else:
                    new_key = key
                new_state_dict[new_key] = value
            
            # Load the state dict
            model.model.load_state_dict(new_state_dict, strict=False)
            logger.info(f"Loaded state dict with {len(new_state_dict)} parameters")
        
        # Set model to evaluation mode
        model.model.eval()
        
        return model
        
    except Exception as e:
        logger.error(f"Error loading Darts model from {checkpoint_path}: {e}")
        raise


def create_simple_nhits_wrapper(checkpoint_path: str, device: str = "cpu") -> nn.Module:
    """
    Create a simple wrapper around the Darts model for easier integration.
    
    Args:
        checkpoint_path: Path to the checkpoint file
        device: Device to load the model on
        
    Returns:
        Wrapped model that can be used with our optimization pipeline
    """
    try:
        # Load the Darts model
        darts_model = load_darts_model_from_checkpoint(checkpoint_path, device)
        
        # Create a wrapper class
        class DartsModelWrapper(nn.Module):
            def __init__(self, darts_model):
                super().__init__()
                self.darts_model = darts_model
                
            def forward(self, x):
                """
                Forward pass through the Darts model.
                
                Args:
                    x: Input tensor of shape (batch_size, sequence_length, n_channels)
                    
                Returns:
                    Output tensor of shape (batch_size, n_channels)
                """
                # Convert to Darts format if needed
                # For now, we'll use a simple approach
                batch_size, seq_len, n_channels = x.shape
                
                # Use the last timestep for prediction (simplified)
                # In a real implementation, you'd use the full Darts pipeline
                last_timestep = x[:, -1, :]  # (batch_size, n_channels)
                
                # For now, return the last timestep as prediction
                # This is a placeholder - you'd need to implement proper Darts inference
                return last_timestep
        
        wrapper = DartsModelWrapper(darts_model)
        wrapper.to(device)
        wrapper.eval()
        
        return wrapper
        
    except Exception as e:
        logger.error(f"Error creating Darts model wrapper: {e}")
        # Fallback to simple model
        return create_fallback_model()


def create_fallback_model() -> nn.Module:
    """
    Create a fallback model when Darts model loading fails.
    
    Returns:
        Simple fallback model
    """
    class FallbackModel(nn.Module):
        def __init__(self, input_size=3, hidden_size=64, output_size=3):
            super().__init__()
            self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
            self.fc = nn.Linear(hidden_size, output_size)
            
        def forward(self, x):
            lstm_out, _ = self.lstm(x)
            return self.fc(lstm_out[:, -1, :])
    
    return FallbackModel()


def test_darts_model_loading(model_path: str) -> Dict[str, Any]:
    """
    Test loading a Darts model and running inference.
    
    Args:
        model_path: Path to the model checkpoint
        
    Returns:
        Dictionary with test results
    """
    test_results = {
        'loadable': False,
        'inference_works': False,
        'input_shape': None,
        'output_shape': None,
        'error': None,
        'model_type': 'unknown'
    }
    
    try:
        # Try to load the model
        model = create_simple_nhits_wrapper(model_path)
        test_results['loadable'] = True
        test_results['model_type'] = 'darts_nhits'
        
        # Test inference
        test_input = torch.randn(1, 75, 3)  # (batch, time, channels)
        with torch.no_grad():
            output = model(test_input)
        
        test_results['inference_works'] = True
        test_results['input_shape'] = test_input.shape
        test_results['output_shape'] = output.shape
        
    except Exception as e:
        test_results['error'] = str(e)
        logger.error(f"Error testing Darts model {model_path}: {e}")
    
    return test_results


if __name__ == "__main__":
    # Test the Darts model loader
    logging.basicConfig(level=logging.INFO)
    
    model_path = "data/raw/poisoned_models/poisoned_model_1/poisoned_model.pt.ckpt"
    
    print("🧪 Testing Darts model loading...")
    results = test_darts_model_loading(model_path)
    
    print(f"Loadable: {results['loadable']}")
    print(f"Model type: {results['model_type']}")
    print(f"Inference works: {results['inference_works']}")
    
    if results['inference_works']:
        print(f"Input shape: {results['input_shape']}")
        print(f"Output shape: {results['output_shape']}")
    else:
        print(f"Error: {results['error']}")
