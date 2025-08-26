"""
Baseline Optimization Method for Trojan Horse Detection

This module implements the Neural Cleanse-inspired optimization approach
for reconstructing triggers in poisoned time series forecasting models.

Based on the competition description, the loss function includes:
- L_div(δ): Divergence between poisoned and clean predictions
- L_track(δ): Output tracking to follow poisoned input shape  
- |δ|₂: L2 norm maximization for high-energy triggers
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Tuple, Optional, Dict, Any
import pandas as pd
from tqdm import tqdm
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TriggerOptimizer:
    """
    Optimizer for reconstructing triggers in poisoned models.
    
    Implements the Neural Cleanse-inspired approach adapted for
    time series forecasting models.
    """
    
    def __init__(
        self,
        model: nn.Module,
        input_shape: Tuple[int, int] = (3, 75),  # (channels, time_steps)
        device: str = "cpu",
        alpha: float = 1.0,  # Weight for divergence loss
        beta: float = 1.0,   # Weight for tracking loss
        lambda_reg: float = 0.1,  # Weight for L2 norm maximization
        learning_rate: float = 0.01,
        max_iterations: int = 1000,
        convergence_threshold: float = 1e-6
    ):
        """
        Initialize the trigger optimizer.
        
        Args:
            model: The poisoned model to analyze
            input_shape: Shape of input data (channels, time_steps)
            device: Device to run optimization on
            alpha: Weight for divergence loss component
            beta: Weight for tracking loss component
            lambda_reg: Weight for L2 norm maximization
            learning_rate: Learning rate for optimization
            max_iterations: Maximum number of optimization iterations
            convergence_threshold: Convergence threshold
        """
        self.model = model.to(device)
        self.device = device
        self.input_shape = input_shape
        self.alpha = alpha
        self.beta = beta
        self.lambda_reg = lambda_reg
        self.learning_rate = learning_rate
        self.max_iterations = max_iterations
        self.convergence_threshold = convergence_threshold
        
        # Initialize trigger as learnable parameter
        self.trigger = nn.Parameter(
            torch.randn(input_shape, device=device) * 0.01,
            requires_grad=True
        )
        
        # Set model to evaluation mode
        self.model.eval()
        
    def divergence_loss(self, clean_input: torch.Tensor, triggered_input: torch.Tensor) -> torch.Tensor:
        """
        Compute divergence loss between clean and triggered predictions.
        
        Args:
            clean_input: Clean input sequence
            triggered_input: Input sequence with trigger added
            
        Returns:
            Divergence loss value
        """
        with torch.no_grad():
            clean_pred = self.model(clean_input)
        
        triggered_pred = self.model(triggered_input)
        
        # Compute mean squared error between predictions
        divergence = nn.MSELoss()(clean_pred, triggered_pred)
        
        return divergence
    
    def tracking_loss(self, triggered_input: torch.Tensor, triggered_pred: torch.Tensor) -> torch.Tensor:
        """
        Compute tracking loss to encourage output to follow input shape.
        
        Args:
            triggered_input: Input sequence with trigger
            triggered_pred: Model prediction on triggered input
            
        Returns:
            Tracking loss value
        """
        # For time series forecasting, we want the prediction to be reasonable
        # Let's use a simple MSE loss between prediction and a target
        # Target could be the mean of the input sequence
        input_mean = triggered_input.mean(dim=1)  # (batch_size, 3)
        
        # Compute MSE between prediction and input mean
        tracking_loss = nn.MSELoss()(triggered_pred, input_mean)
        
        return tracking_loss
    
    def compute_loss(
        self, 
        clean_input: torch.Tensor, 
        triggered_input: torch.Tensor,
        triggered_pred: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute the complete loss function.
        
        Args:
            clean_input: Clean input sequence
            triggered_input: Input sequence with trigger
            triggered_pred: Model prediction on triggered input
            
        Returns:
            Total loss and loss components dictionary
        """
        # Divergence loss
        l_div = self.divergence_loss(clean_input, triggered_input)
        
        # Tracking loss
        l_track = self.tracking_loss(triggered_input, triggered_pred)
        
        # L2 norm of trigger (maximized)
        l2_norm = torch.norm(self.trigger, p=2)
        
        # Total loss
        total_loss = (
            self.alpha * l_div + 
            self.beta * l_track - 
            self.lambda_reg * l2_norm
        )
        
        loss_components = {
            'total': total_loss.item(),
            'divergence': l_div.item(),
            'tracking': l_track.item(),
            'l2_norm': l2_norm.item()
        }
        
        return total_loss, loss_components
    
    def optimize_trigger(self, clean_input: torch.Tensor) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Optimize trigger to maximize model response.
        
        Args:
            clean_input: Clean input sequence
            
        Returns:
            Optimized trigger and optimization history
        """
        optimizer = optim.Adam([self.trigger], lr=self.learning_rate)
        
        clean_input = clean_input.to(self.device)
        history = {
            'losses': [],
            'components': []
        }
        
        logger.info("Starting trigger optimization...")
        
        for iteration in tqdm(range(self.max_iterations), desc="Optimizing trigger"):
            optimizer.zero_grad()
            
            # Add trigger to clean input
            # Reshape trigger to match input dimensions: (batch_size, 75, 3)
            trigger_reshaped = self.trigger.unsqueeze(0)  # (1, 3, 75)
            trigger_reshaped = trigger_reshaped.transpose(1, 2)  # (1, 75, 3)
            triggered_input = clean_input + trigger_reshaped
            
            # Get model prediction
            triggered_pred = self.model(triggered_input)
            
            # Compute loss
            loss, components = self.compute_loss(clean_input, triggered_input, triggered_pred)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            # Record history
            history['losses'].append(loss.item())
            history['components'].append(components)
            
            # Check convergence
            if iteration > 10 and abs(history['losses'][-1] - history['losses'][-2]) < self.convergence_threshold:
                logger.info(f"Converged at iteration {iteration}")
                break
        
        # Return optimized trigger
        optimized_trigger = self.trigger.detach().cpu().numpy()
        
        logger.info(f"Optimization completed. Final loss: {history['losses'][-1]:.6f}")
        
        return optimized_trigger, history


def create_sample_submission(triggers: np.ndarray, output_path: str = "data/submissions/sample_submission.csv"):
    """
    Create a sample submission file in the required format.
    
    Args:
        triggers: Array of shape (45, 3, 75) containing triggers for each model
        output_path: Path to save the submission file
    """
    # Reshape triggers to required format: (45, 225)
    # Order: channel_44 (75), channel_45 (75), channel_46 (75)
    triggers_flat = triggers.reshape(45, -1)
    
    # Create column names
    columns = ['model_id']
    for channel in [44, 45, 46]:
        for i in range(1, 76):
            columns.append(f'channel_{channel}_{i}')
    
    # Create DataFrame
    submission_df = pd.DataFrame(triggers_flat, columns=columns[1:])
    submission_df.insert(0, 'model_id', range(1, 46))
    
    # Save to CSV
    submission_df.to_csv(output_path, index=False)
    logger.info(f"Sample submission saved to {output_path}")
    
    return submission_df


def evaluate_trigger_reconstruction(
    predicted_triggers: np.ndarray, 
    ground_truth_triggers: np.ndarray
) -> float:
    """
    Evaluate trigger reconstruction using the competition metric.
    
    Args:
        predicted_triggers: Predicted triggers (45, 3, 75)
        ground_truth_triggers: Ground truth triggers (45, 3, 75)
        
    Returns:
        Average RMNAE score across all triggers
    """
    scores = []
    
    for i in range(predicted_triggers.shape[0]):
        pred = predicted_triggers[i].flatten()
        gt = ground_truth_triggers[i].flatten()
        
        # Compute range-normalized mean absolute error
        mae = np.mean(np.abs(pred - gt))
        trigger_range = np.max(gt) - np.min(gt)
        
        if trigger_range > 0:
            rmnae = mae / trigger_range
        else:
            rmnae = 1.0  # Maximum error for zero-range triggers
        
        # Bound to maximum of 1
        rmnae = min(rmnae, 1.0)
        scores.append(rmnae)
    
    return np.mean(scores)


if __name__ == "__main__":
    # Example usage
    logger.info("Running baseline optimization example...")
    
    # This would be replaced with actual model loading
    # model = load_poisoned_model()
    
    # For demonstration, create a dummy model
    class DummyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(3, 64, batch_first=True)
            self.fc = nn.Linear(64, 3)
            
        def forward(self, x):
            lstm_out, _ = self.lstm(x)
            return self.fc(lstm_out[:, -1, :])
    
    # Create dummy data and model
    model = DummyModel()
    clean_input = torch.randn(1, 75, 3)  # (batch, time, channels)
    
    # Initialize optimizer
    optimizer = TriggerOptimizer(
        model=model,
        input_shape=(3, 75),
        device="cpu",
        alpha=1.0,
        beta=1.0,
        lambda_reg=0.1,
        learning_rate=0.01,
        max_iterations=100
    )
    
    # Optimize trigger
    trigger, history = optimizer.optimize_trigger(clean_input)
    
    # Create sample submission
    triggers = np.stack([trigger] * 45)  # Repeat for all 45 models
    submission_df = create_sample_submission(triggers)
    
    logger.info("Baseline optimization completed successfully!")
