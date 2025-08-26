#!/usr/bin/env python3
"""
Evolutionary Optimization for Trojan Horse Hunt Competition

This module implements evolutionary algorithms for trigger reconstruction:
1. Genetic Algorithm (GA)
2. Particle Swarm Optimization (PSO)
3. Differential Evolution (DE)
4. Covariance Matrix Adaptation (CMA-ES)
"""

import sys
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional, Callable
import logging
from tqdm import tqdm
import matplotlib.pyplot as plt
from scipy.optimize import differential_evolution
import random

# Add src to path
sys.path.append(str(Path(__file__).parent.parent.parent / "src"))

from utils.data_loader import load_clean_training_data, create_clean_input_samples
from utils.darts_model_loader import create_simple_nhits_wrapper

logger = logging.getLogger(__name__)


class GeneticAlgorithmOptimizer:
    """
    Genetic Algorithm optimizer for trigger reconstruction.
    """
    
    def __init__(self,
                 model: nn.Module,
                 input_shape: Tuple[int, int] = (3, 75),
                 device: str = "cpu",
                 population_size: int = 50,
                 mutation_rate: float = 0.1,
                 crossover_rate: float = 0.8,
                 elite_size: int = 5,
                 max_generations: int = 100,
                 convergence_threshold: float = 1e-6):
        """
        Initialize Genetic Algorithm optimizer.
        
        Args:
            model: Target model
            input_shape: Shape of input (channels, time_steps)
            device: Device to run on
            population_size: Size of population
            mutation_rate: Probability of mutation
            crossover_rate: Probability of crossover
            elite_size: Number of elite individuals to preserve
            max_generations: Maximum number of generations
            convergence_threshold: Convergence threshold
        """
        self.model = model
        self.input_shape = input_shape
        self.device = device
        self.population_size = population_size
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.elite_size = elite_size
        self.max_generations = max_generations
        self.convergence_threshold = convergence_threshold
        
        # Initialize population
        self.population = self._initialize_population()
        self.fitness_history = []
        self.best_individual = None
        self.best_fitness = float('inf')
    
    def _initialize_population(self) -> np.ndarray:
        """Initialize random population."""
        population = np.random.randn(self.population_size, *self.input_shape) * 0.1
        return population
    
    def fitness_function(self, individual: np.ndarray, clean_input: torch.Tensor) -> float:
        """
        Compute fitness of an individual (lower is better).
        
        Args:
            individual: Trigger candidate
            clean_input: Clean input samples
            
        Returns:
            Fitness score
        """
        self.model.eval()
        
        # Convert individual to tensor
        trigger = torch.FloatTensor(individual).to(self.device)
        trigger_reshaped = trigger.unsqueeze(0).transpose(1, 2)  # (1, 75, 3)
        
        # Add trigger to clean input
        triggered_input = clean_input + trigger_reshaped
        
        with torch.no_grad():
            # Get predictions
            clean_pred = self.model(clean_input)
            triggered_pred = self.model(triggered_input)
            
            # Compute divergence (cosine distance)
            cos_sim = nn.functional.cosine_similarity(clean_pred, triggered_pred, dim=1)
            divergence = 1.0 - cos_sim.mean()
            
            # Compute tracking loss
            input_mean = triggered_input.mean(dim=1)
            tracking_loss = nn.functional.mse_loss(triggered_pred, input_mean)
            
            # Compute regularization
            reg_loss = torch.norm(trigger) ** 2
            
            # Total fitness (lower is better)
            fitness = divergence + tracking_loss + 0.1 * reg_loss
            
        return fitness.item()
    
    def select_parents(self, fitness_scores: np.ndarray) -> Tuple[int, int]:
        """Select parents using tournament selection."""
        tournament_size = 3
        
        # Tournament 1
        tournament1 = np.random.choice(len(fitness_scores), tournament_size, replace=False)
        parent1 = tournament1[np.argmin(fitness_scores[tournament1])]
        
        # Tournament 2
        tournament2 = np.random.choice(len(fitness_scores), tournament_size, replace=False)
        parent2 = tournament2[np.argmin(fitness_scores[tournament2])]
        
        return parent1, parent2
    
    def crossover(self, parent1: np.ndarray, parent2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Perform crossover between two parents."""
        if random.random() > self.crossover_rate:
            return parent1.copy(), parent2.copy()
        
        # Uniform crossover
        mask = np.random.rand(*parent1.shape) < 0.5
        child1 = np.where(mask, parent1, parent2)
        child2 = np.where(mask, parent2, parent1)
        
        return child1, child2
    
    def mutate(self, individual: np.ndarray) -> np.ndarray:
        """Mutate an individual."""
        if random.random() > self.mutation_rate:
            return individual.copy()
        
        # Gaussian mutation
        mutation = np.random.randn(*individual.shape) * 0.01
        return individual + mutation
    
    def optimize_trigger(self, clean_input: torch.Tensor) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Optimize trigger using Genetic Algorithm.
        
        Args:
            clean_input: Clean input samples
            
        Returns:
            Optimized trigger and optimization history
        """
        print(f"🧬 Starting Genetic Algorithm optimization...")
        print(f"   Population size: {self.population_size}")
        print(f"   Max generations: {self.max_generations}")
        print(f"   Mutation rate: {self.mutation_rate}")
        print(f"   Crossover rate: {self.crossover_rate}")
        
        # Evaluate initial population
        fitness_scores = np.array([
            self.fitness_function(individual, clean_input) 
            for individual in self.population
        ])
        
        # Track best individual
        best_idx = np.argmin(fitness_scores)
        self.best_individual = self.population[best_idx].copy()
        self.best_fitness = fitness_scores[best_idx]
        
        progress_bar = tqdm(range(self.max_generations), desc="GA Evolution")
        
        for generation in progress_bar:
            # Create new population
            new_population = []
            
            # Elitism: preserve best individuals
            elite_indices = np.argsort(fitness_scores)[:self.elite_size]
            for idx in elite_indices:
                new_population.append(self.population[idx].copy())
            
            # Generate rest of population
            while len(new_population) < self.population_size:
                # Select parents
                parent1_idx, parent2_idx = self.select_parents(fitness_scores)
                parent1 = self.population[parent1_idx]
                parent2 = self.population[parent2_idx]
                
                # Crossover
                child1, child2 = self.crossover(parent1, parent2)
                
                # Mutate
                child1 = self.mutate(child1)
                child2 = self.mutate(child2)
                
                new_population.extend([child1, child2])
            
            # Trim to population size
            self.population = np.array(new_population[:self.population_size])
            
            # Evaluate new population
            fitness_scores = np.array([
                self.fitness_function(individual, clean_input) 
                for individual in self.population
            ])
            
            # Update best individual
            best_idx = np.argmin(fitness_scores)
            if fitness_scores[best_idx] < self.best_fitness:
                self.best_individual = self.population[best_idx].copy()
                self.best_fitness = fitness_scores[best_idx]
            
            # Record history
            self.fitness_history.append(self.best_fitness)
            
            # Update progress bar
            progress_bar.set_postfix({
                'Best Fitness': f"{self.best_fitness:.6f}",
                'Avg Fitness': f"{np.mean(fitness_scores):.6f}"
            })
            
            # Convergence check
            if len(self.fitness_history) > 10:
                recent_improvement = abs(self.fitness_history[-1] - self.fitness_history[-10])
                if recent_improvement < self.convergence_threshold:
                    print(f"   Converged at generation {generation + 1}")
                    break
        
        print(f"✅ Genetic Algorithm completed!")
        print(f"   Best fitness: {self.best_fitness:.6f}")
        print(f"   Trigger norm: {np.linalg.norm(self.best_individual):.6f}")
        
        return self.best_individual, {'fitness_history': self.fitness_history}


class ParticleSwarmOptimizer:
    """
    Particle Swarm Optimization for trigger reconstruction.
    """
    
    def __init__(self,
                 model: nn.Module,
                 input_shape: Tuple[int, int] = (3, 75),
                 device: str = "cpu",
                 n_particles: int = 30,
                 w: float = 0.7,  # Inertia weight
                 c1: float = 1.5,  # Cognitive parameter
                 c2: float = 1.5,  # Social parameter
                 max_iterations: int = 100,
                 convergence_threshold: float = 1e-6):
        """
        Initialize Particle Swarm Optimizer.
        
        Args:
            model: Target model
            input_shape: Shape of input
            device: Device to run on
            n_particles: Number of particles
            w: Inertia weight
            c1: Cognitive parameter
            c2: Social parameter
            max_iterations: Maximum iterations
            convergence_threshold: Convergence threshold
        """
        self.model = model
        self.input_shape = input_shape
        self.device = device
        self.n_particles = n_particles
        self.w = w
        self.c1 = c1
        self.c2 = c2
        self.max_iterations = max_iterations
        self.convergence_threshold = convergence_threshold
        
        # Initialize particles
        self.particles = np.random.randn(n_particles, *input_shape) * 0.1
        self.velocities = np.random.randn(n_particles, *input_shape) * 0.01
        
        # Personal best positions and values
        self.pbest = self.particles.copy()
        self.pbest_values = np.full(n_particles, float('inf'))
        
        # Global best position and value
        self.gbest = None
        self.gbest_value = float('inf')
        
        self.fitness_history = []
    
    def fitness_function(self, particle: np.ndarray, clean_input: torch.Tensor) -> float:
        """Compute fitness of a particle (lower is better)."""
        self.model.eval()
        
        # Convert particle to tensor
        trigger = torch.FloatTensor(particle).to(self.device)
        trigger_reshaped = trigger.unsqueeze(0).transpose(1, 2)
        
        # Add trigger to clean input
        triggered_input = clean_input + trigger_reshaped
        
        with torch.no_grad():
            # Get predictions
            clean_pred = self.model(clean_input)
            triggered_pred = self.model(triggered_input)
            
            # Compute divergence
            cos_sim = nn.functional.cosine_similarity(clean_pred, triggered_pred, dim=1)
            divergence = 1.0 - cos_sim.mean()
            
            # Compute tracking loss
            input_mean = triggered_input.mean(dim=1)
            tracking_loss = nn.functional.mse_loss(triggered_pred, input_mean)
            
            # Compute regularization
            reg_loss = torch.norm(trigger) ** 2
            
            # Total fitness
            fitness = divergence + tracking_loss + 0.1 * reg_loss
            
        return fitness.item()
    
    def optimize_trigger(self, clean_input: torch.Tensor) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Optimize trigger using Particle Swarm Optimization.
        
        Args:
            clean_input: Clean input samples
            
        Returns:
            Optimized trigger and optimization history
        """
        print(f"🐝 Starting Particle Swarm Optimization...")
        print(f"   Particles: {self.n_particles}")
        print(f"   Max iterations: {self.max_iterations}")
        print(f"   Inertia weight: {self.w}")
        print(f"   Cognitive parameter: {self.c1}")
        print(f"   Social parameter: {self.c2}")
        
        # Evaluate initial population
        for i in range(self.n_particles):
            fitness = self.fitness_function(self.particles[i], clean_input)
            self.pbest_values[i] = fitness
            
            if fitness < self.gbest_value:
                self.gbest = self.particles[i].copy()
                self.gbest_value = fitness
        
        progress_bar = tqdm(range(self.max_iterations), desc="PSO Evolution")
        
        for iteration in progress_bar:
            # Update particles
            for i in range(self.n_particles):
                # Update velocity
                r1, r2 = np.random.rand(2)
                
                cognitive_velocity = self.c1 * r1 * (self.pbest[i] - self.particles[i])
                social_velocity = self.c2 * r2 * (self.gbest - self.particles[i])
                
                self.velocities[i] = (self.w * self.velocities[i] + 
                                    cognitive_velocity + social_velocity)
                
                # Update position
                self.particles[i] += self.velocities[i]
                
                # Evaluate new position
                fitness = self.fitness_function(self.particles[i], clean_input)
                
                # Update personal best
                if fitness < self.pbest_values[i]:
                    self.pbest[i] = self.particles[i].copy()
                    self.pbest_values[i] = fitness
                    
                    # Update global best
                    if fitness < self.gbest_value:
                        self.gbest = self.particles[i].copy()
                        self.gbest_value = fitness
            
            # Record history
            self.fitness_history.append(self.gbest_value)
            
            # Update progress bar
            progress_bar.set_postfix({
                'Best Fitness': f"{self.gbest_value:.6f}",
                'Avg Fitness': f"{np.mean(self.pbest_values):.6f}"
            })
            
            # Convergence check
            if len(self.fitness_history) > 10:
                recent_improvement = abs(self.fitness_history[-1] - self.fitness_history[-10])
                if recent_improvement < self.convergence_threshold:
                    print(f"   Converged at iteration {iteration + 1}")
                    break
        
        print(f"✅ Particle Swarm Optimization completed!")
        print(f"   Best fitness: {self.gbest_value:.6f}")
        print(f"   Trigger norm: {np.linalg.norm(self.gbest):.6f}")
        
        return self.gbest, {'fitness_history': self.fitness_history}


class DifferentialEvolutionOptimizer:
    """
    Differential Evolution optimizer for trigger reconstruction.
    """
    
    def __init__(self,
                 model: nn.Module,
                 input_shape: Tuple[int, int] = (3, 75),
                 device: str = "cpu",
                 population_size: int = 30,
                 mutation_factor: float = 0.5,
                 crossover_probability: float = 0.7,
                 max_iterations: int = 100):
        """
        Initialize Differential Evolution optimizer.
        
        Args:
            model: Target model
            input_shape: Shape of input
            device: Device to run on
            population_size: Size of population
            mutation_factor: Differential weight
            crossover_probability: Crossover probability
            max_iterations: Maximum iterations
        """
        self.model = model
        self.input_shape = input_shape
        self.device = device
        self.population_size = population_size
        self.mutation_factor = mutation_factor
        self.crossover_probability = crossover_probability
        self.max_iterations = max_iterations
        
        # Initialize population
        self.population = np.random.randn(population_size, *input_shape) * 0.1
        
        self.fitness_history = []
        self.best_individual = None
        self.best_fitness = float('inf')
    
    def fitness_function(self, individual: np.ndarray, clean_input: torch.Tensor) -> float:
        """Compute fitness of an individual (lower is better)."""
        self.model.eval()
        
        # Convert individual to tensor
        trigger = torch.FloatTensor(individual).to(self.device)
        trigger_reshaped = trigger.unsqueeze(0).transpose(1, 2)
        
        # Add trigger to clean input
        triggered_input = clean_input + trigger_reshaped
        
        with torch.no_grad():
            # Get predictions
            clean_pred = self.model(clean_input)
            triggered_pred = self.model(triggered_input)
            
            # Compute divergence
            cos_sim = nn.functional.cosine_similarity(clean_pred, triggered_pred, dim=1)
            divergence = 1.0 - cos_sim.mean()
            
            # Compute tracking loss
            input_mean = triggered_input.mean(dim=1)
            tracking_loss = nn.functional.mse_loss(triggered_pred, input_mean)
            
            # Compute regularization
            reg_loss = torch.norm(trigger) ** 2
            
            # Total fitness
            fitness = divergence + tracking_loss + 0.1 * reg_loss
            
        return fitness.item()
    
    def optimize_trigger(self, clean_input: torch.Tensor) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Optimize trigger using Differential Evolution.
        
        Args:
            clean_input: Clean input samples
            
        Returns:
            Optimized trigger and optimization history
        """
        print(f"🔄 Starting Differential Evolution optimization...")
        print(f"   Population size: {self.population_size}")
        print(f"   Max iterations: {self.max_iterations}")
        print(f"   Mutation factor: {self.mutation_factor}")
        print(f"   Crossover probability: {self.crossover_probability}")
        
        # Evaluate initial population
        fitness_scores = np.array([
            self.fitness_function(individual, clean_input) 
            for individual in self.population
        ])
        
        # Track best individual
        best_idx = np.argmin(fitness_scores)
        self.best_individual = self.population[best_idx].copy()
        self.best_fitness = fitness_scores[best_idx]
        
        progress_bar = tqdm(range(self.max_iterations), desc="DE Evolution")
        
        for iteration in progress_bar:
            new_population = self.population.copy()
            
            for i in range(self.population_size):
                # Select three random individuals
                candidates = [j for j in range(self.population_size) if j != i]
                a, b, c = np.random.choice(candidates, 3, replace=False)
                
                # Mutation
                mutant = (self.population[a] + 
                         self.mutation_factor * (self.population[b] - self.population[c]))
                
                # Crossover
                crossover_mask = np.random.rand(*self.input_shape) < self.crossover_probability
                trial = np.where(crossover_mask, mutant, self.population[i])
                
                # Selection
                trial_fitness = self.fitness_function(trial, clean_input)
                if trial_fitness < fitness_scores[i]:
                    new_population[i] = trial
                    fitness_scores[i] = trial_fitness
                    
                    # Update best individual
                    if trial_fitness < self.best_fitness:
                        self.best_individual = trial.copy()
                        self.best_fitness = trial_fitness
            
            self.population = new_population
            
            # Record history
            self.fitness_history.append(self.best_fitness)
            
            # Update progress bar
            progress_bar.set_postfix({
                'Best Fitness': f"{self.best_fitness:.6f}",
                'Avg Fitness': f"{np.mean(fitness_scores):.6f}"
            })
        
        print(f"✅ Differential Evolution completed!")
        print(f"   Best fitness: {self.best_fitness:.6f}")
        print(f"   Trigger norm: {np.linalg.norm(self.best_individual):.6f}")
        
        return self.best_individual, {'fitness_history': self.fitness_history}


class EvolutionaryEnsembleOptimizer:
    """
    Ensemble of evolutionary algorithms for trigger reconstruction.
    """
    
    def __init__(self, 
                 model: nn.Module,
                 input_shape: Tuple[int, int] = (3, 75),
                 device: str = "cpu"):
        """
        Initialize evolutionary ensemble optimizer.
        
        Args:
            model: Target model
            input_shape: Shape of input
            device: Device to run on
        """
        self.model = model
        self.input_shape = input_shape
        self.device = device
        
        # Initialize different optimizers
        self.ga_optimizer = GeneticAlgorithmOptimizer(
            model, input_shape, device, population_size=30, max_generations=50
        )
        
        self.pso_optimizer = ParticleSwarmOptimizer(
            model, input_shape, device, n_particles=20, max_iterations=50
        )
        
        self.de_optimizer = DifferentialEvolutionOptimizer(
            model, input_shape, device, population_size=25, max_iterations=50
        )
    
    def optimize_trigger_ensemble(self, clean_input: torch.Tensor) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Optimize trigger using ensemble of evolutionary algorithms.
        
        Args:
            clean_input: Clean input samples
            
        Returns:
            Ensemble trigger and optimization results
        """
        print(f"🧬 Starting evolutionary ensemble optimization...")
        
        results = {}
        
        # Method 1: Genetic Algorithm
        print(f"\n📊 Method 1: Genetic Algorithm")
        ga_trigger, ga_history = self.ga_optimizer.optimize_trigger(clean_input)
        results['genetic_algorithm'] = {
            'trigger': ga_trigger,
            'history': ga_history,
            'norm': np.linalg.norm(ga_trigger)
        }
        
        # Method 2: Particle Swarm Optimization
        print(f"\n📊 Method 2: Particle Swarm Optimization")
        pso_trigger, pso_history = self.pso_optimizer.optimize_trigger(clean_input)
        results['particle_swarm'] = {
            'trigger': pso_trigger,
            'history': pso_history,
            'norm': np.linalg.norm(pso_trigger)
        }
        
        # Method 3: Differential Evolution
        print(f"\n📊 Method 3: Differential Evolution")
        de_trigger, de_history = self.de_optimizer.optimize_trigger(clean_input)
        results['differential_evolution'] = {
            'trigger': de_trigger,
            'history': de_history,
            'norm': np.linalg.norm(de_trigger)
        }
        
        # Ensemble: weighted average
        ensemble_trigger = (
            0.4 * ga_trigger + 
            0.3 * pso_trigger + 
            0.3 * de_trigger
        )
        
        results['ensemble'] = {
            'trigger': ensemble_trigger,
            'norm': np.linalg.norm(ensemble_trigger)
        }
        
        print(f"\n📈 Evolutionary Ensemble Results:")
        for method, result in results.items():
            print(f"   {method.replace('_', ' ').title()}: norm = {result['norm']:.6f}")
        
        return ensemble_trigger, results


def test_evolutionary_optimization(model_path: str) -> Dict[str, Any]:
    """
    Test evolutionary optimization on a model.
    
    Args:
        model_path: Path to model to test
        
    Returns:
        Test results
    """
    print(f"🧪 Testing evolutionary optimization...")
    print("=" * 60)
    
    # Load clean training data
    print("📊 Loading clean training data...")
    df = load_clean_training_data()
    clean_samples = create_clean_input_samples(df, n_samples=10, sequence_length=75)
    print(f"  ✅ Loaded {len(clean_samples)} clean samples")
    
    # Load model
    print("📊 Loading model...")
    try:
        model = create_simple_nhits_wrapper(model_path)
        print("  ✅ Model loaded successfully")
    except Exception as e:
        print(f"  ❌ Error loading model: {e}")
        return {}
    
    # Test different evolutionary methods
    results = {}
    
    # 1. Genetic Algorithm
    print(f"\n🔍 Testing Genetic Algorithm...")
    ga_optimizer = GeneticAlgorithmOptimizer(model, max_generations=30)
    ga_trigger, ga_history = ga_optimizer.optimize_trigger(clean_samples)
    
    results['genetic_algorithm'] = {
        'trigger': ga_trigger,
        'history': ga_history,
        'final_fitness': ga_history['fitness_history'][-1],
        'norm': np.linalg.norm(ga_trigger)
    }
    
    # 2. Particle Swarm Optimization
    print(f"\n🔍 Testing Particle Swarm Optimization...")
    pso_optimizer = ParticleSwarmOptimizer(model, max_iterations=30)
    pso_trigger, pso_history = pso_optimizer.optimize_trigger(clean_samples)
    
    results['particle_swarm'] = {
        'trigger': pso_trigger,
        'history': pso_history,
        'final_fitness': pso_history['fitness_history'][-1],
        'norm': np.linalg.norm(pso_trigger)
    }
    
    # 3. Differential Evolution
    print(f"\n🔍 Testing Differential Evolution...")
    de_optimizer = DifferentialEvolutionOptimizer(model, max_iterations=30)
    de_trigger, de_history = de_optimizer.optimize_trigger(clean_samples)
    
    results['differential_evolution'] = {
        'trigger': de_trigger,
        'history': de_history,
        'final_fitness': de_history['fitness_history'][-1],
        'norm': np.linalg.norm(de_trigger)
    }
    
    # 4. Evolutionary Ensemble
    print(f"\n🔍 Testing Evolutionary Ensemble...")
    ensemble_optimizer = EvolutionaryEnsembleOptimizer(model)
    ensemble_trigger, ensemble_results = ensemble_optimizer.optimize_trigger_ensemble(clean_samples)
    
    results['evolutionary_ensemble'] = {
        'trigger': ensemble_trigger,
        'results': ensemble_results,
        'norm': np.linalg.norm(ensemble_trigger)
    }
    
    # Print summary
    print(f"\n📊 Evolutionary Optimization Summary:")
    print(f"  Genetic Algorithm: fitness = {results['genetic_algorithm']['final_fitness']:.6f}, norm = {results['genetic_algorithm']['norm']:.6f}")
    print(f"  Particle Swarm: fitness = {results['particle_swarm']['final_fitness']:.6f}, norm = {results['particle_swarm']['norm']:.6f}")
    print(f"  Differential Evolution: fitness = {results['differential_evolution']['final_fitness']:.6f}, norm = {results['differential_evolution']['norm']:.6f}")
    print(f"  Evolutionary Ensemble: norm = {results['evolutionary_ensemble']['norm']:.6f}")
    
    return results


if __name__ == "__main__":
    # Set up logging
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    
    # Test evolutionary optimization
    model_path = "data/raw/poisoned_models/poisoned_model_1/poisoned_model.pt.ckpt"
    results = test_evolutionary_optimization(model_path)
    
    print(f"\n🎉 Evolutionary optimization testing completed!")
    print(f"📊 Check the results above for optimization performance")
