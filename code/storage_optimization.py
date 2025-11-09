"""
Storage Optimization Module
============================

This module implements Deep Reinforcement Learning for battery and pumped hydro storage optimization.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, Tuple, List
from collections import deque
import random


# ============================================================================
# 1. STORAGE ENVIRONMENT (Gym-style)
# ============================================================================

class StorageEnvironment:
    """
    Simulation environment for storage optimization using RL.
    """
    
    def __init__(self, config: Dict):
        # Storage specifications
        self.battery_capacity_mwh = config.get('battery_capacity', 720)
        self.battery_power_limit_mw = config.get('battery_power_limit', 200)
        self.battery_efficiency_charge = config.get('battery_eff_charge', 0.95)
        self.battery_efficiency_discharge = config.get('battery_eff_discharge', 0.92)
        
        self.hydro_capacity_mwh = config.get('hydro_capacity', 480)
        self.hydro_power_limit_mw = config.get('hydro_power_limit', 150)
        self.hydro_efficiency_charge = config.get('hydro_eff_charge', 0.85)
        self.hydro_efficiency_discharge = config.get('hydro_eff_discharge', 0.90)
        
        # Operational constraints
        self.state_of_charge_min = 0.20  # Minimum state of charge (20%)
        self.state_of_charge_max = 0.90  # Maximum state of charge (90%)
        self.ramp_rate_limit = 50  # MW per 15 minutes
        self.cycling_cost = 30  # INR/MWh for battery degradation
        
        # Initialize external conditions with safe defaults
        self.current_generation = 2000.0
        self.current_demand = 1800.0
        self.current_price = 3500.0
        self.hour = 0
        self.is_peak_hour = 0
        self.reserve_requirement = 600.0
        
        # State initialization
        self.reset()
        
    def reset(self) -> np.ndarray:
        """Reset environment to initial state."""
        self.battery_state_of_charge = 0.5  # Start at 50%
        self.hydro_state_of_charge = 0.5
        self.timestep = 0
        self.prev_battery_power = 0
        self.prev_hydro_power = 0
        
        return self._get_state()
    
    def _get_state(self) -> np.ndarray:
        """
        Get current state representation.
        
        State vector includes:
        - Battery state of charge, Hydro state of charge
        - Current generation, forecasted generation (24h)
        - Current demand, forecasted demand (24h)
        - Current price, forecasted price (24h)
        - Time features
        """
        state = np.array([
            self.battery_state_of_charge,
            self.hydro_state_of_charge,
            self.current_generation / 3000,  # Normalized
            self.current_demand / 3000,
            self.current_price / 5000,
            # Simplified: would include 24h forecasts in full implementation
            np.sin(2 * np.pi * self.hour / 24),  # Hour encoding
            np.cos(2 * np.pi * self.hour / 24),
            self.is_peak_hour,
            self.reserve_requirement / 3000
        ])
        return state
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        Take action and return next state, reward, done, info.
        
        Args:
            action: [battery_power, hydro_power] in MW
                    Negative = charge, Positive = discharge
        
        Returns:
            (next_state, reward, done, info)
        """
        battery_power, hydro_power = action
        
        # Clip actions to power limits
        battery_power = np.clip(battery_power, -self.battery_power_limit_mw, 
                                self.battery_power_limit_mw)
        hydro_power = np.clip(hydro_power, -self.hydro_power_limit_mw, 
                             self.hydro_power_limit_mw)
        
        # Apply ramp rate constraints
        battery_power = self._apply_ramp_rate(battery_power, self.prev_battery_power)
        hydro_power = self._apply_ramp_rate(hydro_power, self.prev_hydro_power)
        
        # Update state of charge
        battery_soc_change = self._calculate_state_of_charge_change(
            battery_power, self.battery_capacity_mwh,
            self.battery_efficiency_charge, self.battery_efficiency_discharge
        )
        hydro_soc_change = self._calculate_state_of_charge_change(
            hydro_power, self.hydro_capacity_mwh,
            self.hydro_efficiency_charge, self.hydro_efficiency_discharge
        )
        
        self.battery_state_of_charge = np.clip(self.battery_state_of_charge + battery_soc_change, 
                                   self.state_of_charge_min, self.state_of_charge_max)
        self.hydro_state_of_charge = np.clip(self.hydro_state_of_charge + hydro_soc_change,
                                 self.state_of_charge_min, self.state_of_charge_max)
        
        # Calculate reward
        reward = self._calculate_reward(battery_power, hydro_power)
        
        # Update for next step
        self.prev_battery_power = battery_power
        self.prev_hydro_power = hydro_power
        self.timestep += 1
        
        # Check if episode is done (24 hours)
        done = self.timestep >= 96  # 24 hours * 4 (15-min intervals)
        
        # Info
        info = {
            'battery_state_of_charge': self.battery_state_of_charge,
            'hydro_state_of_charge': self.hydro_state_of_charge,
            'total_discharge': battery_power + hydro_power,
            'revenue': reward
        }
        
        return self._get_state(), reward, done, info
    
    def _apply_ramp_rate(self, desired_power: float, prev_power: float) -> float:
        """Apply ramp rate constraints."""
        delta = desired_power - prev_power
        if abs(delta) > self.ramp_rate_limit:
            return prev_power + np.sign(delta) * self.ramp_rate_limit
        return desired_power
    
    def _calculate_state_of_charge_change(self, power: float, capacity: float, 
                             eff_charge: float, eff_discharge: float) -> float:
        """
        Calculate change in state of charge.
        
        Args:
            power: Power in MW (negative=charge, positive=discharge)
            capacity: Storage capacity in MWh
            eff_charge: Charging efficiency
            eff_discharge: Discharging efficiency
        
        Returns:
            Delta state of charge (fraction)
        """
        delta_t = 0.25  # 15 minutes = 0.25 hours
        
        if power < 0:  # Charging
            energy = abs(power) * delta_t * eff_charge
            return energy / capacity
        else:  # Discharging
            energy = power * delta_t / eff_discharge
            return -energy / capacity
    
    def _calculate_reward(self, battery_power: float, hydro_power: float) -> float:
        """
        Calculate reward for current action.
        
        Reward components:
        1. Revenue from discharge at current price
        2. Cost of charging at current price
        3. Degradation cost from cycling
        4. Penalty for not meeting demand
        5. Penalty for curtailment
        6. Bonus for maintaining reserve
        """
        delta_t = 0.25  # 15 minutes = 0.25 hours
        
        total_discharge = battery_power + hydro_power
        total_charge = min(0, battery_power) + min(0, hydro_power)
        
        # Revenue from discharge (MW * hours * INR/MWh)
        discharge_revenue = max(0, total_discharge) * delta_t * self.current_price
        
        # Cost of charging (MW * hours * INR/MWh)
        charge_cost = abs(total_charge) * delta_t * self.current_price
        
        # Degradation cost (MW * hours * INR/MWh)
        degradation = (abs(battery_power) + abs(hydro_power)) * delta_t * self.cycling_cost
        
        # Demand-supply balance
        net_available = self.current_generation + total_discharge
        demand_shortfall = max(0, self.current_demand - net_available)
        curtailment = max(0, net_available - self.current_demand)
        
        # Penalties (MW * hours * INR/MWh)
        shortfall_penalty = demand_shortfall * delta_t * 500  # INR/MWh
        curtailment_penalty = curtailment * delta_t * self.current_price * 0.5
        
        # Reserve bonus (encourage maintaining sufficient reserve)
        reserve_bonus = 100 if (self.battery_state_of_charge > 0.5 and self.hydro_state_of_charge > 0.5) else 0
        
        # Total reward
        reward = (discharge_revenue - charge_cost - degradation - 
                 shortfall_penalty - curtailment_penalty + reserve_bonus)
        
        # Normalize reward to improve learning
        return reward / 1000
    
    def set_external_conditions(self, generation: float, demand: float, 
                               price: float, hour: int, reserve_req: float):
        """Set external market conditions."""
        self.current_generation = generation
        self.current_demand = demand
        self.current_price = price
        self.hour = hour
        self.is_peak_hour = 1 if hour in [10, 11, 18, 19, 20, 21] else 0
        self.reserve_requirement = reserve_req


# ============================================================================
# 2. POLICY NETWORK (Actor-Critic)
# ============================================================================

class ActorCriticNetwork(nn.Module):
    """
    Actor-Critic network for PPO algorithm.
    """
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256):
        super(ActorCriticNetwork, self).__init__()
        
        # Shared feature extractor
        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        
        # Actor head (policy)
        self.actor_mean = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
            nn.Tanh()  # Actions in [-1, 1]
        )
        
        self.actor_logstd = nn.Parameter(torch.zeros(action_dim))
        
        # Critic head (value function)
        self.critic = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
    
    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        
        Returns:
            (action_mean, value)
        """
        features = self.shared(state)
        action_mean = self.actor_mean(features)
        value = self.critic(features)
        return action_mean, value
    
    def get_action(self, state: torch.Tensor, deterministic: bool = False):
        """
        Sample action from policy.
        
        Args:
            state: Current state
            deterministic: If True, return mean action (no noise)
        
        Returns:
            (action, log_prob, value)
        """
        action_mean, value = self.forward(state)
        
        if deterministic:
            return action_mean, None, value
        
        # Sample from Gaussian distribution
        action_std = self.actor_logstd.exp().expand_as(action_mean)
        dist = torch.distributions.Normal(action_mean, action_std)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        
        return action, log_prob, value


# ============================================================================
# 3. PPO AGENT
# ============================================================================

class PPOAgent:
    """
    Proximal Policy Optimization agent for storage control.
    """
    
    def __init__(self, state_dim: int, action_dim: int, config: Dict):
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # Action scaling (from config)
        self.battery_power_limit = config.get('battery_power_limit', 200)
        self.hydro_power_limit = config.get('hydro_power_limit', 150)
        
        # Hyperparameters
        self.lr = config.get('learning_rate', 3e-4)
        self.gamma = config.get('gamma', 0.99)
        self.gae_lambda = config.get('gae_lambda', 0.95)
        self.clip_epsilon = config.get('clip_epsilon', 0.2)
        self.epochs = config.get('ppo_epochs', 10)
        self.batch_size = config.get('batch_size', 64)
        
        # Networks
        self.policy = ActorCriticNetwork(state_dim, action_dim)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=self.lr)
        
        # Experience buffer
        self.buffer = []
        
    def select_action(self, state: np.ndarray, training: bool = True):
        """Select action given current state."""
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        
        with torch.no_grad():
            action, log_prob, value = self.policy.get_action(
                state_tensor, deterministic=not training
            )
        
        action = action.squeeze(0).numpy()
        
        # Scale action to actual power limits
        # action is in [-1, 1], scale to [-power_limit, power_limit]
        battery_power = action[0] * self.battery_power_limit
        hydro_power = action[1] * self.hydro_power_limit
        
        return np.array([battery_power, hydro_power]), log_prob, value
    
    def store_transition(self, state, action, reward, next_state, done, log_prob, value):
        """Store transition in buffer."""
        self.buffer.append({
            'state': state,
            'action': action,
            'reward': reward,
            'next_state': next_state,
            'done': done,
            'log_prob': log_prob.item() if log_prob is not None else 0,
            'value': value.item()
        })
    
    def train(self):
        """Train policy using PPO algorithm."""
        if len(self.buffer) < self.batch_size:
            return
        
        # Convert buffer to tensors
        states = torch.FloatTensor([t['state'] for t in self.buffer])
        actions = torch.FloatTensor([t['action'] for t in self.buffer])
        rewards = torch.FloatTensor([t['reward'] for t in self.buffer])
        next_states = torch.FloatTensor([t['next_state'] for t in self.buffer])
        dones = torch.FloatTensor([t['done'] for t in self.buffer])
        old_log_probs = torch.FloatTensor([t['log_prob'] for t in self.buffer])
        old_values = torch.FloatTensor([t['value'] for t in self.buffer])
        
        # Compute returns and advantages using GAE
        with torch.no_grad():
            _, next_values = self.policy.forward(next_states)
            next_values = next_values.squeeze()
            
            advantages = torch.zeros_like(rewards)
            returns = torch.zeros_like(rewards)
            
            gae = 0
            for t in reversed(range(len(rewards))):
                if t == len(rewards) - 1:
                    next_value = 0 if dones[t] else next_values[t]
                else:
                    next_value = old_values[t + 1]
                
                delta = rewards[t] + self.gamma * next_value - old_values[t]
                gae = delta + self.gamma * self.gae_lambda * gae * (1 - dones[t])
                advantages[t] = gae
                returns[t] = advantages[t] + old_values[t]
        
        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # PPO update
        for _ in range(self.epochs):
            # Shuffle data
            indices = torch.randperm(len(self.buffer))
            
            for i in range(0, len(self.buffer), self.batch_size):
                batch_indices = indices[i:i+self.batch_size]
                
                batch_states = states[batch_indices]
                batch_actions = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_returns = returns[batch_indices]
                
                # Evaluate actions
                action_means, values = self.policy.forward(batch_states)
                action_std = self.policy.actor_logstd.exp().expand_as(action_means)
                dist = torch.distributions.Normal(action_means, action_std)
                # Scale back to [-1, 1] for log_prob calculation
                action_scale = torch.tensor([self.battery_power_limit, self.hydro_power_limit])
                new_log_probs = dist.log_prob(batch_actions / action_scale).sum(dim=-1)
                
                # Ratio for PPO
                ratio = torch.exp(new_log_probs - batch_old_log_probs)
                
                # Clipped surrogate objective
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 
                                   1 + self.clip_epsilon) * batch_advantages
                actor_loss = -torch.min(surr1, surr2).mean()
                
                # Value loss
                value_loss = nn.MSELoss()(values.squeeze(), batch_returns)
                
                # Entropy bonus (encourage exploration)
                entropy = dist.entropy().mean()
                
                # Total loss
                loss = actor_loss + 0.5 * value_loss - 0.01 * entropy
                
                # Optimize
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
                self.optimizer.step()
        
        # Clear buffer
        self.buffer = []
        
        return {
            'actor_loss': actor_loss.item(),
            'value_loss': value_loss.item(),
            'entropy': entropy.item()
        }
    
    def save(self, filepath: str):
        """Save model."""
        torch.save({
            'policy_state_dict': self.policy.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict()
        }, filepath)
    
    def load(self, filepath: str):
        """Load model."""
        checkpoint = torch.load(filepath)
        self.policy.load_state_dict(checkpoint['policy_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])


# ============================================================================
# 4. TRAINING LOOP
# ============================================================================

def train_storage_optimizer(num_episodes: int = 1000, config: Dict = None):
    """
    Train storage optimization agent.
    
    Args:
        num_episodes: Number of training episodes
        config: Configuration dictionary
    """
    if config is None:
        config = {
            'battery_capacity': 720,
            'hydro_capacity': 480,
            'learning_rate': 3e-4,
            'gamma': 0.99
        }
    
    # Initialize environment and agent
    env = StorageEnvironment(config)
    state_dim = 9  # Size of state vector
    action_dim = 2  # Battery and hydro power
    agent = PPOAgent(state_dim, action_dim, config)
    
    # Training metrics
    episode_rewards = []
    
    print("Starting training...")
    print("=" * 80)
    
    for episode in range(num_episodes):
        state = env.reset()
        episode_reward = 0
        done = False
        
        # Simulate 24 hours (96 timesteps of 15 minutes)
        for step in range(96):
            # Simulate changing conditions (in practice, use forecasts)
            hour = step // 4
            generation = 2000 + 1000 * np.sin(2 * np.pi * hour / 24)
            demand = 1800 + 800 * np.sin(2 * np.pi * (hour - 6) / 24)
            price = 3500 + 1000 * (1 if hour in [10, 11, 18, 19, 20] else 0)
            
            env.set_external_conditions(
                generation=generation,
                demand=demand,
                price=price,
                hour=hour,
                reserve_req=600
            )
            
            # Select action
            action, log_prob, value = agent.select_action(state, training=True)
            
            # Take step
            next_state, reward, done, info = env.step(action)
            
            # Store transition
            agent.store_transition(state, action, reward, next_state, done, 
                                  log_prob, value)
            
            state = next_state
            episode_reward += reward
            
            if done:
                break
        
        # Train agent
        if episode % 10 == 0:
            train_metrics = agent.train()
        
        episode_rewards.append(episode_reward)
        
        # Logging
        if episode % 50 == 0:
            avg_reward = np.mean(episode_rewards[-50:])
            print(f"Episode {episode:4d} | Avg Reward: {avg_reward:8.2f} | "
                  f"Battery State of Charge: {info['battery_state_of_charge']:.2f} | "
                  f"Hydro State of Charge: {info['hydro_state_of_charge']:.2f}")
    
    print("=" * 80)
    print("Training complete!")
    
    # Save trained model
    agent.save('storage_optimizer.pth')
    print("Model saved to 'storage_optimizer.pth'")
    
    return agent, episode_rewards


# ============================================================================
# 5. EXAMPLE USAGE
# ============================================================================

if __name__ == "__main__":
    print("\n" + "="*80)
    print("STORAGE OPTIMIZATION - DEEP REINFORCEMENT LEARNING")
    print("="*80 + "\n")
    
    # Configuration
    config = {
        'battery_capacity': 720,  # MWh
        'battery_power_limit': 200,  # MW
        'hydro_capacity': 480,  # MWh
        'hydro_power_limit': 150,  # MW
        'learning_rate': 3e-4,
        'gamma': 0.99,
        'ppo_epochs': 10,
        'batch_size': 64
    }
    
    # Train agent (reduced episodes for demo)
    print("Training storage optimization agent...")
    print("(In production, train for 10,000+ episodes)\n")
    
    agent, rewards = train_storage_optimizer(num_episodes=200, config=config)
    
    # Test trained agent
    print("\nTesting trained agent...")
    env = StorageEnvironment(config)
    state = env.reset()
    total_reward = 0
    
    for step in range(96):
        hour = step // 4
        generation = 2500 + 500 * np.random.randn()
        demand = 2000 + 300 * np.random.randn()
        price = 3500 + 500 * np.random.randn()
        
        env.set_external_conditions(generation, demand, price, hour, 600)
        
        action, _, _ = agent.select_action(state, training=False)
        next_state, reward, done, info = env.step(action)
        
        total_reward += reward
        state = next_state
        
        if step % 24 == 0:
            print(f"  Hour {hour:2d}: Battery={action[0]:6.1f} MW, "
                  f"Hydro={action[1]:6.1f} MW, "
                  f"State of Charge=({info['battery_state_of_charge']:.2f}, {info['hydro_state_of_charge']:.2f})")
    
    print(f"\nTotal reward: {total_reward:.2f}")
    print("\n✅ Storage optimization module complete!")