import gymnasium as gym
import numpy as np
from env.custom_lbf_env import CustomLBFWarehouse, Action

class CustomLBFWrapper:
    def __init__(self, num_agents=2, num_boxes=1, width=8, height=8, max_cycle=100, 
                 min_player_level=1, max_player_level=2, min_food_level=1, max_food_level=2, **kwargs):
        self.num_agents = num_agents
        # LBF uses foods, mapping num_boxes to num_foods for compatibility
        self.num_foods = num_boxes 
        self.width = width
        self.height = height
        self.max_cycle = max_cycle
        
        print(f"Creating Custom LBF env: {width}x{height}, {num_agents}p, {self.num_foods}f")
        
        # Instantiate the custom environment directly
        self.env = CustomLBFWarehouse(
            players=num_agents,
            min_player_level=min_player_level,
            max_player_level=max_player_level,
            min_food_level=min_food_level,
            max_food_level=max_food_level,
            field_size=(width, height),
            max_num_food=self.num_foods,
            sight=max(width, height), # Full sight for now?
            max_episode_steps=max_cycle,
            force_coop=False, # Allow independent lifting if levels sufficient
            goal_position=(0, 0), # Default goal? Or make random/configurable?
            observe_agent_levels=True
        )
        
        self.env.reset()
        # Check inputs to determine sizes
        # We need to get observation size.
        # CustomLBFWarehouse returns tuple of observations.
        obs, _ = self.env.reset()
        self.state_space_size = len(obs[0])
        self.num_actions = 6 # Action enum length
        
        self.pos_mode = 0 # Dummy for compatibility
        
        # Tracking
        self.episodic_counts = [0.0] * num_agents
        self.episodic_lengths = [0] * num_agents

    def reset(self):
        obs, info = self.env.reset()
        
        num_agents = self.num_agents
        # PPO LBF expects: obs, rewards, terminations, truncations, infos
        # But LBF reset returns: obs, info
        
        # We need to structure the return to match what PPO expects from its env wrapper
        # The PPO script does: next_obs, _, done, _, _ = env.reset()
        # Wait, standard Gym reset returns (obs, info).
        # PPO script at line 96: `next_obs, _, done, _, _ = env.reset()` 
        # This implies it expects a 5-tuple from reset too? Or just unpacking error in script?
        # Let's check `ppo_lbf.py` line 96 again.
        # `next_obs, _, done, _, _ = env.reset()`
        
        # `LBFWrapper.reset()` in `env/lbf_wrapper.py` checks:
        # returns `list(obs), rewards, terminations, truncations, infos` (5 values)
        
        rewards = [0.0] * num_agents
        terminations = [False] * num_agents
        truncations = [False] * num_agents
        
        # Reset trackers
        self.episodic_counts = [0.0] * num_agents
        self.episodic_lengths = [0] * num_agents
        
        # Prepare infos
        infos = []
        for i in range(num_agents):
             infos.append(info if isinstance(info, dict) else {})

        return list(obs), rewards, terminations, truncations, infos

    def step(self, actions):
        # actions is list of integers
        obs, rewards, terminated, truncated, info = self.env.step(actions)
        
        # Update trackers
        for i in range(self.num_agents):
            self.episodic_counts[i] += rewards[i]
            self.episodic_lengths[i] += 1
            
        bs = list(obs)
        rs = list(rewards)
        ts = [terminated] * self.num_agents # Global done
        trs = [truncated] * self.num_agents # Global truncated
        
        # Prepare infos with episodic return if done
        infos = []
        for i in range(self.num_agents):
            agent_info = info.copy() if isinstance(info, dict) else {}
            if terminated or truncated:
                agent_info['episodic_return'] = self.episodic_counts[i]
                agent_info['episodic_length'] = self.episodic_lengths[i]
            infos.append(agent_info)
        
        return bs, rs, ts, trs, infos

    def render(self):
        return self.env.render()

    def close(self):
        self.env.close()

    def write_log(self, filename):
        pass
