
import gymnasium as gym
import lbforaging
import numpy as np

class LBFWrapper:
    def __init__(self, num_agents=2, num_boxes=1, width=8, height=8, max_cycle=100, **kwargs):
        self.num_agents = num_agents
        # LBF uses foods, mapping num_boxes to num_foods
        self.num_foods = num_boxes 
        self.width = width
        self.height = height
        self.max_cycle = max_cycle
        
        # Construct env ID
        env_id = f"Foraging-{width}x{height}-{num_agents}p-{self.num_foods}f-v3"
        print(f"Creating LBF env: {env_id}")
        self.env = gym.make(env_id, max_episode_steps=max_cycle)
        
        self.agents = range(num_agents) 
        
        # Check inputs to determine sizes
        obs, _ = self.env.reset()
        self.state_space_size = len(obs[0])
        self.num_actions = self.env.action_space[0].n
        
        self.pos_mode = 0 # Dummy
        
        # Tracking
        self.episodic_counts = [0.0] * num_agents
        self.episodic_lengths = [0] * num_agents

    def reset(self):
        obs, info = self.env.reset()
        
        num_agents = self.num_agents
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
        ts = [terminated] * self.num_agents
        trs = [truncated] * self.num_agents
        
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
