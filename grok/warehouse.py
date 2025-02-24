import numpy as np
from gym import Env
from gym.spaces import Discrete, MultiDiscrete

class PettingZooEnv(Env):
    def __init__(self, grid_size=5, num_agents=2, num_boxes=2):
        self.grid_size = grid_size
        self.num_agents = num_agents
        self.num_boxes = num_boxes
        self.goal = (grid_size - 1, grid_size - 1)  # Bottom-right corner
        
        # Action space: 0=up, 1=down, 2=left, 3=right, 4=push
        self.action_space = MultiDiscrete([5] * num_agents)
        # Observation space: agent positions, box positions, goal position
        self.observation_space = MultiDiscrete([grid_size * grid_size] * (num_agents + num_boxes) + [grid_size * grid_size])
        
        self.reset()
    
    def reset(self):
        self.grid = np.zeros((self.grid_size, self.grid_size), dtype=int)
        # Place agents randomly
        self.agent_pos = [self._random_pos() for _ in range(self.num_agents)]
        # Place boxes randomly
        self.box_pos = [self._random_pos(exclude=self.agent_pos) for _ in range(self.num_boxes)]
        # Goal is fixed
        self.grid[self.goal] = 3  # Goal marker
        self.done = False
        return self._get_obs()
    
    def _random_pos(self, exclude=[]):
        while True:
            pos = (np.random.randint(0, self.grid_size), np.random.randint(0, self.grid_size))
            if pos not in exclude and pos != self.goal:
                return pos
    
    def _get_obs(self):
        obs = [self._pos_to_idx(p) for p in self.agent_pos] + \
              [self._pos_to_idx(p) for p in self.box_pos] + \
              [self._pos_to_idx(self.goal)]
        return np.array(obs)
    
    def _pos_to_idx(self, pos):
        return pos[0] * self.grid_size + pos[1]
    
    def step(self, actions):
        reward = 0
        for i, action in enumerate(actions):
            agent = self.agent_pos[i]
            new_pos = list(agent)
            
            # Movement
            if action == 0 and agent[0] > 0:  # Up
                new_pos[0] -= 1
            elif action == 1 and agent[0] < self.grid_size - 1:  # Down
                new_pos[0] += 1
            elif action == 2 and agent[1] > 0:  # Left
                new_pos[1] -= 1
            elif action == 3 and agent[1] < self.grid_size - 1:  # Right
                new_pos[1] += 1
            elif action == 4:  # Push
                for j, box in enumerate(self.box_pos):
                    if abs(box[0] - agent[0]) + abs(box[1] - agent[1]) == 1:  # Adjacent box
                        dx, dy = box[0] - agent[0], box[1] - agent[1]
                        new_box_pos = (box[0] + dx, box[1] + dy)
                        if self._is_valid(new_box_pos):
                            self.box_pos[j] = new_box_pos
                            reward += 10 if new_box_pos != self.goal else 100
                            if all(bp == self.goal for bp in self.box_pos):
                                self.done = True
            
            if self._is_valid(new_pos) and tuple(new_pos) not in self.agent_pos:
                self.agent_pos[i] = tuple(new_pos)
            else:
                reward -= 5  # Collision penalty
        
        reward -= 1  # Step penalty
        return self._get_obs(), reward, self.done, {}
    
    def _is_valid(self, pos):
        return 0 <= pos[0] < self.grid_size and 0 <= pos[1] < self.grid_size
    
    def render(self):
        grid = np.zeros((self.grid_size, self.grid_size), dtype=str)
        grid[:] = '.'
        grid[self.goal] = 'G'
        for pos in self.box_pos:
            grid[pos] = 'B'
        for i, pos in enumerate(self.agent_pos):
            grid[pos] = f'A{i}'
        print('\n'.join(' '.join(row) for row in grid))
        print()

# Test the environment
env = PettingZooEnv()
obs = env.reset()
env.render()

from stable_baselines3 import PPO

env = PettingZooEnv()
# env = DummyVecEnv([lambda: env])

model = PPO(
    "MlpPolicy",
    env,
    learning_rate=0.0003,
    n_steps=2048,
    batch_size=64,
    n_epochs=10,
    gamma=0.99,
    verbose=1
)

model.learn(total_timesteps=50000)
model.save("ppo_petting_zoo")

# Test trained model
obs = env.reset()
for _ in range(100):
    action, _ = model.predict(obs)
    obs, reward, done, info = env.step(action)
    env.render()
    if done:
        obs = env.reset()