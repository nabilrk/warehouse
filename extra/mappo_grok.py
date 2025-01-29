import gym
import numpy as np
from gym import spaces
import torch
import torch.nn as nn
import torch.optim as optim

class MultiAgentGridWorld(gym.Env):
    def __init__(self, num_agents=2, grid_size=5):
        super(MultiAgentGridWorld, self).__init__()
        self.num_agents = num_agents
        self.grid_size = grid_size
        self.action_space = spaces.Discrete(4)  # 0: up, 1: right, 2: down, 3: left
        self.observation_space = spaces.Box(low=0, high=grid_size - 1, shape=(2,), dtype=np.int32)
        self.agent_positions = np.random.randint(0, grid_size, size=(num_agents, 2))
        self.goal_positions = np.random.randint(0, grid_size, size=(num_agents, 2))

    def step(self, actions):
        for idx, action in enumerate(actions):
            if action == 0:  # up
                self.agent_positions[idx, 1] = max(0, self.agent_positions[idx, 1] - 1)
            elif action == 1:  # right
                self.agent_positions[idx, 0] = min(self.grid_size - 1, self.agent_positions[idx, 0] + 1)
            elif action == 2:  # down
                self.agent_positions[idx, 1] = min(self.grid_size - 1, self.agent_positions[idx, 1] + 1)
            elif action == 3:  # left
                self.agent_positions[idx, 0] = max(0, self.agent_positions[idx, 0] - 1)
        
        rewards = []
        for idx in range(self.num_agents):
            if np.array_equal(self.agent_positions[idx], self.goal_positions[idx]):
                rewards.append(1.0)
            else:
                rewards.append(-0.1)  # Small penalty for moving

        done = all([np.array_equal(pos, goal) for pos, goal in zip(self.agent_positions, self.goal_positions)])
        return self.agent_positions, rewards, done, {}

    def reset(self):
        self.agent_positions = np.random.randint(0, self.grid_size, size=(self.num_agents, 2))
        self.goal_positions = np.random.randint(0, self.grid_size, size=(self.num_agents, 2))
        return self.agent_positions

    def render(self, mode='human'):
        grid = np.zeros((self.grid_size, self.grid_size), dtype=object)
        for pos, goal in zip(self.agent_positions, self.goal_positions):
            grid[pos[0], pos[1]] = 'A'
            grid[goal[0], goal[1]] = 'G'
        print(grid)

### Neural Network for Each Agent:
class AgentNN(nn.Module):
    def __init__(self, input_size, output_size):
        super(AgentNN, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),
            nn.Linear(64, output_size),
        )

    def forward(self, x):
        return self.network(x)

### MARL Training:
def train_marl(num_episodes, env):
    num_agents = env.num_agents
    agents = [AgentNN(2, 4) for _ in range(num_agents)]  # 2 for state observation, 4 actions
    optimizers = [optim.Adam(agent.parameters(), lr=0.01) for agent in agents]

    for episode in range(num_episodes):
        state = env.reset()
        done = False
        total_rewards = [0] * num_agents

        while not done:
            actions = []
            for i, agent in enumerate(agents):
                state_tensor = torch.FloatTensor(state[i]).unsqueeze(0)
                action_probs = torch.softmax(agent(state_tensor), dim=1).squeeze(0)
                action = torch.multinomial(action_probs, 1).item()
                actions.append(action)

            next_state, rewards, done, _ = env.step(actions)
            # env.render()  # Optional to visualize the environment

            for i, agent in enumerate(agents):
                optimizer = optimizers[i]
                state_tensor = torch.FloatTensor(state[i]).unsqueeze(0)
                action_tensor = torch.tensor([actions[i]], dtype=torch.long)
                reward_tensor = torch.tensor([rewards[i]], dtype=torch.float32)
                next_state_tensor = torch.FloatTensor(next_state[i]).unsqueeze(0)

                # Compute Q-value for current state and action
                q_values = agent(state_tensor)
                q_value = q_values.gather(1, action_tensor.unsqueeze(1))

                # Compute next state value
                next_q_values = agent(next_state_tensor)
                max_next_q = next_q_values.max(1)[0].unsqueeze(1)

                # Compute target Q-value with Bellman Equation
                target_q_value = reward_tensor + 0.99 * max_next_q * (1 - int(done))  # gamma = 0.99

                # Compute loss
                loss = nn.MSELoss()(q_value, target_q_value)

                # Optimize the model
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                total_rewards[i] += rewards[i]

            state = next_state

        if episode % 100 == 0:
            print(f"Episode {episode}, Rewards: {total_rewards}")

if __name__ == "__main__":
    env = MultiAgentGridWorld()
    train_marl(num_episodes=1000, env=env)