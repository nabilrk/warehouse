from pettingzoo import ParallelEnv
from env.grid import Grid
import pygame
from env.agent import Agent
from env.target import Target
from env.box import Box
import random

class Warehouse(ParallelEnv):
    metadata = {'render.modes': ['human', 'rgb_array'], 'render_fps': 4}
    def __init__(self,num_agents=2,num_objects=1,width=3,height=3,max_cycle=100,fps=4, pos_mode=0, seed=None):
        self.agents = []
        self.width, self.height = width, height
        self.max_cycle = max_cycle
        self.fps = fps
        self.pos_mode = pos_mode
        self.num_objects = num_objects
        self.render_mode = 'human'
        self.state_space_size = 2 + (2 * self.num_objects) + 2
        self.action_label = {0: "up", 1: "down", 2: "left", 3: "right", 4: "stay"}
        self.num_actions = len(self.get_action_space())
        self.grid = Grid(width, height)
        self.num_episodes = 0
        self.metadata["render_fps"] = fps
        self.seed = seed
        # place goals
        self.goal = Target(0, self)
        
        # place boxes
        self.boxes = []
        for i in range(self.num_objects):
            self.boxes.append(Box(100+i, self))

        # place agents
        random.seed(seed)
        for i in range(num_agents):
            self.agents.append(Agent(i,self))
        self.possible_agents = self.agents[:]

    def get_random_cell(self):
        x,y = random.randrange(self.width), random.randrange(self.height)
        if (x,y) == self.goal.pos:
            x, y = self.get_random_cell()
        return x,y

    def sample(self):
        actions = []
        for agent in self.agents[:]:
            action = agent.sample()
            actions.append(action)
        return actions
    
    def optimal(self):
        actions = []
        for agent in self.agents[:]:
            action = agent.optimal()
            actions.append(action)
        return actions
    
    def step(self, actions):
        observations, rewards, terminations, truncations, infos = [], [], [], [], []
        for agent, action in zip(self.agents, actions):
            observation, reward, termination, truncation, info = agent.step(action)
            observations.append(observation)
            rewards.append(reward)
            terminations.append(termination)
            truncations.append(truncation)
            infos.append(info)
        return observations, rewards, terminations, truncations, infos
    
    def reset(self):
        if self.pos_mode == 0: random.seed(self.seed)
        for box in self.boxes:
            box.delivered = False
            self.grid.move(box, self.get_random_cell())
        observations, rewards, terminations, truncations, infos = [], [], [], [], []
        for agent in self.agents[:]:
            observation, reward, termination, truncation, info = agent.reset()
            observations.append(observation)
            rewards.append(reward)
            terminations.append(termination)
            truncations.append(truncation)
            infos.append(info)
        self.num_episodes += 1
        return observations, rewards, terminations, truncations, infos

    def render(self, mode='human'):
        if self.render_mode == 'human':
            self._render_frame()
        elif self.render_mode == 'rgb_array':
            self._render()

    def _render_frame(self):
        window_size_factor = 64
        window_height, window_width = self.height * window_size_factor, self.width * window_size_factor
        if not hasattr(self, 'window') or self.window is None:
            pygame.init()
            pygame.display.init()
            self.window = pygame.display.set_mode((window_width, window_height))
            self.clock = pygame.time.Clock()
        canvas = pygame.Surface((window_width, window_height))
        canvas.fill((255, 255, 255))
        # draw target
        tx, ty = self.goal.pos
        pygame.draw.rect(canvas, self.goal.color, pygame.Rect(tx * window_size_factor, ty * window_size_factor, window_size_factor, window_size_factor))

        # draw boxes
        for box in self.boxes:
            bx, by = box.pos
            pygame.draw.rect(canvas, box.color, pygame.Rect(bx * window_size_factor + window_size_factor // 4, by * window_size_factor + window_size_factor // 4, window_size_factor // 2, window_size_factor // 2))

        # draw agents
        for agent in self.agents:
            agent_x, agent_y = agent.pos
            pygame.draw.circle(canvas, agent.color, (agent_x * window_size_factor + window_size_factor // 2, agent_y * window_size_factor + window_size_factor // 2), min(window_size_factor, window_size_factor) // 3)
 
        # add some grid lines
        for i in range(1, self.width+1):
            pygame.draw.line(canvas, (0, 0, 0), (0, i * window_size_factor), (window_width, i * window_size_factor))
            pygame.draw.line(canvas, (0, 0, 0), (i * window_size_factor, 0), (i * window_size_factor, window_height))
        self.window.blit(canvas, canvas.get_rect())
        pygame.event.pump()
        pygame.display.update()
        self.clock.tick(self.metadata["render_fps"])

    def _render(self):
        print(self.grid)

    def get_agents(self):
        return self.schedule.agents
    
    def get_num_agents(self):
        return self.num_agents

    def get_statistics(self):
        statistics = [agent.get_statistics() for agent in self.agents]
        return statistics
    
    def get_episode_stats(self):
        episode_stats = [agent.get_episode_stats() for agent in self.agents]
        return episode_stats

    def get_action_labels(self, action_list):
        return [self.action_label[action] for action in action_list]
    
    def get_action_label(self, action):
        return self.action_label[action]

    def get_action_space(self, directional=False):
        lst = list(self.action_label.keys())
        if directional:
            return lst[0:4]
        else:
            return lst

    def get_num_actions(self):
        return len(self.get_action_space())
    
    def terminal(self):
        return all([agent.terminal() for agent in self.agents])
    
    def close(self):
        pygame.quit()
        self.window = None
        self.clock = None
        