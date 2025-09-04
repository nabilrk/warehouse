from pettingzoo import ParallelEnv
from env.grid import Grid
import pygame
from env.agent import Agent
from env.box import Box
from env.target import Target
import random
import cv2
import numpy as np

class Warehouse(ParallelEnv):
    metadata = {'render.modes': ['human', 'rgb_array'], 'render_fps': 4}
    def __init__(self, num_agents=2, num_boxes=1, width=4, height=3, min_helpers=2, max_cycle=100, fps=4, pos_mode=0, seed=1):
        self.num_boxes = num_boxes
        self.max_boxes = 5
        self.width, self.height = width, height
        self.min_helpers = min_helpers
        self.max_cycle = max_cycle
        self.fps = fps
        self.pos_mode = pos_mode
        self.render_mode = 'human'
        self.state_space_size = 2*num_agents + 2*num_boxes + 2 + 1
        # self.state_space_size = 2 + 2 * self.max_boxes + 1
        # self.action_label = {0: "up",   1: "down", 2: "left", 3: "right", 4: "stay", 5: "lift"}
        # self.motion =       {0: (0,-1), 1: (0,1),  2: (-1,0), 3: (1,0),   4: (0,0),  5: (0,0)}
        self.action_label = {0: "up",   1: "down", 2: "left", 3: "right", 4: "lift"}
        self.motion =       {0: (0,-1), 1: (0,1),  2: (-1,0), 3: (1,0),   4: (0,0)}
        self.num_actions = len(self.action_label)
        self.grid = Grid(width, height)
        self.num_episodes = 0
        self.timesteps = 0
        self.metadata["render_fps"] = fps
        # self.seed = seed
        self.goal = Target(0, self)
        self.boxes = [Box(i,self) for i in range(num_boxes)]
        self.possible_boxes = self.boxes[:]
        # random.seed(self.seed)
        self.agents = [Agent(i,self) for i in range(num_agents)]
        self.possible_agents = self.agents[:]
        self.window, self.clock, self.fourcc, self.out = None, None, None, None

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
            if self.num_boxes == 0:
                action = agent.optimal_nobox()
            else:
                action = agent.optimal()
            actions.append(action)
        return actions
    
    def suboptimal(self):
        actions = []
        for agent in self.agents[:]:
            action = agent.suboptimal()
            actions.append(action)
        return actions
    
    def step(self, actions):
        observations, rewards, terminations, truncations, infos = [], [], [], [], []
        for box in self.boxes:
            box.reset_action_count()
        for agent, action in zip(self.agents, actions):
            agent.step(action)
        for box in self.boxes:
            box.advance()
        for agent, action in zip(self.agents, actions):
            observation, reward, termination, truncation, info = agent.advance()
            observations.append(observation)
            rewards.append(reward)
            terminations.append(termination)
            truncations.append(truncation)
            infos.append(info)
        self.timesteps += 1
        return observations, rewards, terminations, truncations, infos
    
    def reset(self):
        # if self.pos_mode == 0: random.seed(self.seed)
        observations, rewards, terminations, truncations, infos = [], [], [], [], []
        for box in self.boxes:
            box.reset()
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
        if self.window is None:
            pygame.init()
            pygame.display.init()
            self.window = pygame.display.set_mode((window_width, window_height))
            self.clock = pygame.time.Clock()
            # Set up video writer
            self.fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self.out = cv2.VideoWriter("warehouse.mp4", self.fourcc, 60.0, (window_width, window_height))
        canvas = pygame.Surface((window_width, window_height))
        canvas.fill((255, 255, 255))
        # draw target
        tx, ty = self.goal.pos
        pygame.draw.rect(canvas, self.goal.color, pygame.Rect(tx * window_size_factor, ty * window_size_factor, window_size_factor, window_size_factor))

        # draw agents
        for agent in self.agents:
            agent_x, agent_y = agent.pos
            pygame.draw.circle(canvas, agent.color, (agent_x * window_size_factor + window_size_factor // 2, agent_y * window_size_factor + window_size_factor // 2), min(window_size_factor, window_size_factor) // 3)
 
      # draw box as small brown rectangle
        for box in self.boxes:
            box_x, box_y = box.pos
            pygame.draw.rect(canvas, box.color, pygame.Rect(box_x * window_size_factor + window_size_factor//4, box_y * window_size_factor+ window_size_factor//4, window_size_factor//2, window_size_factor//2))

        # add some grid lines
        for i in range(1, self.width+1):
            pygame.draw.line(canvas, (0, 0, 0), (0, i * window_size_factor), (window_width, i * window_size_factor))
            pygame.draw.line(canvas, (0, 0, 0), (i * window_size_factor, 0), (i * window_size_factor, window_height))
        self.window.blit(canvas, canvas.get_rect())
        pygame.event.pump()
        pygame.display.flip()

        # Capture the Pygame surface
        self.frame = pygame.surfarray.array3d(self.window)
        self.frame = np.transpose(self.frame, (1, 0, 2))  # Transpose to correct orientation
        self.frame = cv2.cvtColor(self.frame, cv2.COLOR_RGB2BGR)  # Convert RGB to BGR for OpenCV


        # Write frame to video
        self.out.write(self.frame)

        # self.clock.tick(60)  # Limit to 60 FPS
        self.clock.tick(self.metadata["render_fps"])

    def _render(self):
        print(self.grid)

    def get_agents(self):
        return self.schedule.agents
    
    def get_num_agents(self):
        return self.num_agents

    def get_statistics(self):
        statistics = [dict(zip(self.action_label.values(),agent.statistics)) for agent in self.agents]
        return statistics
    
    def get_box_statistics(self):
        statistics = [f"lift count: {box.lift_count}, goal count: {box.goal_count}" for box in self.boxes]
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
        return all([box.terminal() for box in self.boxes])
    
    def write_log(self, filename):
        with open(filename,"a") as f:
            f.write(f"abh: {self.num_agents}x{self.num_boxes}x{self.min_helpers}, ")
            f.write(f"wxh: {self.width}x{self.height}, ")
            f.write(f"pos mode: {self.pos_mode}, ")
            f.write(f"timesteps: {self.timesteps:,}, ")
            f.write(f"box statistics: {self.get_box_statistics()}, ")
            f.write(f"action statistics: {self.get_statistics()}\n")

    
    def close(self):
        pygame.quit()
        self.window = None
        self.clock = None
        if self.out is not None: self.out.release()
        cv2.destroyAllWindows()