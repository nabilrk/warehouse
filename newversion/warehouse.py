from pettingzoo import ParallelEnv
from gymnasium.spaces import Discrete, Box as GymBox
from env.grid import Grid
import pygame
from env.agent import Agent
from env.box import Box
from env.target import Target
import random
import numpy as np

class Warehouse(ParallelEnv):
    metadata = {'render_modes': ['human', 'rgb_array'], 'render_fps': 4}
    
    def __init__(self, num_agents=2, num_boxes=1, width=4, height=3, min_helpers=2, max_cycle=100, fps=4, pos_mode=0, seed=1):
        self.num_boxes = num_boxes
        self.max_boxes = 5
        self.width, self.height = width, height
        self.min_helpers = min_helpers
        self.max_cycle = max_cycle
        self.fps = fps
        self.pos_mode = pos_mode
        self.render_mode = 'human'
        
        self.agents = [f"agent_{i}" for i in range(num_agents)]
        self.possible_agents = self.agents[:]
        
        # Updated state space dynamically mapping all agents, boxes, target, and binary flag
        self.state_space_size = (2 * num_agents) + (2 * num_boxes) + 3
        
        self.action_label = {0: "up",   1: "down", 2: "left", 3: "right", 4: "lift"}
        self.motion =       {0: (0,-1), 1: (0,1),  2: (-1,0), 3: (1,0),   4: (0,0)}
        self.num_actions = len(self.action_label)
        
        self.observation_spaces = {
            a: GymBox(low=0, high=max(width, height), shape=(self.state_space_size,), dtype=np.float32) 
            for a in self.possible_agents
        }
        self.action_spaces = {
            a: Discrete(self.num_actions) for a in self.possible_agents
        }

        self.grid = Grid(width, height)
        self.num_episodes = 0
        self.timesteps = 0
        self.goal = Target(0, self)
        
        self.boxes = [Box(i, self) for i in range(num_boxes)]
        self.possible_boxes = self.boxes[:]
        
        self.agent_objects = {a_id: Agent(a_id, self) for a_id in self.possible_agents}
        self.window, self.clock = None, None

    def observation_space(self, agent):
        return self.observation_spaces[agent]

    def action_space(self, agent):
        return self.action_spaces[agent]

    def get_random_cell(self):
        x, y = random.randrange(self.width), random.randrange(self.height)
        if (x, y) == self.goal.pos:
            return self.get_random_cell()
        return x, y
    
    def step(self, actions):
        observations, rewards, terminations, truncations, infos = {}, {}, {}, {}, {}
        
        for box in self.boxes:
            box.reset_action_count()
            
        for agent_id, action in actions.items():
            self.agent_objects[agent_id].step(action)
            
        for box in self.boxes:
            box.advance()
            
        for agent_id in self.agents:
            agent = self.agent_objects[agent_id]
            obs, rew, status, term, info = agent.advance()
            observations[agent_id] = obs
            rewards[agent_id] = rew
            terminations[agent_id] = term
            truncations[agent_id] = term
            infos[agent_id] = info
            
        self.timesteps += 1
        
        if all(terminations.values()) or all(truncations.values()):
            self.agents = []
            
        return observations, rewards, terminations, truncations, infos
    
    def reset(self, seed=None, options=None):
        if seed is not None:
            random.seed(seed)
            
        self.agents = self.possible_agents[:]
        observations, infos = {}, {}
        
        for box in self.boxes:
            box.reset()
            
        for agent_id in self.agents:
            obs, _, _, _, info = self.agent_objects[agent_id].reset()
            observations[agent_id] = obs
            infos[agent_id] = info
            
        self.num_episodes += 1
        return observations, infos

    def render(self):
        if self.render_mode == 'human':
            self._render_frame()
        elif self.render_mode == 'rgb_array':
            return self._render_frame(return_array=True)

    def _render_frame(self, return_array=False):
        window_size_factor = 64
        window_height, window_width = self.height * window_size_factor, self.width * window_size_factor
        
        if self.window is None and not return_array:
            pygame.init()
            pygame.display.init()
            self.window = pygame.display.set_mode((window_width, window_height))
            self.clock = pygame.time.Clock()
            
        canvas = pygame.Surface((window_width, window_height))
        canvas.fill((255, 255, 255))
        
        tx, ty = self.goal.pos
        pygame.draw.rect(canvas, self.goal.color, pygame.Rect(tx * window_size_factor, ty * window_size_factor, window_size_factor, window_size_factor))

        for agent in self.agent_objects.values():
            agent_x, agent_y = agent.pos
            pygame.draw.circle(canvas, agent.color, (agent_x * window_size_factor + window_size_factor // 2, agent_y * window_size_factor + window_size_factor // 2), min(window_size_factor, window_size_factor) // 3)
 
        for box in self.boxes:
            box_x, box_y = box.pos
            pygame.draw.rect(canvas, box.color, pygame.Rect(box_x * window_size_factor + window_size_factor//4, box_y * window_size_factor+ window_size_factor//4, window_size_factor//2, window_size_factor//2))

        for i in range(1, self.width+1):
            pygame.draw.line(canvas, (0, 0, 0), (0, i * window_size_factor), (window_width, i * window_size_factor))
            pygame.draw.line(canvas, (0, 0, 0), (i * window_size_factor, 0), (i * window_size_factor, window_height))
            
        if return_array:
            frame = pygame.surfarray.array3d(canvas)
            return np.transpose(frame, (1, 0, 2))
            
        if self.window is not None:
            self.window.blit(canvas, canvas.get_rect())
            pygame.event.pump()
            pygame.display.flip()
            self.clock.tick(self.metadata["render_fps"])

    def get_action_labels(self, action_list):
        return [self.action_label[action] for action in action_list]
    
    def get_action_label(self, action):
        return self.action_label[action]

    def terminal(self):
        return all([box.terminal() for box in self.boxes])
    
    def close(self):
        if self.window is not None:
            pygame.quit()
            self.window = None
            self.clock = None