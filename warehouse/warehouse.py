from pettingzoo import ParallelEnv
# from mesa.space import MultiGrid
from warehouse.Agent import Agent
from warehouse.Target import Target
from warehouse.Box import Box
# from warehouse.Grid import Grid
from mesa.space import MultiGrid
from warehouse.Scheduler import Scheduler
import numpy as np
import random
import pygame
import torch

class Warehouse(ParallelEnv):
    metadata = {
        "name": "warehouse_v0",
        "render_modes": ["human", "rgb_array"],
        "render_fps": 4
    }
    # pos_mode = 0 all fixed
    # pos_mode = 1 agent initial position is random
    # pos_mode = 2 agent and obstacle initial position is random
    # pos_mode = 3 agent, obstacle and target position is random
    # env_mode = 0 fully observable environment
    # env_mode = 1 partially observable environment
    # env_mode = 2 partially observable environment with communication

    def __init__(self,n_agents=2,n_boxes=1,width=3,height=3,pos_mode=1,env_mode=2, min_helpers=2, render_mode='human', fps=4):
        self.width = width
        self.height = height
        self.pos_mode = pos_mode
        self.env_mode = env_mode
        self.train = True
        if env_mode == 0: # state space size for fully observable environment
            self.state_space_size = self.width*self.height + 1
            # self.state_space_size = 5
        elif env_mode == 1: # state space size for partially observable environment
            self.state_space_size = n_boxes*2+6
        else: # state space size for partially observable environment
            self.state_space_size = n_agents*2+4
        self.running = True
        self.n_agents = n_agents
        self.n_boxes = n_boxes
        self.min_helpers = min_helpers
        self.action_label = {0: "up", 1: "down", 2: "left", 3: "right", 4: "lift", 5: "stay"}
        self.env_label = {0: "Fully observable", 1: "Partially observable no communication", 2: "Partially observable with communication"}
        self.pos_label = {0: "Initial location fixed for agent, box and goal", 1: "Random initial location for agent only", 
                          2: "Random initial location for agent and obstacle only", 3: "Random initial location for agent, obstacle and target"}
        self.num_actions = len(self.get_action_space())
        self.grid = MultiGrid(width, height, False)
        self.schedule = Scheduler(self)
        self.yticks = np.arange(-0.5, height+0.5, 1)
        self.xticks = np.arange(-0.5, width+0.5, 1)
        self.boxes = []
        self.agents = []
        self.phase_completed = False
        self.wait = False
        self.num_episodes = 0
        self.render_mode = render_mode
        self.metadata["render_fps"] = fps

        # place target
        if self.pos_mode == 3:
            random.seed(None)
            x,y = self.get_random_cell()
        else:
            x,y = (self.width//2, self.height//2)
        self.target = Target(0, self, (x,y))
        self.grid.place_agent(self.target, (x, y))

        if self.pos_mode in [0,1]:
            random.seed(3)
        else:
            random.seed(None)
        # place boxes
        for i in range(self.n_boxes):
            # oa.start_pos = self.get_random_cell(False, True)
            pos = self.get_random_cell()
            box = Box(i, self, pos, min_helpers)
            self.grid.place_agent(box,pos)
            self.boxes.append(box)
        random.seed(None)

        # place agents
        if self.pos_mode == 0:
            random.seed(10)
        else:
            random.seed(None)

        for i in range(self.n_agents):
            pos = self.get_random_cell()
            agent = Agent(i,self,pos)
            # ba.start_pos =  (self.width//2, self.height//2)
            self.agents.append(agent)
            self.grid.place_agent(agent,pos)

    def get_random_cell(self, edge=False, exclude_target=False):
        if edge:
            x = random.choice([0, self.width-1])
            y = random.choice([0, self.height-1])
        else:
            x = random.randrange(self.width)
            y = random.randrange(self.height)
        if exclude_target and (x,y) == self.target.pos:
            x, y = self.get_random_cell()
        return x,y

    def sample(self):
        return self.schedule.sample()

    def optimal(self):
        return self.schedule.optimal()

    def react(self):
        return self.schedule.react()

    def terminal(self):
        return self.schedule.terminal()

    def step(self, action_list):
        state_list = self.schedule.step(action_list)
        condition = True
        observations = []
        rewards = []
        dones = []
        for state in state_list:
            observation,reward,done = state
            observations.append(observation)
            rewards.append(reward)
            dones.append(done)
            condition = condition and done
        self.phase_completed = condition
        return observations, rewards, dones

    def reset(self, full_reset=True):
        self.num_episodes += 1
        self.phase_completed = False
        state_list = self.schedule.reset()
        observations = []
        rewards = []
        dones = []
        for state in state_list:
            observation,reward,done = state
            observations.append(observation)
            rewards.append(reward)
            dones.append(done)
        return observations, rewards, dones

    def render(self, mode='human'):
        if self.render_mode == 'human':
            self._render_frame()
        elif self.render_mode == 'rgb_array':
            self.grid.render()


    def _render_frame(self):
        window_size_factor = 64
        window_height, window_width = self.height * window_size_factor, self.width * window_size_factor
        pygame.init()
        pygame.display.init()
        self.window = pygame.display.set_mode((window_width, window_height))
        self.clock = pygame.time.Clock()
        canvas = pygame.Surface((window_width, window_height))
        canvas.fill((255, 255, 255))
        # window_size_factor, window_size_factor = window_height // self.height, window_width // self.width
        # draw target
        tx, ty = self.target.pos
        pygame.draw.rect(canvas, self.target.color, pygame.Rect(tx * window_size_factor, ty * window_size_factor, window_size_factor, window_size_factor))

        # draw agents
        for agent in self.agents:
            # agent = self.agent_collection[agent_id]
            agent_x, agent_y = agent.pos
            pygame.draw.circle(canvas, agent.color, agent.center(), agent.radius)
 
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
        pygame.display.update()
        self.clock.tick(self.metadata["render_fps"])

    def set_wait(self, wait):
        self.wait = wait

    def get_agents(self):
        return self.schedule.agents
    
    def get_boxes(self):
        return self.boxes
    
    def get_num_agents(self):
        return self.n_agents
    
    def get_num_boxes(self):
        return self.num_boxes
    
    def get_statistics(self):
        return self.schedule.get_statistics()

    def colocated(self):
        return self.schedule.colocated()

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
    
    def get_lift_count(self):
        return self.schedule.get_lift_count()

    def print_summary(self):
        print(self.env_label[self.env_mode])
        print(f"Number of agents: {self.n_agents}, Number of objects: {self.n_boxes}")
        print(f"width: {self.width}, height: {self.height}")

    def __str__(self):
        output = self.env_label[self.env_mode] + "\n"
        output += self.pos_label[self.pos_mode] + "\n"
        output += f"number of agents: {self.n_agents}\n"
        output += f"number of objects: {self.n_boxes}\n"
        output += f"minimum number of agents needed to move box: {self.min_helpers}\n"
        output += f"width: {self.width} height: {self.height}\n"
        return output
    
    def __repr__(self):
        return self.__str__()
    
    def goal_reached(self):
        return self.schedule.goal_reached()