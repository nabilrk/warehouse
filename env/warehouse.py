from pettingzoo import ParallelEnv
from env.grid import Grid
import pygame
from env.agent import Agent
from env.target import Target
from env.box import Box
from env.scheduler import Scheduler
import matplotlib.pyplot as plt
import numpy as np
import random


class Warehouse(ParallelEnv):
    # pos_mode = 0 all fixed
    # pos_mode = 1 agent initial position is random
    # pos_mode = 2 agent and obstacle initial position is random
    # pos_mode = 3 agent, obstacle and target position is random
    # env_mode = 0 fully observable environment
    # env_mode = 1 partially observable environment
    # env_mode = 2 partially observable environment with communication
    metadata = {'render.modes': ['human', 'rgb_array'], 'render_fps': 4}

    def __init__(self,num_agents=2,num_objects=1,width=3,height=3,pos_mode=1,env_mode=1, min_helpers=2, max_cycle=100):
        self.agents = [f"agent_{i}" for i in range(num_agents)]
        self.possible_agents = self.agents[:]
        self.width = width
        self.height = height
        self.pos_mode = pos_mode
        self.env_mode = env_mode
        self.render_mode = 'human'
        self.train = True
        if env_mode == 0: # state space size for fully observable environment
            self.state_space_size = self.width*self.height + 1
            # self.state_space_size = 5
        elif env_mode == 1: # state space size for partially observable environment
            self.state_space_size = num_objects*2+6
        else: # state space size for partially observable environment
            self.state_space_size = num_agents*2+4
        self.running = True
        
        self.num_objects = num_objects
        self.min_helpers = min_helpers
        self.max_cycle = max_cycle
        self.action_label = {0: "up", 1: "down", 2: "left", 3: "right", 4: "lift", 5: "stay"}
        self.env_label = {0: "Fully observable", 1: "Partially observable no communication", 2: "Partially observable with communication"}
        self.pos_label = {0: "Initial location fixed for agent, box and goal", 1: "Random initial location for agent only", 
                          2: "Random initial location for agent and obstacle only", 3: "Random initial location for agent, obstacle and target"}
        self.num_actions = len(self.get_action_space())
        self.grid = Grid(width, height)
        self.schedule = Scheduler(self)
        # self.agents = self.schedule.agents
        self.yticks = np.arange(-0.5, height+0.5, 1)
        self.xticks = np.arange(-0.5, width+0.5, 1)
        self.objects = []
        self.phase_completed = False
        self.wait = False
        self.num_episodes = 0

        # place goals
        ga = Target(0, self)
        if self.pos_mode == 3:
            random.seed(None)
            x,y = self.get_random_cell()
        else:
            x,y = (self.width//2, self.height//2)
        self.grid.place(ga, (x, y))
        ga.pos = (x, y)
        self.goal = ga

        if self.pos_mode in [0,1]:
            random.seed(3)
        else:
            random.seed(None)
        # place objects
        for i in range(self.num_objects):
            oa = Box(i, self, min_helpers)
            # oa.start_pos = self.get_random_cell(False, True)
            oa.start_pos = self.get_random_cell()
            self.grid.place(oa,oa.start_pos)
            self.objects.append(oa)
        random.seed(None)

        # place agents
        if self.pos_mode == 0:
            random.seed(10)
        else:
            random.seed(None)

        for i in range(self.num_agents):
            ba = Agent(i,self)
            ba.start_pos = self.get_random_cell()
            # ba.start_pos =  (self.width//2, self.height//2)
            self.schedule.add(ba)
            self.grid.place(ba,ba.start_pos)

    def get_random_cell(self, edge=False, exclude_target=False):
        if edge:
            x = random.choice([0, self.width-1])
            y = random.choice([0, self.height-1])
        else:
            x = random.randrange(self.width)
            y = random.randrange(self.height)
        if exclude_target and (x,y) == self.goal.pos:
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
        truncations = []
        infos = []
        for state in state_list:
            observation,reward,done,truncation,info = state
            observations.append(observation)
            rewards.append(reward)
            dones.append(done)
            truncations.append(truncation)
            infos.append(info)
            condition = condition and done
        self.phase_completed = condition
        return observations, rewards, dones, truncations, infos

    def reset(self, full_reset=True):
        self.agents = self.possible_agents[:]
        self.num_episodes += 1
        self.phase_completed = False
        state_list = self.schedule.reset()
        observations = []
        rewards = []
        dones = []
        truncations = []
        infos = []
        for state in state_list:
            observation,reward,done,truncation,info = state
            observations.append(observation)
            rewards.append(reward)
            dones.append(done)
            truncations.append(truncation)
            infos.append(info)
        return observations, rewards, dones, truncations, infos

    def render(self, mode='human'):
        if self.render_mode == 'human':
            self._render_frame()
        elif self.render_mode == 'rgb_array':
            self._render()
            # self.grid.render()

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
        tx, ty = self.goal.pos
        pygame.draw.rect(canvas, self.goal.color, pygame.Rect(tx * window_size_factor, ty * window_size_factor, window_size_factor, window_size_factor))

        # draw agents
        for agent in self.schedule.agents:
            # agent = self.agent_collection[agent_id]
            agent_x, agent_y = agent.pos
            # pygame.draw.circle(canvas, agent.color, agent.center(), agent.radius)
            pygame.draw.circle(canvas, agent.color, (agent_x * window_size_factor + window_size_factor // 2, agent_y * window_size_factor + window_size_factor // 2), min(window_size_factor, window_size_factor) // 3)
 
        # draw box as small brown rectangle
        for box in self.objects:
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

    def _render(self,title='',msg='',save='default.png',figname='default.png'):
        plt.clf()
        ax = plt.gca()
        agents = []
        colors = []
        for agent in self.schedule.agents:
            agents.append(agent.pos)
            colors.append(agent.color)
        mx = np.matrix(agents)
        area = np.pi*(7)**2  # 15 point radii
        if(np.size(agents,1)>0):
            plt.scatter(np.array(mx[:,0]), np.array(mx[:,1]),s=area*1.5, c=colors, alpha=1.0)
        (x,y) = self.goal.pos
        plt.scatter(x,y,s=area*2.0, c=self.goal.color,alpha=1.0,marker="+")

        object_positions = []
        object_colors = []
        for object in self.objects:
            object_positions.append(object.pos)
            object_colors.append(object.color)
        mx = np.matrix(object_positions)
        area = np.pi*(7)**2
        if(np.size(object_positions,1)>0):
            plt.scatter(np.array(mx[:,0]), np.array(mx[:,1]),s=area*1.0, c=object_colors, alpha=1.0,marker="s")
        ax.set_yticks(self.yticks, minor=True)
        ax.set_xticks(self.xticks, minor=True)
        plt.grid(which='minor')
        plt.ylim(-0.5,self.height-0.5)
        plt.xlim(-0.5,self.width-0.5)
        plt.title(title)
        plt.text(0.5, 0.5, msg, horizontalalignment='center', verticalalignment='center', transform=ax.transAxes)
        plt.pause(0.1)
        if self.wait:
            plt.waitforbuttonpress()
        # if save:
        #     plt.savefig(figname)
        # plt.show()

    def set_wait(self, wait):
        self.wait = wait

    def get_agents(self):
        return self.schedule.agents
    
    def get_objects(self):
        return self.objects
    
    def get_num_agents(self):
        return self.num_agents
    
    def get_num_objects(self):
        return self.num_objects
    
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
        print(f"Number of agents: {self.num_agents}, Number of objects: {self.num_objects}")
        print(f"width: {self.width}, height: {self.height}")

    def __str__(self):
        output = self.env_label[self.env_mode] + "\n"
        output += self.pos_label[self.pos_mode] + "\n"
        output += f"number of agents: {self.num_agents}\n"
        output += f"number of objects: {self.num_objects}\n"
        output += f"minimum number of agents needed to move box: {self.min_helpers}\n"
        output += f"width: {self.width} height: {self.height}\n"
        return output
    
    def __repr__(self):
        return self.__str__()
    
    def goal_reached(self):
        return self.schedule.goal_reached()