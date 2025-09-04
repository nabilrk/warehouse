import random

class Agent:
    """An agent with fixed initial wealth."""
    def __init__(self, unique_id, model):
        self.unique_id = unique_id
        self.model = model
        self.color = "blue"
        self.radius = 0.5
        # if self.unique_id % 2 == 0:
        #     self.pos = (0,self.model.height-1)
        # else:
        #     self.pos = (self.model.width-1,0)
        self.pos = self.model.get_random_cell()
        self.model.grid.place(self, self.pos)
        self.start_pos = self.pos
        self.collision = False
        self.statistics = [0]*self.model.num_actions
        self.episodic_length = 0
        self.episodic_return = 0.0
        self.goal_reached = False
        self.timestep = 0
        self.box = None
        self.found = False

    def sample(self):
        action = random.choice(self.model.get_action_space())
        return action
    
    # when agent is away from the box get to the box
    # when agent is at the box and box is not lifted, lift the box
    def suboptimal(self):
        x,y = self.pos
        bx, by = self.model.boxes[0].pos
        gx,gy = self.model.goal.pos
        box = self.get_box_at_pos()
        if x < bx:
            return 3
        elif x > bx:
            return 2
        elif y < by:
            return 1
        elif y > by:
            return 0
        elif box is not None:
            if not box.lifted:
                return 5
            elif x < gx:
                return self.sample()
            elif x > gx:
                return self.sample()
            elif y < gy:
                return self.sample()
            elif y > gy:
                return self.sample()
        return 4
    
    def optimal(self):
        x,y = self.pos
        bx, by = self.model.boxes[0].pos
        gx,gy = self.model.goal.pos
        box = self.get_box_at_pos()
        if x < bx:
            return 3
        elif x > bx:
            return 2
        elif y < by:
            return 1
        elif y > by:
            return 0
        elif box is not None:
            if not box.lifted:
                return 5
            elif x < gx:
                return 3
            elif x > gx:
                return 2
            elif y < gy:
                return 1
            elif y > gy:
                return 0
        return 4
    
    def optimal_nobox(self):
        x,y = self.pos
        gx,gy = self.model.goal.pos
        if x < gx:
            return 3
        elif x > gx:
            return 2
        elif y < gy:
            return 1
        elif y > gy:
            return 0
        else:
            return 4
    
    def get_new_position(self, action):
        x,y = self.pos
        dx,dy = self.model.motion[action]
        new_pos = x+dx, y+dy
        if self.model.grid.out_of_bounds(new_pos):
            new_pos = self.pos
            self.collision = True
        elif action == 4 or action == 5:
            self.moved = False
        else:
            self.moved = True
        return new_pos

    def move(self, action):
        new_position = self.get_new_position(action)
        self.model.grid.move(self, new_position)

    def step(self, action):
        self.collision = False
        self.timestep += 1
        self.statistics[action] += 1
        if self.box is not None and self.box.pos == self.pos:
            self.box.step(action)
        self.move(action)
    
    def advance(self):
        if self.box is None: self.box = self.get_box_at_pos()
        observation = self.get_observation()
        reward = self.get_reward()
        status = self.get_status()
        self.episodic_length += 1
        self.episodic_return += reward
        term = self.timestep >= self.model.max_cycle
        info = self.get_info()
        if self.box is not None: self.found = True
        return observation, reward, status, term, info

    def get_reward(self):
        if self.box is not None and self.box.pos == self.model.goal.pos:
            reward = 1.0
        # elif self.box is not None and self.box.lifted:
        #     reward = 0.5
        elif self.collision:
            reward = -0.05
        else:
            reward = -0.01
        return reward
    
    def get_observation(self):
        agent_pos = tuple(item for agent in self.model.agents for item in agent.pos)
        box_pos = tuple(item for box in self.model.boxes for item in box.pos)
        observation = agent_pos + box_pos + self.model.goal.pos
        if self.box is not None and self.box.lifted:
            observation += (1,)
        else:
            observation += (0,)
        assert(len(observation) == self.model.state_space_size)
        return [float(obs) for obs in observation]
    
    def get_observation_(self):
        padding_size = (self.model.max_boxes-self.model.num_boxes) * 2
        box_pos = tuple(item for box in self.model.boxes for item in box.pos)
        padding = (0,) * padding_size
        observation = self.pos + box_pos + padding
        if self.box is not None and self.box.lifted:
            observation += (1,)
        else:
            observation += (0,)
        assert(len(observation) == self.model.state_space_size)
        # print(observation)
        return [float(obs) for obs in observation]

    def get_status(self):
        return self.box is not None and self.box.pos == self.model.goal.pos
        # if self.model.num_boxes == 0:
        #     return self.pos == self.model.goal.pos
        # else:
        #     box_lost = self.box is not None and self.found and self.box.pos != self.pos
        #     return self.model.terminal() or box_lost
    
    def get_info(self):
        return {"pos": self.pos, "episodic_length": self.episodic_length, "episodic_return": self.episodic_return, "statistics": self.statistics, "timestep": self.timestep, "box": (self.box.pos,self.box.action_count,self.box.lifted) if self.box is not None else None, "found": self.found}
    
    def reset(self):
        self.timestep = 0
        if self.model.pos_mode == 0:
            self.model.grid.move(self, self.start_pos)
        else:
            self.model.grid.move(self, self.model.get_random_cell())
        self.episodic_length = 0
        self.episodic_return = 0.0
        # self.box = None
        self.found = False
        self.goal_reached = False
        return self.get_observation(), 0.0, False, False, self.get_info()
    
    
    def get_box_at_pos(self):
        for box in self.model.boxes:
            if box.pos == self.pos:
                return box
        return None