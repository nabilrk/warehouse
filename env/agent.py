import random

class Agent:
    """An agent with fixed initial wealth."""
    def __init__(self, unique_id, model):
        self.unique_id = unique_id
        self.model = model
        self.color = "blue"
        self.radius = 0.5
        self.model.grid.place(self, self.model.get_random_cell())
        self.collision = False
        self.statistics = [0]*self.model.num_actions
        self.episodic_length = 0
        self.episodic_return = 0.0
        self.timestep = 0
        self.box = None

    def sample(self):
        action = random.choice(self.model.get_action_space())
        return action
    
    # to do add lift logic
    def optimal(self):
        x,y = self.pos
        gx,gy = self.model.goal.pos
        box = self.get_box_at_pos(self.pos)
        if x < gx:
            return 3
        elif x > gx:
            return 2
        elif y < gy:
            return 1
        elif y > gy:
            return 0
        elif box is not None and not box.lifted:
            return 5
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
        self.box = self.get_box_at_pos(self.pos)
        if self.box is not None:
            self.box.step(action)
        self.move(action)
        observation = self.get_observation()
        reward = self.get_reward()
        status = self.get_status()
        self.episodic_length += 1
        self.episodic_return += reward
        term = self.timestep >= self.model.max_cycle
        info = self.get_info()
        return observation, reward, status, term, info

    def get_reward(self):
        if self.model.terminal():
            reward = 1.0
        elif self.collision:
            reward = -0.1
        elif self.moved:
            reward = -0.05
        else:
            reward = 0.0
        return reward

    def get_observation(self):
        box_pos = tuple(item for box in self.model.boxes for item in box.pos)
        print(box_pos)
        observation = self.pos + box_pos + self.model.goal.pos
        print(f"observation={observation}")
        assert(len(observation) == self.model.state_space_size)
        return [float(obs) for obs in observation]

    def get_status(self):
        return self.model.terminal()
    
    def get_info(self):
        return self.episodic_length, self.episodic_return, self.statistics
    
    def reset(self):
        self.timestep = 0
        self.model.grid.move(self, self.model.get_random_cell())
        self.episodic_length = 0
        self.episodic_return = 0.0
        return self.get_observation(), 0.0, False, False, self.get_info()
    
    def get_box_at_pos(self, pos):
        for box in self.model.boxes:
            if box.pos == pos:
                return box
        return None