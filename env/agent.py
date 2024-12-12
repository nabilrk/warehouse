import random

class Agent:
    """An agent with fixed initial wealth."""
    def __init__(self, unique_id, model):
        self.unique_id = unique_id
        self.model = model
        self.color = "blue"
        self.radius = 0.5
        self.start_pos = None
        self.pos = self.start_pos
        self.collision = False
        self.statistics = [0]*self.model.get_num_actions()

    def sample(self):
        action = random.choice(self.model.get_action_space())
        return action
    
    def get_new_position(self, action):
        x,y = self.pos
        new_pos = self.pos
        # up
        if action == 0:
            new_pos =  x,y-1
        # down
        elif action == 1:
            new_pos =  x,y+1
        # left
        elif action == 2:
            new_pos =  x-1,y
        # right
        elif action == 3:
            new_pos =  x+1,y
        # pick
        elif action > 3:
            new_pos =  x,y
        else:
            raise Exception("ERROR: Invalid action")
        if self.model.grid.out_of_bounds(new_pos):
            new_pos = self.pos
            self.collision = True
        return new_pos

    def move(self, action):
        new_position = self.get_new_position(action)
        self.model.grid.move(self, new_position)

    # moves the agent
    def step(self, action):
        self.collision = False
        self.statistics[action] += 1
        self.move(action)
        return self.get_observation(),self.get_reward(),self.get_status()

    def get_reward(self):
        if self.terminal():
            reward = 1.0
        elif self.collision:
            reward = -0.05
        else:
            reward = -0.01
        return reward

    def get_observation(self):
        obs = self.pos + self.model.goal.pos
        assert(len(obs) == self.model.state_space_size)
        return [float(n) for n in obs]

    def get_status(self):
        return self.pos == self.model.goal.pos

    def reset(self):
        new_pos = self.start_pos
        self.model.grid.move(self, new_pos)
        return self.get_observation(), 0.0, False
    
    def __str__(self):
        output = f"{self.agenttype} {self.unique_id}"
        return output
    
    def get_statistics(self):
        return self.statistics
    
    def terminal(self):
        return self.pos == self.model.goal.pos