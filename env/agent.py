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
        self.statistics = [0]*self.model.get_num_actions()
        self.episodic_length = 0
        self.episodic_return = 0.0
        self.goal_reached = False
        self.moved = False
        self.timestep = 0
        self.just_delivered_box = False

    def sample(self):
        action = random.choice(self.model.get_action_space())
        return action
    
    def optimal(self):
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
        # stay
        elif action == 4:
            new_pos =  x,y
        else:
            raise Exception("ERROR: Invalid action")
        if self.model.grid.out_of_bounds(new_pos):
            new_pos = self.pos
            self.collision = True
        elif action == 4:
            self.moved = False
        else:
            self.moved = True
        return new_pos

    def move(self, action):
        carried_box = None
        for box in self.model.boxes:
            if self.pos == box.pos:
                carried_box = box
                break
                
        new_position = self.get_new_position(action)
        self.model.grid.move(self, new_position)
        
        if carried_box:
            self.model.grid.move(carried_box, self.pos)
            if carried_box.pos == self.model.goal.pos and not carried_box.delivered:
                carried_box.delivered = True
                self.just_delivered_box = True

    # moves the agent
    def step(self, action):
        self.action = action
        self.collision = False
        self.timestep += 1
        self.statistics[action] += 1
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
        reward = 0.0
        if self.terminal() and not self.goal_reached:
            reward += 1.0
            self.goal_reached = True
        
        if self.just_delivered_box:
            reward += 1.0 / self.model.num_objects
            self.just_delivered_box = False
            
        if not self.terminal():
            if self.collision:
                reward -= 0.05
            elif self.moved:
                reward -= 0.005
        
        return reward

    def get_reward2(self):
        if self.terminal() and not self.goal_reached:
            reward = 1.0
            self.goal_reached = True
        elif self.collision:
            reward = -0.25
        elif self.moved:
            reward = -0.125
        else:
            reward = 0.0
        return reward

    def get_observation(self):
        obs = list(self.pos)
        for box in self.model.boxes:
            obs.extend(list(box.pos))
        obs.extend(list(self.model.goal.pos))
        assert(len(obs) == self.model.state_space_size)
        return [float(n) for n in obs]

    def get_status(self):
        return all(box.pos == self.model.goal.pos for box in self.model.boxes)
    
    def get_info(self):
        return self.episodic_length, self.episodic_return
    
    def reset(self):
        self.timestep = 0
        self.moved = False
        self.goal_reached = False
        self.model.grid.move(self, self.model.get_random_cell())
        self.episodic_length = 0
        self.episodic_return = 0.0
        return self.get_observation(), 0.0, False, False, self.get_info()
    
    def __str__(self):
        output = f"{self.agenttype} {self.unique_id}"
        return output
    
    def get_statistics(self):
        # return {"actions":self.statistics,"episodic_length":self.episodic_length,"episodic_return":self.episodic_return}
        return self.statistics
    
    def terminal(self):
        return all(box.pos == self.model.goal.pos for box in self.model.boxes)