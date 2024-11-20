class Box:
    def __init__(self,unique_id,model,pos,min_helpers):
        self.unique_id = unique_id
        self.model = model
        self.pos = pos
        self.start_pos = pos
        self.agenttype = "box"
        self.color = "chocolate"
        self.reward = 0
        self.layer = 0
        self.radius = 0.5
        self.min_helpers = min_helpers
        self.num_helpers = 0
        # action count keeps track of all the actions on the object from the agents
        self.action_count = [0] * self.model.get_num_actions()
        self.lifted = False
        self.lift_count = 0
        # flags for ensuring that agent
        self.moved = False

    def reset_action_count(self):
        '''Resets the action count for the object after each step/advance function call sequence'''
        for i in range(len(self.action_count)):
            self.action_count[i] = 0

    def reset(self):
        self.moved = False
        self.lifted = False
        self.color = "chocolate"
        if self.model.pos_mode == 0 or self.model.pos_mode == 1:
            new_pos = self.start_pos
        else:
            new_pos = self.model.get_random_cell()
        self.model.grid.move_agent(self, new_pos)
        # self.pos = new_pos

    # step function is invoked by the agent's step function
    def step(self, action):
        self.action_count[action] += 1

    def advance(self):
        max_action_count = max(self.action_count)
        if max_action_count == self.min_helpers:
            action = self.action_count.index(self.min_helpers)
            if action == 4 and not self.lifted:
                self.lifted = True
                self.lift_count += 1
                self.color = "tan"
            elif self.lifted:
                self.move(action)
                # if self.terminal():
                #     self.moved = True
        elif max_action_count == 0:
            pass
        else:
            self.lifted = False
            self.color = "chocolate"
        self.reset_action_count()

    def get_new_position(self, action):
        x,y = self.pos
        new_pos = self.pos
        if action == 0:
            new_pos =  x,y-1
        elif action == 1: # down
            new_pos =  x,y+1
        # left
        elif action == 2:
            new_pos =  x-1,y
        # right
        elif action == 3:
            new_pos =  x+1,y
        # lift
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
        if not self.terminal():
            self.model.grid.move_agent(self, new_position)
            # self.pos = new_position

    def terminal(self):
        return self.pos == self.model.target.pos
    
    def get_lift_count(self):
        return self.lift_count
    
    def __str__(self):
        output = f"helper : {self.helper} count: {self.action_count}"
        return output
    
    def __repr__(self):
        output = f"B{self.unique_id}"
        return output