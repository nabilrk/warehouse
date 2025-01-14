import random

class Agent:
    """An agent with fixed initial wealth."""
    def __init__(self, unique_id, model, loadtype=None):
        self.unique_id = unique_id
        self.model = model
        self.agenttype = "Worker"
        self.loadtype = loadtype
        self.color = "blue"
        self.layer = 1
        self.radius = 0.5
        self.start_pos = None
        self.pos = self.start_pos
        self.collision = False
        # flag for tracking if agent reach box; used for giving reward once
        self.found = [False] * self.model.get_num_objects()
        self.statistics = [0]*self.model.get_num_actions()
        self.episodic_length = 0
        self.episodic_return = 0.0
        self.timestep = 0

    def sample(self):
        action = random.choice(self.model.get_action_space())
        return action
    
    def optimal_(self):
        action_space = self.model.get_action_space()
        (px,py) = self.pos
        (ox,oy) = self.model.objects[self.loadtype].pos
        (gx,gy) = self.model.goal.pos
        if self.model.phase == 0:
            (tx,ty) = (ox,oy)
            if px < tx:
                action = 3
            elif px > tx:
                action = 2
            elif py < ty:
                action  = 0
            elif py > ty:
                action = 1
            else:
                action = 0
        elif self.model.phase == 1:
            (tx,ty) = (gx,gy)
            if self.has_object() and not self.model.objects[self.loadtype].lift_off():
                action = 4
            elif px < tx:
                action = 3
            elif px > tx:
                action = 2
            elif py < ty:
                action  = 0
            elif py > ty:
                action = 1
            else:
                action = 0
        else:
            raise Exception("Phase not set")
        return action

    def get_new_position(self, action):
        x,y = self.pos
        new_pos = self.pos
        # up
        if action == 0:
            new_pos =  x,y+1
        # down
        elif action == 1:
            new_pos =  x,y-1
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

    def assign_box(self):
        for i, obj in enumerate(self.model.objects):
            if obj.pos == self.pos:
                self.loadtype = i
                break

    # return True if agent is in the same location as any box
    def colocated(self, pos):
        return any([obj.pos == pos for obj in self.model.objects])
    
    # moves the agent
    def step(self, action):
        self.collision = False
        self.timestep += 1
        if self.loadtype != None and self.model.objects[self.loadtype].pos == self.pos:
            self.model.objects[self.loadtype].step(action)
            self.statistics[action] += 1
        self.move(action)


    def advance(self):
        if self.loadtype == None and self.colocated(self.pos):
            self.assign_box()
        state = self.get_percept()
        reward = self.get_reward()
        status = self.get_status()
        # toggle the found flag for corresponding object if agent is colocated with object
        if self.loadtype != None and self.model.objects[self.loadtype].pos == self.pos:
            self.found[self.loadtype] = True
        self.episodic_length += 1
        self.episodic_return += reward
        term = self.timestep >= self.model.max_cycle
        info = self.get_info()
        return state,reward,status,term,info

    def get_reward(self):
        reward = None
        # if self.loadtype != None:
        #     reward = 25.0
        # if self.loadtype != None and not self.found[self.loadtype] and self.model.objects[self.loadtype].pos == self.pos:
        #     reward = 0.5
        # elif self.loadtype != None and not self.model.objects[self.loadtype].moved and self.model.objects[self.loadtype].pos == self.model.goal.pos:
        #     reward = 1.0
        if self.loadtype != None and self.model.objects[self.loadtype].pos == self.model.goal.pos:
            reward = 1.0
        elif self.collision:
            reward = -0.05
        else:
            reward = -0.01
        return reward

    def other_agents(self, pos):
        contents = self.model.grid.get_cell_list_contents(pos)
        cond = False
        for ct in contents:
            if ct.agenttype == "Worker":
                cond = True
        return cond

    def get_observation_po(self):
        (px,py) = self.pos
        # (ox,oy) = self.model.objects[self.loadtype].pos

        obj_positions = [p for obj in self.model.objects for p in obj.pos]

        (gx,gy) = self.model.goal.pos
        obs = [px,py] + obj_positions + [gx,gy]
        if self.loadtype != None and self.model.objects[self.loadtype].lifted:
            obs += [1,0]
        else:
            obs += [0,1]
        # if self.loadtype != None and self.model.objects[self.loadtype].lifted:
        #    obs = [px,py] + obj_positions + [gx,gy]
        # else:
        #    obs = [-px,-py] + obj_positions + [gx,gy]
        # print(obs)
        # print(self.model.num_agents)
        # print(self.model.num_objects)
        # print(self.model.env_mode)
        # print(len(obs))
        # print(self.model.state_space_size)
        assert(len(obs) == self.model.state_space_size)
        return [float(n) for n in obs]

    # fully observable
    def get_observation_fo(self):
        hivegrid = self.model.grid
        s = []
        for i in range(hivegrid.width):
            for j in range(hivegrid.height):
                p = (i,j)
                # goal = 2
                # if self.model.goal.pos == p:
                #     s.append(2.0)
                # obstacle = 3
                if self.colocated(p):
                    s.append(3.0)
                # self = 1
                elif self.pos == p:
                    s.append(1.0)
                # other agent = 1
                elif self.other_agents(p):
                    s.append(-1.0)
                # empty cells
                else:
                    s.append(0.0)
        if self.loadtype != None and self.model.objects[self.loadtype].lifted:
           s.append(1.0)
        else:
           s.append(-1.0)
        assert(len(s) == self.model.state_space_size)
        return s

    def get_observation(self):
        if self.model.env_mode == 0:
            obs = self.get_observation_fo()
        elif self.model.env_mode == 1:
            obs = self.get_observation_po()
        elif self.model.env_mode == 2:
            obs = self.get_observation_comm()
        else:
            raise Exception("ERROR: Invalid environment mode")
        return obs

    def get_percept(self):
        percept = self.get_observation()
        return percept

    def get_status(self):
        # goal_reached = self.loadtype != None and self.model.objects[self.loadtype].pos == self.model.goal.pos
        goal_reached = all([obj.terminal() for obj in self.model.objects])
        # fail condition - agent moved to the box but moved away
        object_lost = self.loadtype != None and self.found[self.loadtype] and self.pos != self.model.objects[self.loadtype].pos
        # print(object_lost)
        return goal_reached or object_lost

    def reset(self):
        self.found = [False] * self.model.get_num_objects()
        self.loadtype = None
        reward = 0.0
        status = False
        if self.model.pos_mode == 0:
            new_pos = self.start_pos
        else:
            new_pos = self.model.get_random_cell()
        self.model.grid.move(self, new_pos)
        self.episodic_length = 0
        self.episodic_return = 0.0
        self.timestep = 0
        term = False
        info = self.get_info()
        return self.get_percept(), reward, status, term, info
    
    def get_info(self):
        box = self.model.objects[self.loadtype] if self.loadtype != None else None
        return {"pos": self.pos, "episodic_length": self.episodic_length, "episodic_return": self.episodic_return, "statistics": self.statistics, "timestep": self.timestep, "box": (box.pos,box.action_count,box.lifted) if box is not None else None}

    def __str__(self):
        output = f"{self.agenttype} {self.unique_id}"
        return output
    
    def get_statistics(self):
        return self.statistics