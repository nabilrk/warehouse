class Box:
    def __init__(self, unique_id, model):
        self.unique_id = unique_id
        self.model = model
        self.color = "chocolate"
        self.radius = 0.5
        # self.start_pos = self.model.width//2, self.model.height//2
        self.start_pos = self.model.get_random_cell()
        self.model.grid.place(self, self.start_pos)
        self.num_helpers = 0
        self.action_count = [0] * self.model.num_actions
        self.lifted = False
        self.moved = False
        self.goal_count = 0
        self.lift_count = 0

    def reset(self):
        # self.goal_count = 0
        # self.lift_count = 0
        self.moved = False
        self.lifted = False
        self.color = "chocolate"
        p = self.model.get_random_cell() if self.model.pos_mode == 1 else self.start_pos
        self.model.grid.move(self, p)

    def step(self, action):
        self.action_count[action] += 1

    def advance(self):
        max_action_count = max(self.action_count)
        if max_action_count == self.model.min_helpers:
            action = self.action_count.index(max_action_count)
            if action == 4 and not self.lifted:
                self.lifted = True
                self.color = "tan"
                self.lift_count += 1
            elif self.lifted:
                # print("box moving...")
                self.move(action)
                if self.terminal():
                    self.goal_count += 1
        elif max_action_count == 0:
            pass
        else:
            self.lifted = False
            self.color = "chocolate"
        # self.reset_action_count()

    def reset_action_count(self):
        self.action_count = [0] * self.model.num_actions

    def get_new_position(self, action):
        # print(f"action: {action}")
        x,y = self.pos
        new_pos = self.pos
        dx,dy = self.model.motion[action]
        new_pos = x+dx, y+dy
        if self.model.grid.out_of_bounds(new_pos):
            new_pos = self.pos
        return new_pos

    def move(self, action):
        # print("box moving...")
        # print(f"box pos: {self.pos}")
        # print(f"lifted: {self.lifted}")
        new_position = self.get_new_position(action)
        # print(new_position)
        if not self.terminal():
            self.model.grid.move(self, new_position)
            # print(f"box moved to {self.pos}")
    def terminal(self):
        return self.pos == self.model.goal.pos
    
    def get_info(self):
        output = f"helper : {self.helper} count: {self.action_count}"
        return output
    
    def distance(self):
        tx,ty = self.model.goal.pos
        bx,by = self.pos
        return abs(bx-tx)+abs(by-ty)