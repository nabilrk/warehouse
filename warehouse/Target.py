class Target:
    def __init__(self, unique_id, model, pos):
        self.unique_id = unique_id
        self.pos = pos
        self.model = model
        self.agenttype = "Target"
        self.color = "lime"
        self.reward = 10
        self.layer = 0
        self.radius = 0.75

    def reset(self):
        if self.model.pos_mode == 3:
            new_pos = self.model.get_random_cell()
            self.model.grid.move_agent(self, new_pos)

    def __repr__(self):
        output = f"T"
        return output