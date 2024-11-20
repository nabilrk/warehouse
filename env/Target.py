class Target:
    def __init__(self, unique_id, model):
        self.unique_id = unique_id
        self.model = model
        self.agenttype = "Target"
        self.color = "lime"
        self.reward = 10
        self.layer = 0
        self.radius = 0.75
        self.pos = None

    def reset(self):
        if self.model.pos_mode == 3:
            new_pos = self.model.get_random_cell()
            self.model.grid.move_agent(self, new_pos)

    # def target_reached(self, agent):
    #     ax, ay = agent.pos
    #     tx, ty = self.pos
    #     return ax == tx and ay == ty
