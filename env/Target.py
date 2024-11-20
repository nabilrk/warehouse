# Target.py
# Nabil Khan
# September 20, 2021

# Represents a target in the environment

from mesa import Agent

class Target(Agent):
    def __init__(self, unique_id, model):
        super().__init__(unique_id, model)
        # self.unique_id, self.model = unique_id, model
        self.agenttype = "Target"
        self.color = "lime"
        self.reward = 10
        self.layer = 0
        self.radius = 0.75

    def reset(self):
        if self.model.pos_mode == 3:
            new_pos = self.model.get_random_cell()
            self.model.grid.move_agent(self, new_pos)

    # def target_reached(self, agent):
    #     ax, ay = agent.pos
    #     tx, ty = self.pos
    #     return ax == tx and ay == ty
