# import random as r
class Box:
    def __init__(self, unique_id, model):
        self.unique_id = unique_id
        # self.tag_id = r.randrange(model.num_agents)
        self.tag_id = 0
        self.model = model
        self.color = "black"
        self.radius = 0.75
        self.pos = self.model.get_random_cell()
        self.model.grid.place(self, self.pos)

    def reset(self):
        # self.pos = self.model.get_random_cell()
        self.model.grid.move(self, self.model.get_random_cell())