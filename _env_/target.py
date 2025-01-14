class Target:
    def __init__(self, unique_id, model):
        self.unique_id = unique_id
        self.model = model
        self.color = "lime"
        self.radius = 0.75
        # self.pos = self.model.width-1, self.model.height-1
        self.pos = self.model.width//2, self.model.height//2
        self.model.grid.place(self, self.pos)