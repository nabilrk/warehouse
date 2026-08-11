class Box:
    def __init__(self, unique_id, model):
        self.unique_id = unique_id
        self.model = model
        self.color = "orange"
        self.radius = 0.5
        self.pos = self.model.get_random_cell()
        self.delivered = False
        self.model.grid.place(self, self.pos)
