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