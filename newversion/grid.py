class Grid:
    def __init__(self, width, height):
        self.shape = width, height
        self.space = self.initialize(width, height)

    def initialize(self, width, height):
        space = []
        for i in range(height):
            row = []
            for j in range(width):
                row.append([])
            space.append(row)
        return space
    
    def place(self, entity, pos):
        x, y = pos
        self.space[y][x].append(entity)
        entity.pos = pos

    def remove(self, entity, pos):
        x, y = pos
        if entity in self.space[y][x]:
            self.space[y][x].remove(entity)
        entity.pos = None

    def move(self, entity, new_pos):
        self.remove(entity, entity.pos)
        self.place(entity, new_pos)

    def out_of_bounds(self, pos):
        x, y = pos
        width, height = self.shape
        return x < 0 or x >= width or y < 0 or y >= height
    
    def get_entities(self, pos):
        x, y = pos
        return self.space[y][x]
    
    def is_occupied_by_agent(self, pos):
        entities = self.get_entities(pos)
        return any(type(e).__name__ == "Agent" for e in entities)

    def __str__(self):
        output = ""
        width, height = self.shape
        for i in range(height):
            for j in range(width):
                line = "".join(str(self.space[i][j]))
                output += f"{line:5}"
            output += "\n"
        output += "\n"
        return output