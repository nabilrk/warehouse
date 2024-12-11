from mesa.time import SimultaneousActivation
class Scheduler(SimultaneousActivation):
    # def __init__(self, model):
    #     self.model = model
    #     self.time = 0
    #     self.steps = 0

    def step(self,action_list):
        state_list = []
        for i in range(len(action_list)):
            agent = self.model.agents[i]
            action = action_list[i]
            agent.step(action)

        for i in range(self.model.n_boxes):
            self.model.boxes[i].advance()

        for agent in self.model.agents[:]:
            state = agent.advance()
            state_list.append(state)

        self.steps += 1
        self.time += 1
        return state_list
    
    def reset(self):
        for i in range(self.model.n_boxes):
            self.model.boxes[i].reset()
        state_list = []
        self.time = 0
        for agent in self.model.agents[:]:
            state = agent.reset()
            state_list.append(state)
        self.model.target.reset()

        return state_list

    def sample(self):
        actions = []
        for agent in self.agents[:]:
            action = agent.sample()
            actions.append(action)
        return actions

    def optimal(self):
        actions = []
        for agent in self.agents[:]:
            action = agent.optimal()
            actions.append(action)
        return actions

    def react(self):
        actions = []
        for agent in self.agents[:]:
            action = agent.react()
            actions.append(action)
        return actions
    
    def terminal(self):
        conditions = [obj.terminal() for obj in self.model.get_objects()] 
        return any(conditions), all(conditions)
    
    def goal_reached(self):
        conditions = [obj.terminal() for obj in self.model.get_objects()] 
        return conditions
    
    def colocated(self):
        conditions = [agent.colocated(agent.pos) for agent in self.agents] 
        return any(conditions), all(conditions)
    
    def get_statistics(self):
        statistics = [agent.get_statistics() for agent in self.agents] 
        return statistics
    
    def get_lift_count(self):
        lift_counts = [obj.get_lift_count() for obj in self.model.get_objects()]
        return lift_counts
    