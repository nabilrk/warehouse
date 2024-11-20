# trial.py
# Nabil Khan
# September 20, 2021

from Environment import Environment
import os

# {0: "up", 1: "down", 2: "left", 3: "right", 4: "lift", 5: "stay"}

up = 0
down = 1
left = 2
right = 3
lift = 4
stay = 5

# num_agents, num_objects, width, height, pos_mode, env_mode, min_helpers
env = Environment(2,1,4,3,0,1,2)
env.set_wait(True)
env.reset()
env.render()
reward = 0.0

# # action_list = [[right,left],[up,left], [lift,lift], [left,right],[down, down], [down, down]]
action_list = [[up,left], [right,left], [left, right], [left,right], [down,down]]
# # action_list = [[right], [down]]


for actions in action_list:
    # print(env.get_action_space())
    states, rewards, dones = env.step(actions)
    print("Actions: ", env.get_action_labels(actions))
    print("States: ", states)
    print("Rewards: ", rewards)
    print("Dones: ", dones)
    # print(env.objects[0].lifted )
    env.render()
    if any(dones):
        break