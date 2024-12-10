from env.warehouse import Warehouse

# {0: "up", 1: "down", 2: "left", 3: "right", 4: "lift", 5: "stay"}

up = 0
down = 1
left = 2
right = 3
lift = 4
stay = 5

# num_agents, num_objects, width, height, pos_mode, env_mode, min_helpers
env = Warehouse(2,0,4,3,0,1,2,fps=1)
env.reset()
env.render()
# env.set_wait(True)
# for i in range(10):
#     print("Step: ", i)
#     env.reset()
#     env.render()
# reward = 0.0

# # action_list = [[right,left],[up,left], [lift,lift], [left,right],[down, down], [down, down]]
action_list = [[right,up], [right,left]] #, [left, right], [left,right], [down,down]]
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
    # if any(dones):
    #     break
