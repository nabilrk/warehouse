from env.warehouse import Warehouse
from arguments import parse_args

# {0: "up", 1: "down", 2: "left", 3: "right", 4: "lift", 5: "stay"}

up = 0
down = 1
left = 2
right = 3
lift = 4
stay = 5
args = parse_args()
# num_agents, num_objects, width, height, pos_mode, env_mode, min_helpers
env = Warehouse(num_agents=args.num_agents,width=args.width,height=args.height, fps=args.fps, seed=args.seed)
env.reset()
env.render()
# env.set_wait(True)
# for i in range(10):
#     print("Step: ", i)
#     env.reset()
#     env.render()
# reward = 0.0

# # action_list = [[right,left],[up,left], [lift,lift], [left,right],[down, down], [down, down]]
action_list = [[right,right], [right,right], [right, down], [down,down], [down, down], [stay, stay]]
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
