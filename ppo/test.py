from env.warehouse import Warehouse
from arguments import parse_args
import torch

def test():
    print("evaluation...")
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")
    env = Warehouse(num_agents=args.num_agents,num_boxes=args.num_boxes, width=args.width,height=args.height,pos_mode=args.pos_mode, max_cycle=args.max_cycle, seed=args.seed, min_helpers=args.min_helpers)
    print(f"position mode: {env.pos_mode}")
    ann = torch.load("ann.pth", weights_only=False)
    ann.eval()
    total_episodic_return = 0.0
    with torch.no_grad():
        for episode in range(args.num_episodes):
            print(f"episode {episode}")
            terminal, truncate = False, False
            obs, _, _, _, _ = env.reset()
            env.render()
            obs = torch.tensor(obs).to(device)
            while not (terminal or truncate):
                actions, _, _, _ = ann.get_action_and_value(obs)
                obs, rewards, terms, truncs, infos = env.step(actions.tolist())
                print(f"actions={actions.tolist()}, obs={obs}, rewards={rewards}, terms={terms}, truncs={truncs}, info={infos}")
                obs = torch.tensor(obs).to(device)
                env.render()
                terminal, truncate = all(terms), all(truncs)
            total_episodic_return += sum([info["episodic_return"] for info in infos])
        average_reward = total_episodic_return/(args.num_episodes*env.num_agents)
        print(f"Average reward for {args.num_episodes} is {average_reward:.0%}")