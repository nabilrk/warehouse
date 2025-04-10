from env.warehouse import Warehouse
from arguments import parse_args
args = parse_args()
env = Warehouse(num_agents=args.num_agents,num_boxes=args.num_boxes, width=args.width,height=args.height, max_cycle=args.max_cycle, fps=args.fps, seed=args.seed)

def act():
    actions = [[3, 1],[0, 5],[5, 5],[3, 3]]
    obs, reward, term, trunc, infos = env.reset()
    print(f"actions={"none"}, obs={obs}, rewards={reward}, terms={term}, truncs={trunc}, info={[f'agent pos: {info["pos"]} box: {info["box"]} found: {info["found"]}' for info in infos]}")
    env.render()
    for action in actions:
        obs, reward, term, trunc, infos = env.step(action)
        print(f"actions={action}, obs={obs}, rewards={reward}, terms={term}, truncs={trunc}, info={[f'agent pos: {info["pos"]} box: {info["box"]} found: {info["found"]}' for info in infos]}")
        env.render()
    total_episodic_return = sum([info["episodic_return"] for info in infos])

   
    average_reward = total_episodic_return / args.num_agents
    print(f"Average reward the episode is {average_reward:.2%}")

def init():
    print("init...")
    args = parse_args()
    total_episodic_return = 0.0
    for episode in range(args.num_episodes):
        print(f"episode {episode}")
        env = Warehouse(num_agents=args.num_agents,num_boxes=args.num_boxes, width=args.width,height=args.height, max_cycle=args.max_cycle, fps=args.fps, seed=args.seed, min_helpers=args.min_helpers)
        env.render()
        env.reset()
        env.render()

def main():
    print("trial...")
    args = parse_args()
    total_episodic_return = 0.0
    env = Warehouse(num_agents=args.num_agents,num_boxes=args.num_boxes, width=args.width,height=args.height, pos_mode=args.pos_mode, max_cycle=args.max_cycle, fps=args.fps, seed=args.seed, min_helpers=args.min_helpers)
    for episode in range(args.num_episodes):
        print(f"episode {episode}")
        obs, reward, term, trunc, infos = env.reset()
        print(f"actions={"none"}, obs={obs}, rewards={reward}, terms={term}, truncs={trunc}, info={[f'agent pos: {info["pos"]} box: {info["box"]} found: {info["found"]}' for info in infos]}")
        env.render()
        terminal, truncate = False, False
        while not (terminal or truncate):
            action = env.optimal()
            # action = env.sample()
            obs, reward, term, trunc, infos = env.step(action)
            print(f"actions={action}, obs={obs}, rewards={reward}, terms={term}, truncs={trunc}, info={[f'agent pos: {info["pos"]} box: {info["box"]} found: {info["found"]}' for info in infos]}")
            env.render()
            terminal, truncate = all(term), all(trunc)
        total_episodic_return += sum([info["episodic_return"] for info in infos])
        # actions = [[0,2],[1,3]]
        # # action = env.sample()
        # for action in actions:
        #     obs, reward, term, trunc, infos = env.step(action)
        #     print(f"actions={action}, obs={obs}, rewards={reward}, terms={term}, truncs={trunc}, info={[f'agent pos: {info["pos"]} box: {info["box"]} found: {info["found"]}' for info in infos]}")
        #     env.render()

   
    average_reward = total_episodic_return / (args.num_episodes * args.num_agents)
    print(f"Average reward for {args.num_episodes} episodes is {average_reward:.2%}")

def test():
    args = parse_args()
    env = Warehouse(num_agents=args.num_agents,num_boxes=args.num_boxes, width=args.width,height=args.height, pos_mode=args.pos_mode, max_cycle=args.max_cycle, fps=args.fps, seed=args.seed, min_helpers=args.min_helpers)
    actions = [[3, 1],[0, 5],[5, 5],[3, 3]]
    env.render()
    for action in actions:
        action = env.optimal()
        # action = env.sample()
        obs, reward, term, trunc, infos = env.step(action)
        print(f"actions={action}, obs={obs}, rewards={reward}, terms={term}, truncs={trunc}, info={[f'agent pos: {info["pos"]} box: {info["box"]} found: {info["found"]}' for info in infos]}")
        env.render()



if __name__ == "__main__":
    main()