from env.warehouse import Warehouse
from arguments import parse_args

def main():
    print("trial...")
    args = parse_args()
    env = Warehouse(num_agents=args.num_agents,width=args.width,height=args.height, max_cycle=25, fps=args.fps, seed=args.seed)
    num_episodes = 10
    rewards = []
    for episode in range(args.num_episodes):
        obs, _, _ = env.reset()
        env.render()
        terminal, truncate = False, False
        while not (terminal or truncate):
        # for i in range(10):
            actions = env.optimal()
            obs, reward, term, trunc = env.step(actions)
            print(f"actions={actions}, obs={obs}, rewards={rewards}, terms={terms}")
            env.render()
            rewards.append(sum(reward))
            terminal, truncate = all(term), all(trunc)
        print(f"episode {episode} episodic_return={episodic_return}")


    average_reward = sum(episodic_reward)/num_episodes
    print(f"Average reward for {num_episodes} is {average_reward:.0%}")

if __name__ == "__main__":
    main()