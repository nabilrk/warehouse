from env.warehouse import Warehouse
from arguments import parse_args

def main():
    print("evaluation...")
    args = parse_args()
    # env = Environment(num_agents=2,num_objects=2,width=3,height=3,pos_mode=0,env_mode=1,min_helpers=2)
    env = Warehouse(num_agents=args.num_agents,width=args.width,height=args.height, fps=args.fps, seed=args.seed)
    num_episodes = 1
    episodic_reward = []
    max_episode_length = 25
    for episode in range(num_episodes):
        i, episodic_return = 0, 0.0
        terminal, truncate = False, False
        obs, _, _ = env.reset()
        env.render()
        # while not (terminal or truncate):
        for i in range(10):
            actions = env.optimal()
            obs, rewards, terms = env.step(actions)
            print(f"actions={actions}, obs={obs}, rewards={rewards}, terms={terms}")
            env.render()
            i += 1
            episodic_return += sum(rewards)
            episodic_reward.append(episodic_return)
            terminal, truncate = all(terms), i == max_episode_length
        print(f"episode {episode} episodic_return={episodic_return}")


    average_reward = sum(episodic_reward)/num_episodes
    print(f"Average reward for {num_episodes} is {average_reward:.0%}")

if __name__ == "__main__":
    main()