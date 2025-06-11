from ppo.ppo import parse_args, IPPO
from arguments import parse_args
from env.warehouse import Warehouse
import torch

def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")
    env = Warehouse(num_agents=args.num_agents,num_boxes=args.num_boxes,width=args.width,height=args.height, pos_mode=args.pos_mode, max_cycle=args.max_cycle, seed=args.seed, min_helpers=args.min_helpers)
    train_agent = IPPO(env, device, args)

    if args.train: train_agent.train()
    # if args.test: test()

if __name__ == '__main__':
    main()