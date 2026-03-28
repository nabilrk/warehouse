
import ppo.ppo_lbf as ppo
from arguments import parse_args

def main():
    args = parse_args()
    if args.train:
        # Override env_id for logging if not set
        if args.env_id == "Warehouse": # Default default
            args.env_id = "LBF"
        ppo.train()
    if args.test: 
        if args.env_id == "Warehouse":
            args.env_id = "LBF"
        ppo.test()

if __name__ == "__main__":
    main()
