
import ppo.ppo_custom as ppo
from arguments import parse_args

def main():
    args = parse_args()
    if args.train:
        # Override env_id for logging if not set, though ppo_custom sets run_name
        if args.env_id == "Warehouse": 
            args.env_id = "CustomLBF"
        ppo.train()
    if args.test: 
        if args.env_id == "Warehouse":
            args.env_id = "CustomLBF"
        ppo.test()

if __name__ == "__main__":
    main()
