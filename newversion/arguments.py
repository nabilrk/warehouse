import argparse
import os

def strtobool(v):
    return v.lower() in ["yes", "true", "t", "1"]

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action = 'store_true', help='run the ppo training alogirthm')
    parser.add_argument("--test", action = 'store_true', help='run the ppo test algorithm')
    parser.add_argument("--num_agents", type=int, default=2, help="number of agents")
    parser.add_argument("--num_boxes", type=int, default=1, help="number of boxes")
    parser.add_argument("--width", type=int, default=4, help="horizontal size of the 2D grid")
    parser.add_argument("--height", type=int, default=3, help="vertical size of the 2D grid")
    parser.add_argument("--max_cycle", type=int, default=100, help="maximum number of cycles per episode")
    parser.add_argument("--render", action = 'store_true', help='render the environment')
    parser.add_argument("--debug", action = 'store_true', help='render the environment')
    parser.add_argument("--pos_mode", type=int, default=0, help="position mode of the environment")
    parser.add_argument("--env_mode", type=int, default=1, help="environment mode")
    parser.add_argument("--min_helpers", type=int, default=2, help="minimum number of helpers")
    parser.add_argument("--fps", type=int, default=4, help="frames per second")
    parser.add_argument("--model", type=str, default="ann.pth", help="name of existing file with model weights")
    parser.add_argument("--exp-name", type=str, default=os.path.basename(__file__).rstrip(".py"),help="the name of this experiment")
    parser.add_argument("--seed", type=int, default=1,help="seed of the experiment")
    parser.add_argument("--torch-deterministic", type=lambda x: bool(strtobool(x)), default=True, nargs="?", const=True, help="if toggled, `torch.backends.cudnn.deterministic=False`")
    parser.add_argument("--cuda", type=lambda x: bool(strtobool(x)), default=True, nargs="?", const=True, help="if toggled, cuda will be enabled by default")
    parser.add_argument("--track", type=lambda x: bool(strtobool(x)), default=False, nargs="?", const=True, help="if toggled, this experiment will be tracked with Weights and Biases")
    parser.add_argument("--wandb-project-name", type=str, default="warehouse", help="the wandb's project name")
    parser.add_argument("--wandb-entity", type=str, default=None, help="the entity (team) of wandb's project")
    parser.add_argument("--capture_video", type=lambda x: bool(strtobool(x)), default=False, nargs="?", const=True, help="whether to capture videos of the agent performances (check out `videos` folder)")
    parser.add_argument("--log", type=str, default="None", help='create training log')
    
    # Algorithm specific arguments
    parser.add_argument("--env-id", type=str, default="Warehouse", help="the id of the environment")
    parser.add_argument("--total-timesteps", type=int, default=1000000, help="total timesteps of the experiments")
    parser.add_argument("--learning-rate", type=float, default=2.5e-4, help="the learning rate of the optimizer")
    parser.add_argument("--num-envs", type=int, default=1, help="the number of parallel game environments")
    parser.add_argument("--num-steps", type=int, default=128, help="the number of steps to run in each environment per policy rollout")
    parser.add_argument("--num_episodes", type=int, default=10, help="number of episodes for testing")
    parser.add_argument("--anneal-lr", type=lambda x: bool(strtobool(x)), default=True, nargs="?", const=True, help="Toggle learning rate annealing for policy and value networks")
    parser.add_argument("--gamma", type=float, default=0.99, help="the discount factor gamma")
    parser.add_argument("--gae-lambda", type=float, default=0.95, help="the lambda for the general advantage estimation")
    parser.add_argument("--num-minibatches", type=int, default=4, help="the number of mini-batches")
    parser.add_argument("--update-epochs", type=int, default=4, help="the K epochs to update the policy")
    parser.add_argument("--norm-adv", type=lambda x: bool(strtobool(x)), default=True, nargs="?", const=True, help="Toggles advantages normalization")
    parser.add_argument("--clip-coef", type=float, default=0.1, help="the surrogate clipping coefficient")
    parser.add_argument("--clip-vloss", type=lambda x: bool(strtobool(x)), default=True, nargs="?", const=True, help="Toggles whether or not to use a clipped loss for the value function, as per the paper.")
    parser.add_argument("--ent-coef", type=float, default=0.01, help="coefficient of the entropy")
    parser.add_argument("--vf-coef", type=float, default=0.5, help="coefficient of the value function")
    parser.add_argument("--max-grad-norm", type=float, default=0.5, help="the maximum norm for the gradient clipping")
    parser.add_argument("--target-kl", type=float, default=None, help="the target KL divergence threshold")
    parser.add_argument("--hidden-size", type=int, default=128, help="Number of nodes in hidden layers of the neural network")

    args = parser.parse_args()
    args.batch_size = int(args.num_envs * args.num_steps)
    args.minibatch_size = int(args.batch_size // args.num_minibatches)
    return args