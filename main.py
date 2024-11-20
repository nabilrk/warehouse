# from ppo_warehouse import train, test, parse_args
# from ppo import train, test, parse_args
# import ppo_warehouse as ppo
import ppo

def main():
    args = ppo.parse_args()
    # parser = argparse.ArgumentParser()
    # parser.add_argument("--train", action = 'store_false', help='run the ppo training alogirthm')
    # parser.add_argument("--test", action = 'store_true', help='run the ppo test algorithm')
    # args = parser.parse_args()
    if args.train: ppo.train()
    if args.test: ppo.test()

if __name__ == '__main__':
    main()