from ppo.ppo import parse_args, train, test

def main():
    args = parse_args()
    if args.train: 
        train()
    if args.test: 
        test()

if __name__ == '__main__':
    main()