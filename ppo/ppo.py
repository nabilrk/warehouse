import random
import time
from pettingzoo.sisl import pursuit_v4

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from arguments import parse_args
from ppo.nn_model import ANN
from supersuit import flatten_v0

import os

def delete_file(file_path):
    """Delete the file at file_path if it exists."""
    if os.path.exists(file_path):
        os.remove(file_path)
        print(f"{file_path} has been deleted.")
    else:
        print(f"{file_path} does not exist.")

def train():
    args = parse_args()
    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    if args.track:
        import wandb

        wandb.init(
            project=args.wandb_project_name,
            entity=args.wandb_entity,
            sync_tensorboard=True,
            config=vars(args),
            name=run_name,
            monitor_gym=True,
            save_code=True,
        )
    writer = SummaryWriter(f"runs/{run_name}")
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
    )

    # TRY NOT TO MODIFY: seeding
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    # env setup
    env = pursuit_v4.parallel_env(x_size=5, y_size=5, n_evaders=4, n_pursuers=2, obs_range=1, render_mode="human", max_cycles=500)
    env = flatten_v0(env)
    env.reset()
    num_agents = env.num_agents
    print(f"num_agents={env.agents}")
    agent = env.agents[0]
    num_actions = env.action_space(agent).n
    observation_size = env.observation_space(agent).shape
    print(observation_size)

    if os.path.exists(args.model):
        agent = torch.load(args.model, weights_only=False)
    else:
        agent = ANN(observation_size, num_actions).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)

    # Example usage
    
    # delete_file(nn_model_file)
    print(args.num_steps, num_agents, observation_size)
    obs = torch.zeros((args.num_steps, num_agents) + observation_size).to(device)
    actions = torch.zeros((args.num_steps, num_agents)).to(device)
    logprobs = torch.zeros((args.num_steps, num_agents)).to(device)
    rewards = torch.zeros((args.num_steps, num_agents)).to(device)
    dones = torch.zeros((args.num_steps, num_agents)).to(device)
    values = torch.zeros((args.num_steps, num_agents)).to(device)

    # TRY NOT TO MODIFY: start the game
    global_step = 0
    start_time = time.time()
    num_updates = args.total_timesteps // args.batch_size

    for update in range(1, num_updates + 1):
        # Annealing the rate if instructed to do so.
        if args.anneal_lr:
            frac = 1.0 - (update - 1.0) / num_updates
            lrnow = frac * args.learning_rate
            optimizer.param_groups[0]["lr"] = lrnow

        next_obs, _ = env.reset()
        next_obs = torch.Tensor(next_obs).to(device)
        next_done = torch.zeros(args.num_agents).to(device)

        for step in range(0, args.num_steps):
            global_step += 1
            obs[step] = next_obs
            dones[step] = next_done

            # ALGO LOGIC: action logic
            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(next_obs)
                values[step] = value.flatten()
            
            actions[step] = action
            logprobs[step] = logprob

            # TRY NOT TO MODIFY: execute the game and log data.
            # if all(done) or all(trunc):
            # if any(done):
            #     next_obs, reward, done, _, info = env.reset()
            # else:
            #     next_obs, reward, done, _, info = env.step(action.tolist())
            next_obs, reward, done, _, info = env.step(action.tolist())
            rewards[step] = torch.tensor(reward).to(device).view(-1)
            next_obs, next_done = torch.Tensor(next_obs).to(device), torch.Tensor(done).to(device)
            if global_step % 100 == 0:
                print(f"global_step={global_step}, observation {next_obs.tolist()}, reward {reward}, done {next_done.tolist()}, action {action.tolist()}, episodic_return={[item['episodic_return'] for item in info]}")
            if all(done):
                for idx, item in enumerate(info):
                    player_idx = idx
                    # print(f"global_step={global_step}, {player_idx}-episodic_return={item["episodic_return"]}")
                    writer.add_scalar(f"charts/episodic_return-player{player_idx}", item['episodic_return'], global_step)
                    writer.add_scalar(f"charts/episodic_length-player{player_idx}", item['episodic_length'], global_step)

                next_obs, reward, done, _, info = env.reset()
                next_obs = torch.Tensor(next_obs).to(device)
                next_done = torch.zeros(args.num_agents).to(device)
                

        # bootstrap value if not done
        with torch.no_grad():
            next_value = agent.get_value(next_obs).reshape(1, -1)
            advantages = torch.zeros_like(rewards).to(device)
            lastgaelam = 0
            for t in reversed(range(args.num_steps)):
                if t == args.num_steps - 1:
                    nextnonterminal = 1.0 - next_done
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - dones[t + 1]
                    nextvalues = values[t + 1]
                delta = rewards[t] + args.gamma * nextvalues * nextnonterminal - values[t]
                advantages[t] = lastgaelam = delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
            returns = advantages + values

        # flatten the batch
        b_obs = obs.reshape((-1, observation_size))
        b_logprobs = logprobs.reshape(-1)
        b_actions = actions.reshape(-1)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = values.reshape(-1)

        # Optimizing the policy and value network
        b_inds = np.arange(args.batch_size)
        # print(b_inds)
        clipfracs = []
        for epoch in range(args.update_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, args.batch_size, args.minibatch_size):
                end = start + args.minibatch_size
                mb_inds = b_inds[start:end]
                # print(b_actions.long()[mb_inds].shape)
                _, newlogprob, entropy, newvalue = agent.get_action_and_value(b_obs[mb_inds], b_actions.long()[mb_inds])
                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()

                with torch.no_grad():
                    # calculate approx_kl http://joschu.net/blog/kl-approx.html
                    old_approx_kl = (-logratio).mean()
                    approx_kl = ((ratio - 1) - logratio).mean()
                    clipfracs += [((ratio - 1.0).abs() > args.clip_coef).float().mean().item()]

                mb_advantages = b_advantages[mb_inds]
                if args.norm_adv:
                    mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

                # Policy loss
                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Value loss
                newvalue = newvalue.view(-1)
                if args.clip_vloss:
                    v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                    v_clipped = b_values[mb_inds] + torch.clamp(
                        newvalue - b_values[mb_inds],
                        -args.clip_coef,
                        args.clip_coef,
                    )
                    v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                    v_loss_max = torch.max(v_loss_unclipped, v_loss_clipped)
                    v_loss = 0.5 * v_loss_max.mean()
                else:
                    v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()

                entropy_loss = entropy.mean()
                loss = pg_loss - args.ent_coef * entropy_loss + v_loss * args.vf_coef

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                optimizer.step()

            if args.target_kl is not None:
                if approx_kl > args.target_kl:
                    break

        y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()
        var_y = np.var(y_true)
        explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y

        # TRY NOT TO MODIFY: record rewards for plotting purposes
        writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], global_step)
        writer.add_scalar("losses/value_loss", v_loss.item(), global_step)
        writer.add_scalar("losses/policy_loss", pg_loss.item(), global_step)
        writer.add_scalar("losses/entropy", entropy_loss.item(), global_step)
        writer.add_scalar("losses/old_approx_kl", old_approx_kl.item(), global_step)
        writer.add_scalar("losses/approx_kl", approx_kl.item(), global_step)
        writer.add_scalar("losses/clipfrac", np.mean(clipfracs), global_step)
        writer.add_scalar("losses/explained_variance", explained_var, global_step)
        print("SPS:", int(global_step / (time.time() - start_time)))
        writer.add_scalar("charts/SPS", int(global_step / (time.time() - start_time)), global_step)
        torch.save(agent, "ann.pth")
    if args.log != "None": env.write_log(args.log)
    end_time = time.time()
    elapsed = (end_time-start_time)/60.0
    print(f"Training time: {elapsed:.2f} minutes")
    env.close()
    writer.close()

def test():
    print("evaluation...")
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")
    # env = Environment(num_agents=2,num_objects=2,width=3,height=3,pos_mode=0,env_mode=1,min_helpers=2)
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