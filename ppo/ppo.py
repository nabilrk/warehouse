import random
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from ppo.nn_model import ANN
import os
import wandb
from collections import namedtuple

class IPPO:
    def __init__(self, env, device, args):
        self.env = env
        self.device = device
        self.args = args
        self.networks = self.initialize_network()
        self.optimizers = self.initialize_optimizer()
        self.batches = self.initialize_batch()
        self.run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
        self.writer = self.initialize_writer()
        self.global_step = 0
        self.num_updates = args.total_timesteps // args.batch_size

    def initialize_network(self):
        networks = {}
        parts = self.args.model.split(".")
        for agent_id in self.env.agents:
            filename = f"{parts[0]}_{agent_id}.{parts[1]}"
            if os.path.exists(filename):
                network = torch.load(filename, weights_only=False)
            else:
                network = ANN(self.env.state_space_size, self.env.num_actions).to(self.device)
            networks[agent_id] = network
        return networks
    
    def initialize_seeds(self):
        random.seed(self.args.seed)
        np.random.seed(self.args.seed)
        torch.manual_seed(self.args.seed)
    
    def initialize_optimizer(self):
        optimizers = {}
        for agent_id in self.env.agents:
            optimizers[agent_id] = optim.Adam(self.networks[agent_id].parameters(), lr=self.args.learning_rate, eps=1e-5)
        return optimizers

    def initialize_batch(self):
        batches = {}
        batch = namedtuple('batch', ['obs','actions','logprobs','rewards','dones','values'])
        for agent_id in self.env.agents:
            obs = torch.zeros((self.args.num_steps, self.env.num_agents, self.env.state_space_size)).to(self.device)
            actions = torch.zeros((self.args.num_steps, self.env.num_agents)).to(self.device)
            logprobs = torch.zeros((self.args.num_steps, self.env.num_agents)).to(self.device)
            rewards = torch.zeros((self.args.num_steps, self.env.num_agents)).to(self.device)
            dones = torch.zeros((self.args.num_steps, self.env.num_agents)).to(self.device)
            values = torch.zeros((self.args.num_steps, self.env.num_agents)).to(self.device)
            batches[agent_id] = batch(obs, actions, logprobs, rewards, dones, values)
        return batches

    def anneal_rate(self, update):
        if self.args.anneal_lr:
            for agent_id in self.env.agents:
                frac = 1.0 - (update - 1.0) / self.num_updates
                self.optimizers[agent_id].param_groups[0]["lr"] = frac * self.args.learning_rate

    def track(self):
        if self.args.track:
            wandb.init(
                project=self.args.wandb_project_name,
                entity=self.args.wandb_entity,
                sync_tensorboard=True,
                config=vars(self.args),
                name=self.run_name,
                monitor_gym=True,
                save_code=True,
            )

    def initialize_writer(self):
        writer = SummaryWriter(f"runs/{self.run_name}")
        writer.add_text(
            "hyperparameters",
            "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(self.args).items()])),
        )
        return writer
    
    def reset_env(self):
        next_obs, _, _, _, _ = self.env.reset()
        next_obs = torch.Tensor(next_obs).to(self.device)
        next_done = torch.zeros(self.env.num_agents).to(self.device)
        return next_obs, next_done
    
    def train_step(self):
        for agent_id in self.env.agents:
            
            self.batches[agent_id].obs = next_obs
            dones[step] = next_done

            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(next_obs)
                values[step] = value.flatten()
            
            actions[step] = action
            logprobs[step] = logprob

            next_obs, reward, done, _, info = self.env.step(action.tolist())
            rewards[step] = torch.tensor(reward).to(self.device).view(-1)
            next_obs, next_done = torch.Tensor(next_obs).to(self.device), torch.Tensor(done).to(self.device)
            if self.global_step % 100 == 0:
                print(f"global_step={self.global_step}, observation {next_obs.tolist()}, reward {reward}, done {next_done.tolist()}, action {action.tolist()}, episodic_return={[item['episodic_return'] for item in info]}")
            if all(done):
                for idx, item in enumerate(info):
                    player_idx = idx
                    self.writer.add_scalar(f"charts/episodic_return-player{player_idx}", item['episodic_return'], self.global_step)
                    self.writer.add_scalar(f"charts/episodic_length-player{player_idx}", item['episodic_length'], self.global_step)

                next_obs, next_done = self.reset_env()

    
    def batch_train(self, update):
        for step in range(0, self.args.num_steps):
            self.global_step += 1
            self.train_step()


    def train(self):
        self.track()
        self.initialize_seeds()
        torch.backends.cudnn.deterministic = self.args.torch_deterministic
        start_time = time.time()
        for update in range(1, self.num_updates + 1):
            self.anneal_rate(update)
            next_obs, next_done = self.reset_env()
            self.batch_train(update)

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