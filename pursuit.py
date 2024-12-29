from pettingzoo.sisl import pursuit_v4

env = pursuit_v4.parallel_env(x_size=5, y_size=5, n_evaders=4, n_pursuers=2, obs_range=1, render_mode="human", max_cycles=500)
observations, infos = env.reset()

while env.agents:
    # this is where you would insert your policy
    actions = {agent: env.action_space(agent).sample() for agent in env.agents}

    observations, rewards, terminations, truncations, infos = env.step(actions)
env.close()