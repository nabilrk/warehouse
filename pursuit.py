from pettingzoo.sisl import pursuit_v4
from supersuit import flatten_v0

env = pursuit_v4.parallel_env(x_size=5, y_size=5, n_evaders=4, n_pursuers=2, obs_range=1, render_mode="human", max_cycles=500)
env = flatten_v0(env)
observations, infos = env.reset()

while env.agents:
    # this is where you would insert your policy
    actions = {agent: env.action_space(agent).sample() for agent in env.agents}

    observations, rewards, terminations, truncations, infos = env.step(actions)
    print(observations)
env.close()