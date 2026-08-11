import time
import random
from env.warehouse import Warehouse

env = Warehouse(num_agents=2, num_objects=2, width=5, height=5)
env.reset()
env.render()
time.sleep(1)

for _ in range(50):
    actions = [random.randint(0, 4) for _ in range(env.get_num_agents())]
    obs, rewards, terms, truncs, infos = env.step(actions)
    env.render()
    time.sleep(0.1)
    if all(terms):
        print("Terminal reached!")
        break
env.close()
