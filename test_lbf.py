
import gymnasium as gym
import lbforaging

print("Registered envs in gymnasium:")
try:
    # Key access might differ in gymnasium versions
    keys = list(gym.envs.registry.keys())
    for env in keys:
        if "Foraging" in env:
            print(env)
except Exception as e:
    print(f"Error listing envs: {e}")

try:
    env_name = "Foraging-8x8-2p-2f-v3" # Try v3 if v2 is old, or find from list
    # Or just try create one found
    if "Foraging-8x8-2p-2f-v3" in gym.envs.registry:
         env_name = "Foraging-8x8-2p-2f-v3"
    elif "Foraging-8x8-2p-2f-v2" in gym.envs.registry:
         env_name = "Foraging-8x8-2p-2f-v2"
    
    print(f"Attempting to make {env_name}")
    env = gym.make(env_name)
    print(f"Env created: {env}")
    obs, _ = env.reset()
    print(f"Reset obs: {obs}")

except Exception as e:
    print(f"Error making env: {e}")
