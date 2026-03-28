import numpy as np
import time
from env.custom_lbf_env import CustomLBFWarehouse, Action, Player

def test_custom_lbf():
    print("--- Starting Custom LBF Test ---")
    
    # 1. Setup Environment
    # 2 Agents, 1 Food. Grid 5x5. Goal at (0,0).
    env = CustomLBFWarehouse(
        players=2,
        min_player_level=1,
        max_player_level=1,
        min_food_level=2,
        max_food_level=2,
        field_size=(5, 5),
        max_num_food=1,
        sight=5,
        max_episode_steps=50,
        force_coop=False,
        goal_position=(0, 0),
        observe_agent_levels=True
    )
    
    env.reset()
    
    # Manually setup scenario
    # Goal (0,0)
    # Food at (2, 2), Level 2
    # Agent 0 at (2, 1), Level 1
    # Agent 1 at (2, 3), Level 1
    
    env.field.fill(0)
    env.carrying = {}
    
    # Place Food
    food_pos = (2, 2)
    env.field[2, 2] = 2
    env.goal_position = (0, 0)
    
    # Place Agents for Pushing Strategy (South and East)
    # Food at (2, 2)
    # Goal at (0, 0)
    # Needs to go North and West.
    # Agents must be South (Row 3) and East (Col 3) to push.
    
    env.players[0].position = (3, 2) # South of Food
    env.players[0].level = 1
    
    env.players[1].position = (2, 3) # East of Food
    env.players[1].level = 1
    
    print("\nInitial State:")
    env.render()
    time.sleep(1)
    
    # 2. Test Loading
    print("\n[Action] Both Agents LOAD")
    obs, rewards, done, _, _ = env.step([Action.LOAD.value, Action.LOAD.value])
    
    if food_pos in env.carrying:
        print("SUCCESS: Food is being carried.")
    else:
        print("FAILURE: Food NOT carried.")
        
    env.render()
    time.sleep(1)
    
    # 3. Test Synchronized Movement (North 1)
    print("\n[Action] Both Agents Move NORTH")
    env.step([Action.NORTH.value, Action.NORTH.value])
    # Expect F(1,2), P0(2,2), P1(1,3)
    env.render()
    time.sleep(1)

    # 4. Test Unsynchronized Movement
    print("\n[Action] Agent 0 WEST, Agent 1 SOUTH (Mismatch)")
    env.step([Action.WEST.value, Action.SOUTH.value])
    env.render()
    time.sleep(1)
    
    # 5. Delivery Sequence
    # North again -> F(0,2)
    print("\n[Action] Move NORTH (2)")
    env.step([Action.NORTH.value, Action.NORTH.value])
    env.render()
    time.sleep(1)
    
    # West 1 -> F(0,1)
    print("\n[Action] Move WEST (1)")
    env.step([Action.WEST.value, Action.WEST.value])
    env.render()
    time.sleep(1)
    
    # West 2 -> F(0,0) -> GOAL
    print("\n[Action] Move WEST (2 - Delivery)")
    obs, rewards, done, _, _ = env.step([Action.WEST.value, Action.WEST.value])
    
    if done:
        print("SUCCESS: Game Over (Goal Reached).")
        print(f"Rewards: {rewards}")
    else:
        print(f"FAILURE: Game Not Over. Food at {env.field[0,0] if env.field[0,0]>0 else 'Gone'}")
        
    env.render()
    time.sleep(1)

if __name__ == "__main__":
    test_custom_lbf()
