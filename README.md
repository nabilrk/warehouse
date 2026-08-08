# Warehouse Navigation Environment (Simple)

This repository contains a simple multi-agent reinforcement learning environment built as a foundational grid-world navigation task.

## Overview
In this simplified version of the environment, multiple agents are spawned in a grid world and must independently learn to navigate to a designated target location. There are no boxes or cooperative lifting mechanics in this branch; it serves as a baseline for training agents on basic pathfinding and collision avoidance using reinforcement learning.

## Key Features
- **Simple Navigation**: Agents must independently find their way to the goal position.
- **Independent Rewards**: Agents are penalized for collisions and movement, and rewarded for reaching the target.
- **Custom Grid-World**: Built from scratch for fast execution.
- **PPO Implementation**: Uses Proximal Policy Optimization to train the agents.
- **Visual Rendering**: Includes a PyGame-based rendering mode to visualize agent behavior.

## Usage
To train the agents:
```bash
python main.py --train
```

To test a trained model:
```bash
python main.py --test
```

Use `python arguments.py --help` (or check `main.py`) to see all available configuration flags for grid size, episode length, and starting positions.
