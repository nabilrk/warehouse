# Warehouse Multi-Agent Reinforcement Learning

This repository contains a custom multi-agent reinforcement learning (MARL) environment mimicking a warehouse setting, along with a Proximal Policy Optimization (PPO) implementation adapted for multi-agent training.

## Overview

The project features a custom PettingZoo-compatible environment where multiple agents interact within a 2D grid world to push boxes to target locations. The agents are trained using a centralized/decentralized PPO algorithm, with support for experiment tracking via Weights and Biases (W&B) and Tensorboard.

## Project Structure

* **`main.py`**: The main entry point for running the training or testing loops.
* **`arguments.py`**: Defines all command-line arguments and hyperparameters for the environment and the PPO algorithm.
* **`env/`**: Contains the custom warehouse environment.
    * `warehouse.py`: The core environment logic.
    * `agent.py`: Agent mechanics.
    * `box.py`: Box mechanics and logic.
    * `grid.py`: The 2D grid layout and collision logic.
* **`ppo/`**: Contains the PPO algorithm implementations and neural network models.
    * `ppo.py`: The primary PPO training logic.
    * `nn_model.py`: Neural network architectures for the actor and critic.
* **`trial.py`**: A script for manually testing and verifying the environment mechanics without training.
* **`video.py`**: A utility for capturing and exporting environment renderings as MP4 videos using Pygame and OpenCV.
* **`requirement.txt`**: Core dependencies required to run the project.

## Dependencies

To install the required dependencies, run:

```bash
pip install -r requirement.txt
```

*Note: You may also need to install `pygame`, `opencv-python`, `supersuit`, and `gymnasium` depending on which scripts you are running.*

## Usage

You can control the execution mode and hyperparameters using command-line arguments. For a full list of arguments, refer to `arguments.py`.

### Training

To train the agents in the warehouse environment:

```bash
python main.py --train
```

You can customize the training parameters. For example:

```bash
python main.py --train --num_agents 4 --num_boxes 2 --total-timesteps 500000 --track
```

### Testing

To test the agents using a pre-trained model:

```bash
python main.py --test --model ann.pth --render
```

### Environment Parameters

Some key environment parameters you can adjust:
* `--num_agents`: Number of agents in the environment (default: 2)
* `--num_boxes`: Number of boxes in the environment (default: 1)
* `--width`: Horizontal size of the grid (default: 4)
* `--height`: Vertical size of the grid (default: 3)
* `--render`: Toggle rendering of the environment during testing/training

### Algorithm Hyperparameters

Key PPO hyperparameters include:
* `--learning-rate`: Learning rate for the optimizer (default: 2.5e-4)
* `--num-envs`: Number of parallel environments (default: 1)
* `--total-timesteps`: Total timesteps for the experiment
* `--gamma`: Discount factor
* `--gae-lambda`: Lambda for general advantage estimation

## Experiment Tracking

The project supports Weights and Biases (W&B) for tracking experiments. To enable tracking, pass the `--track` flag and specify your W&B project name using `--wandb-project-name`. Local Tensorboard logs are also saved in the `runs/` directory.
