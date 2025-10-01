import numpy as np
import torch
import torch.nn as nn
from torch.distributions.categorical import Categorical

def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class ANN(nn.Module):
    def __init__(self, input, output):
        super().__init__()
        num_nodes = 128
        self.actor = nn.Sequential(
            layer_init(nn.Linear(input, num_nodes, bias=True)),
            nn.ReLU(),
            layer_init(nn.Linear(num_nodes, num_nodes, bias=True)),
            nn.ReLU(),
            layer_init(nn.Linear(num_nodes, num_nodes, bias=True)),
            nn.ReLU(),
            layer_init(nn.Linear(num_nodes, output, bias=True), std=0.01),
        )
        self.critic = nn.Sequential(
            layer_init(nn.Linear(input, num_nodes, bias=True)),
            nn.ReLU(),
            layer_init(nn.Linear(num_nodes, num_nodes, bias=True)),
            nn.ReLU(),
            layer_init(nn.Linear(num_nodes, num_nodes, bias=True)),
            nn.ReLU(),
            layer_init(nn.Linear(num_nodes, 1, bias=True), std=1),
        )

        self.encoder = nn.Sequential(
            nn.Linear(input, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU()
        )
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 28 * 28),
            nn.Sigmoid()
        )

    def get_value(self, x):
        x = x.clone()
        return self.critic(x)

    def get_action_and_value(self, x, action=None):
        x = x.clone()
        logits = self.actor(x)
        probs = Categorical(logits=logits)
        if action is None:
            action = probs.sample()
            # with open("network.txt", "a") as f:
                # f.write(str(action.tolist()) + "\n")
        # print("here", x.shape, action.shape)
        # print(probs.log_prob(action))
        return action, probs.log_prob(action), probs.entropy(), self.critic(x)