import numpy as np
import torch
import torch.nn as nn
from torch.distributions.categorical import Categorical

def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer

class ANN(nn.Module):
    def __init__(self, input, output, hidden_size=128):
        super().__init__()
        self.actor = nn.Sequential(
            layer_init(nn.Linear(input, hidden_size, bias=True)),
            nn.ReLU(),
            layer_init(nn.Linear(hidden_size, hidden_size, bias=True)),
            nn.ReLU(),
            layer_init(nn.Linear(hidden_size, hidden_size, bias=True)),
            nn.ReLU(),
            layer_init(nn.Linear(hidden_size, output, bias=True), std=0.01),
        )
        self.critic = nn.Sequential(
            layer_init(nn.Linear(input, hidden_size, bias=True)),
            nn.ReLU(),
            layer_init(nn.Linear(hidden_size, hidden_size, bias=True)),
            nn.ReLU(),
            layer_init(nn.Linear(hidden_size, hidden_size, bias=True)),
            nn.ReLU(),
            layer_init(nn.Linear(hidden_size, 1, bias=True), std=1),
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
        return action, probs.log_prob(action), probs.entropy(), self.critic(x)