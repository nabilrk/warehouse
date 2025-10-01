import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from pettingzoo.utils.wrappers import BaseWrapper
from env.warehouse import Warehouse
import numpy as np

# Custom Dataset for Warehouse Environment Observations
class WarehouseObsDataset(Dataset):
    def __init__(self, env, num_samples=10000):
        self.observations = []
        for _ in range(num_samples):
            obs, _, _, _, _ = env.reset()
            # Collect observations for all agents
            for agent_obs in obs:
                self.observations.append(agent_obs)
        self.observations = np.array(self.observations, dtype=np.float32)
    
    def __len__(self):
        return len(self.observations)
    
    def __getitem__(self, idx):
        return torch.tensor(self.observations[idx], dtype=torch.float32)

# Autoencoder Model for Warehouse Environment
class WarehouseAutoencoder(nn.Module):
    def __init__(self, input_size=7):
        super(WarehouseAutoencoder, self).__init__()
        self.input_size = input_size
        
        # Encoder: Compress observation to a smaller latent space
        self.encoder = nn.Sequential(
            nn.Linear(input_size, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 4)  # Latent space
        )
        
        # Decoder: Reconstruct observation from latent space
        self.decoder = nn.Sequential(
            nn.Linear(4, 8),
            nn.ReLU(),
            nn.Linear(8, 16),
            nn.ReLU(),
            nn.Linear(16, input_size),
            nn.Sigmoid()  # Output normalized between 0 and 1
        )
    
    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

# Training function
def train_autoencoder(model, train_loader, num_epochs=100, learning_rate=0.001):
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    for epoch in range(num_epochs):
        total_loss = 0
        for data in train_loader:
            obs = data
            
            # Forward pass
            output = model(obs)
            loss = criterion(output, obs)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {total_loss/len(train_loader):.4f}')

if __name__ == "__main__":
    # Initialize Warehouse environment
    env = Warehouse(num_agents=2, num_boxes=2, width=5, height=5, min_helpers=2)
    
    # Get observation size
    input_size = env.state_space_size  # Should be 7 for default configuration
    print(input_size)
    
    # Create dataset and dataloader
    dataset = WarehouseObsDataset(env, num_samples=10000)
    train_loader = DataLoader(dataset, batch_size=128, shuffle=True)
    
    # Initialize and train the autoencoder
    model = WarehouseAutoencoder(input_size=input_size)
    train_autoencoder(model, train_loader)
    
    # Close environment
    env.close()