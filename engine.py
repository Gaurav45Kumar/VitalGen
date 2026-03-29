import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np

# Generator Network: Creates synthetic records
class Generator(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.main = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.ReLU(),
            nn.Linear(16, output_dim),
            nn.Sigmoid() # Normalizes output between 0 and 1
        )
    def forward(self, x): return self.main(x)

# Discriminator Network: Tries to spot the "fakes"
class Discriminator(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.main = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.LeakyReLU(0.2),
            nn.Linear(16, 1),
            nn.Sigmoid()
        )
    def forward(self, x): return self.main(x)

class VitalGenEngine:
    def __init__(self):
        self.latent_dim = 5 # Size of random noise input
        
    def train_gan(self, real_data_tensor, epochs=200):
        """The core training loop inside the Hospital Secure Zone"""
        data_dim = real_data_tensor.shape[1]
        netG = Generator(self.latent_dim, data_dim)
        netD = Discriminator(data_dim)
        
        optimizerG = optim.Adam(netG.parameters(), lr=0.01)
        optimizerD = optim.Adam(netD.parameters(), lr=0.01)
        criterion = nn.BCELoss()

        for epoch in range(epochs):
            # 1. Train Discriminator on Real Data
            netD.zero_grad()
            output = netD(real_data_tensor)
            errD_real = criterion(output, torch.ones_like(output))
            errD_real.backward()

            # 2. Train Discriminator on Fake Data
            noise = torch.randn(real_data_tensor.size(0), self.latent_dim)
            fake = netG(noise)
            output = netD(fake.detach())
            errD_fake = criterion(output, torch.zeros_like(output))
            errD_fake.backward()
            optimizerD.step()

            # 3. Train Generator to fool the Discriminator
            netG.zero_grad()
            output = netD(fake)
            errG = criterion(output, torch.ones_like(output))
            errG.backward()
            optimizerG.step()
            
        return netG