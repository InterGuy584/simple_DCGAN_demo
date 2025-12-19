import sys
# setting path
sys.path.append('../COMP-473/models')
sys.path.append('../COMP-473/preprocessing')

from models.config import Config as cfg
from models.weights import weights_init
from models.gen import Generator
from models.discriminant import Discriminator
from models.cnn import Net
from preprocessing.data_loader import get_combined_dataloader

import argparse
import random
import torch
import torch.nn as nn
import torch.nn.parallel
import torch.optim as optim
import torch.utils.data
import torchvision.datasets as dset
import torchvision.transforms as transforms
import torchvision.utils as vutils
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from IPython.display import HTML

# -- Set random seed for reproducibility --
manualSeed = 999
# manualSeed = random.randint(1, 10000) # use if you want new results
print("RNG Seed: ", manualSeed)
random.seed(manualSeed)
torch.manual_seed(manualSeed)
torch.use_deterministic_algorithms(True) # Needed for reproducible results

# -- Prepare Datasets --
# train_dl, train_dataset, val_dl, val_dataset, test_dl, test_dataset = get_dataloader('celeba')
train_dl, test_dl = get_combined_dataloader({'celeba', 'cifar10'}, max_size = 50000, augment=False)
train_dl.num_workers = 0
test_dl.num_workers = 0

# -- Initialize the CNN --
net = Net()

# -- Loss Function --
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(net.parameters(), lr=0.001, momentum=0.9)

# -- TO-DO: Collect and display results
print(f'Total batches: {len(train_dl)}')

loss_data = []

# -- Training Loop --
for epoch in range(2):  # loop over the dataset multiple times

    running_loss = 0.0
    for i, (inputs, labels) in enumerate(train_dl):
        # zero the parameter gradients
        optimizer.zero_grad()

        # forward + backward + optimize
        outputs = net(inputs)
        # ---- accuracy for this batch ----
        _, predicted = torch.max(outputs.data, 1)
        correct = (predicted == labels).sum().item()
        accuracy = 100 * correct / labels.size(0)
        
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        # print statistics
        running_loss += loss.item()
        loss_data.append(loss.item())
        if i % 50 == 50 - 1:    # print every 50 mini-batches
            print(f'[{epoch + 1}, {i + 1:5d}] loss: {running_loss / 2000:.3f}, current batch accuracy: {accuracy}')
            running_loss = 0.0

print('Finished Training')

# -- Plot results --
plt.figure(figsize=(10,5))
plt.title("Training Loss")
plt.plot(loss_data, label="Loss")
plt.xlabel("iterations")
plt.ylabel("Loss")
plt.legend()
plt.show()

# -- Evaluate using Test set --
net.eval()  # set model to evaluation mode

total = 0
test_loss = 0.0   # accumulate total loss

with torch.no_grad():
    for inputs, labels in test_dl:
        
        outputs = net(inputs)       # forward pass
        
        # ---- compute loss ----
        loss = criterion(outputs, labels)
        test_loss += loss.item() * labels.size(0)  # sum loss over batch
        
        total += labels.size(0)

# average loss = total_loss / total_samples
avg_test_loss = test_loss / total
print(f"Test Loss: {avg_test_loss:.4f}")