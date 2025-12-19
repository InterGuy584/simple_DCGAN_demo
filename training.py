import sys
# setting path
sys.path.append('../COMP-473/models')
sys.path.append('../COMP-473/preprocessing')

from models.config import Config as cfg
from models.weights import weights_init
from models.gen import Generator
from models.discriminant import Discriminator
from preprocessing.data_loader import get_dataloader

#%matplotlib inline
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

# -- Prepare Dataset --
dataset_name = 'cifar10'
# train_dl, train_dataset, val_dl, val_dataset, test_dl, test_dataset = get_dataloader('celeba')
train_dl, val_dl, test_dl = get_dataloader(dataset_name)
train_dl.num_workers = 0
if dataset_name == 'celeba':
    val_dl.num_workers = 0
    test_dl.num_workers = 0

device = torch.device("cuda:0" if (torch.cuda.is_available() and cfg.ngpu > 0) else "cpu")

# -- Initialize Generator --
netG = Generator(ngpu=1).to(device)
# Handle multi-GPU if desired
if (device.type == 'cuda') and (cfg.ngpu > 1):
    netG = nn.DataParallel(netG, list(range(cfg.ngpu)))
# Randomly initialize all weights. mean = 0, stdev = 0.02
netG.apply(weights_init)
optimizerG = optim.Adam(netG.parameters(), lr=cfg.lr, betas=(cfg.beta1, 0.999))

# -- Initialize Discriminator similarly to Generator --
netD = Discriminator(ngpu=1).to(device)
if (device.type == 'cuda') and (cfg.ngpu > 1):
    netD = nn.DataParallel(netD, list(range(cfg.ngpu)))
netD.apply(weights_init)
optimizerD = optim.Adam(netD.parameters(), lr=cfg.lr, betas=(cfg.beta1, 0.999))

criterion = nn.BCELoss()
# sample input 100-dimensional uniform distribution vector
fixed_noise = torch.randn(64, 100, 1, 1, device=device)
real_label = 1
fake_label = 0

# -- Training happens here! --

# Lists to keep track of progress
img_list = []
G_losses = []
D_losses = []
iters = 0

for epoch in range(cfg.num_epochs):
    # For each batch in the training dataloader
    for i, data in enumerate(train_dl, 0):
        ############################
        # (1) Update D network: maximize log(D(x)) + log(1 - D(G(z)))
        ###########################
        ## Train with all-real batch
        netD.zero_grad()
        # Format batch
        real_cpu = data[0].to(device)
        b_size = real_cpu.size(0)
        label = torch.full((b_size,), real_label, dtype=torch.float, device=device)
        # Forward pass real batch through D
        output = netD(real_cpu).view(-1)
        # Calculate loss on all-real batch
        errD_real = criterion(output, label)
        # Calculate gradients for D in backward pass
        errD_real.backward()
        D_x = output.mean().item()

        ## Train with all-fake batch
        # Generate batch of latent vectors
        noise = torch.randn(b_size, cfg.nz, 1, 1, device=device)
        # Generate fake image batch with G
        fake = netG(noise)
        label.fill_(fake_label)
        # Classify all fake batch with D
        output = netD(fake.detach()).view(-1)
        # Calculate D's loss on the all-fake batch
        errD_fake = criterion(output, label)
        # Calculate the gradients for this batch, accumulated (summed) with previous gradients
        errD_fake.backward()
        D_G_z1 = output.mean().item()
        # Compute error of D as sum over the fake and the real batches
        errD = errD_real + errD_fake
        # Update D
        optimizerD.step()

        ############################
        # (2) Update G network: maximize log(D(G(z)))
        ###########################
        netG.zero_grad()
        label.fill_(real_label)  # fake labels are real for generator cost
        # Since we just updated D, perform another forward pass of all-fake batch through D
        output = netD(fake).view(-1)
        # Calculate G's loss based on this output
        errG = criterion(output, label)
        # Calculate gradients for G
        errG.backward()
        D_G_z2 = output.mean().item()
        # Update G
        optimizerG.step()

        # Output training stats
        if i % 50 == 0:
            print('[%d/%d][%d/%d]\tLoss_D: %.4f\tLoss_G: %.4f\tD(x): %.4f\tD(G(z)): %.4f / %.4f'
                  % (epoch, cfg.num_epochs, i, len(train_dl),
                     errD.item(), errG.item(), D_x, D_G_z1, D_G_z2))

        # Save Losses for plotting later
        G_losses.append(errG.item())
        D_losses.append(errD.item())

        # Check how the generator is doing by saving G's output on fixed_noise
        if (iters % 500 == 0) or ((epoch == cfg.num_epochs-1) and (i == len(train_dl)-1)):
            with torch.no_grad():
                fake = netG(fixed_noise).detach().cpu()
            img_list.append(vutils.make_grid(fake, padding=2, normalize=True))

        iters += 1

    if dataset_name == 'celeba':
        # -- Every epoch, evaluate using the validation set --
        netD.eval()
        netG.eval()
    
        val_D_loss = 0.0
        count = 0
    
        with torch.no_grad():
            for data, _ in val_dl:
                real = data.to(device)
                b_size = real.size(0)
    
                # ----- D loss on real -----
                label = torch.full((b_size,), real_label, dtype=torch.float, device=device)
                output = netD(real).view(-1)
                errD_real = criterion(output, label)
    
                # ----- D loss on fake -----
                noise = torch.randn(b_size, cfg.nz, 1, 1, device=device)
                fake = netG(noise)
                label.fill_(fake_label)
                output = netD(fake).view(-1)
                errD_fake = criterion(output, label)
    
                val_D_loss += (errD_real + errD_fake).item()
                count += 1
    
        val_loss = val_D_loss / count
        print(f"Validation D loss (epoch {epoch}): {val_loss:.4f}")

# -- Save generator object --
torch.save(netG.state_dict(), f"{dataset_name}_gen.pth")

# -- Plot results --
plt.figure(figsize=(10,5))
plt.title("Generator and Discriminator Loss During Training")
plt.plot(G_losses,label="G")
plt.plot(D_losses,label="D")
plt.xlabel("iterations")
plt.ylabel("Loss")
plt.legend()
plt.show()

# -- Generator progression animation --
fig = plt.figure(figsize=(8,8))
plt.axis("off")
ims = [[plt.imshow(np.transpose(i,(1,2,0)), animated=True)] for i in img_list]
ani = animation.ArtistAnimation(fig, ims, interval=1000, repeat_delay=1000, blit=True)

HTML(ani.to_jshtml())

# -- Real and Fake images comparison --
# Grab a batch of real images from the dataloader
real_batch = next(iter(train_dl))

# Plot the real images
plt.figure(figsize=(15,15))
plt.subplot(1,2,1)
plt.axis("off")
plt.title("Real Images")
plt.imshow(np.transpose(vutils.make_grid(real_batch[0].to(device)[:64], padding=5, normalize=True).cpu(),(1,2,0)))

# Plot the fake images from the last epoch
plt.subplot(1,2,2)
plt.axis("off")
plt.title("Fake Images")
plt.imshow(np.transpose(img_list[-1],(1,2,0)))
plt.show()

# -- Finally, evaluate using the test set --
netD.eval()
netG.eval()

test_D_loss = 0.0
count = 0

with torch.no_grad():
    for batch in test_dl:
        # CelebA returns img only
        # CIFAR returns (img, label)
        if isinstance(batch, (list, tuple)):
            real = batch[0].to(device)
        else:
            real = batch.to(device)
        b_size = real.size(0)

        # ----- D loss on real -----
        label = torch.full((b_size,), real_label, dtype=torch.float, device=device)
        output = netD(real).view(-1)
        errD_real = criterion(output, label)

        # ----- D loss on fake -----
        noise = torch.randn(b_size, cfg.nz, 1, 1, device=device)
        fake = netG(noise)
        label.fill_(fake_label)
        output = netD(fake).view(-1)
        errD_fake = criterion(output, label)

        test_D_loss += (errD_real + errD_fake).item()
        count += 1

test_loss = test_D_loss / count
print(f"Test D loss: {test_loss:.4f}")