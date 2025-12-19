import os

import torch
import torchvision.datasets as dset
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset
import numpy as np
import math

from combinedDataset import CombinedDataset
from gen import Generator
from generatedDataset import GeneratedDataset

def get_combined_dataloader(dataset_names={'celeba', 'cifar10'}, dataroot='./data', image_size=64, 
                   batch_size=128, workers=2, max_size = 1000000, augment=False):

    if len(dataset_names) == 1:
        stuff = get_dataloader(dataset_names[0], dataroot, image_size, batch_size, workers, max_size)
        return stuff[0], stuff[2]
    if len(dataset_names) > 2:
        print('Currently, this class only supports combining 2 datasets into one. Please only input 2 names.')
        return
    
    transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        # Normalize to [-1, 1] since we use tanh on the last layer
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    train_datasets = []
    test_datasets = []
    
    if 'celeba' in dataset_names:
        print("Loading CelebA dataset (Download size: 1.4GB)")
        
        # Create ./data/ folder if not already there
        os.makedirs(dataroot, exist_ok=True)

        # Training set
        tr_dset = dset.CelebA(
            root=dataroot,
            split='train', # 80% train, 10% test, 10% val
            transform=transform,
            download=True
        )

        if len(tr_dset) > max_size:
            # --- shrink dataset here ---
            indices = np.random.choice(len(tr_dset), max_size, replace=False)
            tr_dset = Subset(tr_dset, indices)

        if augment:
            # Double the size of the training set using the prepared generator
            print(f'Generating fake images for CelebA...')
            
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            generator = Generator(ngpu=1).to(device)
            generator.load_state_dict(torch.load("celeba_gen.pth", weights_only=True))
            generator.eval()
    
            num_real = len(tr_dset)
            fake_images = []
            nz = 100
            batch_size = 128  # or any batch size your GPU handles
            num_batches = math.ceil(num_real / batch_size)
            
            for _ in range(num_batches):
                z = torch.randn(batch_size, nz, 1, 1, device=device)
                with torch.no_grad():
                    batch_imgs = generator(z).cpu()   # store on CPU
                fake_images.append(batch_imgs)
            
            fake_images = torch.cat(fake_images, dim=0)[:num_real]
            fake_dset = GeneratedDataset(fake_images)
            tr_dset = CombinedDataset(tr_dset, fake_dset)

        # Test set
        ts_dset = dset.CelebA(
            root=dataroot,
            split='test',
            transform=transform,
            download=False
        )

        if len(ts_dset) > max_size:
            # --- shrink dataset here ---
            indices = np.random.choice(len(ts_dset), max_size, replace=False)
            ts_dset = Subset(test_dataset, indices)

        total_size = len(tr_dset) + len(ts_dset)
        print(f"CelebA loaded ({total_size} images)")

        train_datasets.append(tr_dset)
        test_datasets.append(ts_dset)
        
    if 'cifar10' in dataset_names:
        print("Loading CIFAR-10 dataset (Download size: 170MB)")
        
        os.makedirs(dataroot, exist_ok=True)

        # Training set
        tr_dset = dset.CIFAR10(
            root=dataroot,
            train=True,
            transform=transform,
            download=True
        )

        if len(tr_dset) > max_size:
            # --- shrink dataset here ---
            indices = np.random.choice(len(tr_dset), max_size, replace=False)
            tr_dset = Subset(tr_dset, indices)

        if augment:
            # Double the size of the training set using the prepared generator
            print(f'Generating fake images for CIFAR-10...')
            
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            generator = Generator(ngpu=1).to(device)
            generator.load_state_dict(torch.load("cifar10_gen.pth", weights_only=True))
            generator.eval()
    
            num_real = len(tr_dset)
            fake_images = []
            nz = 100
            batch_size = 128  # or any batch size your GPU handles
            num_batches = math.ceil(num_real / batch_size)
            
            for _ in range(num_batches):
                z = torch.randn(batch_size, nz, 1, 1, device=device)
                with torch.no_grad():
                    batch_imgs = generator(z).cpu()   # store on CPU
                fake_images.append(batch_imgs)
            
            fake_images = torch.cat(fake_images, dim=0)[:num_real]
            fake_dset = GeneratedDataset(fake_images)
            tr_dset = CombinedDataset(tr_dset, fake_dset)

        # Test dataset
        ts_dset = dset.CIFAR10(
            root=dataroot,
            train=False,
            transform=transform,
            download=True
        )

        if len(ts_dset) > max_size:
            # --- shrink dataset here ---
            indices = np.random.choice(len(ts_dset), max_size, replace=False)
            ts_dset = Subset(test_dataset, indices)
        
        total_size = len(tr_dset) + len(ts_dset)
        print(f"CIFAR-10 loaded ({total_size} images)")

        train_datasets.append(tr_dset)
        test_datasets.append(ts_dset)

    if len(train_datasets) < 2:
        print("Please use two valid dataset names {celeba, cifar10}")
        return

    combined_train_dataset = CombinedDataset(train_datasets[0], train_datasets[1])

    combined_train_loader = torch.utils.data.DataLoader(
        combined_train_dataset,
        batch_size=128,
        shuffle=True,
        num_workers=0,
        drop_last=True
    )

    combined_test_dataset = CombinedDataset(test_datasets[0], test_datasets[1])

    combined_test_loader = torch.utils.data.DataLoader(
        combined_test_dataset,
        batch_size=128,
        shuffle=True,
        num_workers=0,
        drop_last=True
    )

    return combined_train_loader, combined_test_loader
    

def get_dataloader(dataset_name='celeba', dataroot='./data', image_size=64, 
                   batch_size=128, workers=2, max_size = 1000000):
    """
    Dataloader for DCGAN training
    
    Args:
        dataset_name: 'celeba' or 'cifar10' datasets
        dataroot: Root directory for dataset
        image_size: Resize images (default: 64)
        batch_size: Batch size (default: 128)
        workers: Number of data loading worker (default: 2)
    
    Returns:
        dataloader: DataLoader Pytorch object ready for training
        dataset: Dataset Pytorch object (for checking sizes)
    """
    
    transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        # Normalize to [-1, 1] since we use tanh on the last layer
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    
    dataset_name = dataset_name.lower()
    val_dataset = None
    val_dl = None
    total_size = 0
    
    if dataset_name == 'celeba':
        print("Loading CelebA dataset (Download size: 1.4GB)")
        
        # Create ./data/ folder if not already there
        os.makedirs(dataroot, exist_ok=True)

        # Training set
        train_dataset = dset.CelebA(
            root=dataroot,
            split='train', # 80% train, 10% test, 10% val
            transform=transform,
            download=True
        )

        if len(train_dataset) > max_size:
            # --- shrink dataset here ---
            indices = np.random.choice(len(train_dataset), max_size, replace=False)
            train_dataset = Subset(train_dataset, indices)
        
        # Validation set
        val_dataset = dset.CelebA(
            root=dataroot,
            split='valid',
            transform=transform,
            download=False   # already downloaded
        )

        val_dl = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=workers,
            pin_memory=True,
            drop_last=True,
        )

        if len(val_dataset) > max_size:
            # --- shrink dataset here ---
            indices = np.random.choice(len(val_dataset), max_size, replace=False)
            train_dataset = Subset(val_dataset, indices)
        
        # Test set
        test_dataset = dset.CelebA(
            root=dataroot,
            split='test',
            transform=transform,
            download=False
        )

        if len(test_dataset) > max_size:
            # --- shrink dataset here ---
            indices = np.random.choice(len(test_dataset), max_size, replace=False)
            train_dataset = Subset(test_dataset, indices)

        total_size = len(train_dataset) + len(val_dataset) + len(test_dataset)
        print(f"CelebA loaded ({total_size} images)")
    
    elif dataset_name == 'cifar10':
        print("Loading CIFAR-10 dataset (Download size: 170MB)")
        
        os.makedirs(dataroot, exist_ok=True)
        
        train_dataset = dset.CIFAR10(
            root=dataroot,
            train=True,
            transform=transform,
            download=True
        )
        
        test_dataset = dset.CIFAR10(
            root=dataroot,
            train=False,
            transform=transform,
            download=True
        )
        
        total_size = len(train_dataset) + len(test_dataset)
        print(f"CIFAR-10 loaded ({total_size} images)")
    else:
        print('Enter a valid dataset name (celeba or cifar10)')
        return
    
    train_dl = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=True,
        drop_last=True,
    )
    
    test_dl = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
        drop_last=True,
    )
    
    print(f"Dataloader created: {total_size} batches per epoch")
    print(f"Batch size: {batch_size}")
    print(f"Image size: {image_size} by {image_size}")
    total_batches = len(train_dl) + len(test_dl)
    if dataset_name == 'celeba':
        total_batches += len(val_dl)
    print(f"Total batches: {total_batches}")
    
    return train_dl, val_dl, test_dl

def verify_dataloader(dataloader):
    """
    Loads one batch and prints info for quick sanity check
    """
    images, labels = next(iter(dataloader))
    
    print(f"Batch shape: {images.shape}")
    print(f"Batch type: {images.dtype}")
    print(f"Value range: [{images.min():.3f}, {images.max():.3f}]")
    
    # Check if values are in correctly normalized
    if images.min() >= -1.1 and images.max() <= 1.1:
        print("Correct normalization (-1, 1)")
    else:
        print(f"Values not correctly normalized. Range: ({images.min()}, {images.max()})")
    
    if images.shape[1:] == (3, 64, 64):
        print("Dimensions are correct (3, 64, 64)")
    else:
        print(f"Expected (3, 64, 64), got {images.shape[1:]}")
        
    return images

# Example usage
if __name__ == "__main__":

    print("DCGAN Data Preprocessing Test\n")
    
    print("Testing with CIFAR-10")
    dataloader, dataset = get_dataloader(
        dataset_name='cifar10',
        dataroot='./data',
        image_size=64,
        batch_size=4,
        workers=2
    )
    
    images = verify_dataloader(dataloader)