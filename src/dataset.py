import torch
from torch.utils.data import DataLoader, random_split, Subset
from torchvision import datasets, transforms

CLASS_NAMES = ["T-shirt/top","Trouser","Pullover","Dress","Coat","Sandal","Shirt","Sneaker","Bag","Ankle boot"]
MEAN, STD = (0.2860,), (0.3530,)

def get_dataloaders(data_dir="./data", batch_size=128, seed=42, augmented=False):
    base = [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    train_tf = transforms.Compose(
        ([transforms.RandomHorizontalFlip(), transforms.RandomRotation(10),
          transforms.RandomCrop(28, padding=4)] if augmented else []) + base)
    eval_tf = transforms.Compose(base)
    full_train = datasets.FashionMNIST(data_dir, train=True, download=True, transform=train_tf)
    # val needs eval transform: reload and subset by same indices
    full_train_eval = datasets.FashionMNIST(data_dir, train=True, download=True, transform=eval_tf)
    test_ds = datasets.FashionMNIST(data_dir, train=False, download=True, transform=eval_tf)
    g = torch.Generator().manual_seed(seed)
    train_ds, _ = random_split(full_train, [55000, 5000], generator=g)
    g2 = torch.Generator().manual_seed(seed)
    _, val_ds = random_split(full_train_eval, [55000, 5000], generator=g2)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=2)
    return train_loader, val_loader, test_loader, test_ds
