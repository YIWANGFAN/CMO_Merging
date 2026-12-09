"""Evaluation splits and preprocessing used by the classification experiments."""
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset, Subset, random_split
from torchvision import datasets, transforms


# Dataset directory and output size of the saved per-task classifier.
TASKS = {
    "cifar10": ("CIFAR10", 10), "cifar100": ("CIFAR100", 100),
    "mnist": ("MNIST", 10), "kmnist": ("KMNIST", 10), "emnist": ("EMNIST", 47),
    "fashionmnist": ("FashionMNIST", 10), "stl10": ("STL10", 10), "cars": ("cars", 196),
    "flowers102": ("Flowers102", 102), "food101": ("Food101", 101),
    "oxfordiiitpet": ("OxfordIIITPet", 37), "eurosat": ("EuroSAT", 10),
    "resisc45": ("RESISC45", 45), "dtd": ("DTD", 47), "gtsrb": ("GTSRB", 43),
    "pcam": ("PCAM", 2), "fer2013": ("FER2013", 7), "renderedsst2": ("RenderedSST2", 2),
}


class _RESISCImages(Dataset):
    def __init__(self, root, transform):
        from torchgeo.datasets import RESISC45

        self.dataset = RESISC45(root=root, download=True)
        self.transform = transform
        self.labels = {name: i for i, name in enumerate(sorted(self.dataset.classes))}

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        sample = self.dataset[index]
        image, label = sample["image"], sample["label"]
        if not isinstance(image, torch.Tensor):
            image = transforms.ToTensor()(image)
        if isinstance(label, str):
            label = self.labels[label]
        return self.transform(image), torch.as_tensor(label, dtype=torch.long)


def evaluation_loader(name: str, image_root: Path, batch_size: int):
    folder, _ = TASKS[name]
    root = image_root / folder
    resize = transforms.Resize((224, 224))
    normalize = transforms.Normalize((0.5,) * 3, (0.5,) * 3)
    ops = [resize]
    if name == "fer2013":
        ops.append(transforms.Grayscale(num_output_channels=3))
    ops.append(transforms.ToTensor())
    if name in {"mnist", "kmnist", "emnist", "fashionmnist"}:
        ops.append(transforms.Lambda(lambda x: x.repeat(3, 1, 1)))
    if name not in {"dtd", "cars"}:
        ops.append(normalize)
    transform = transforms.Compose(ops)
    kwargs = dict(root=root, transform=transform, download=True)

    if name in {"cifar10", "cifar100", "mnist", "kmnist", "emnist", "fashionmnist"}:
        if name == "emnist":
            kwargs["split"] = "balanced"
        data = getattr(datasets, folder)(train=False, **kwargs)
    elif name in {"cars", "fer2013"}:
        data = datasets.ImageFolder(root / "test", transform=transform)
    elif name == "dtd":
        images = root / "dtd" / "images"
        data = datasets.ImageFolder(images, transform=transform)
        indices = {str(Path(path).relative_to(images)): i for i, (path, _) in enumerate(data.samples)}
        names = (root / "dtd" / "labels" / "test1.txt").read_text().splitlines()
        data = Subset(data, [indices[name.strip()] for name in names if name.strip()])
    elif name in {"flowers102", "oxfordiiitpet", "eurosat", "resisc45"}:
        generator = None
        if name == "flowers102":
            data = datasets.Flowers102(split="train", **kwargs)
            n_train = int(0.8 * len(data))
        elif name == "oxfordiiitpet":
            data = datasets.OxfordIIITPet(target_types="category", **kwargs)
            n_train = len(data) - int(0.2 * len(data))
        elif name == "eurosat":
            data = datasets.EuroSAT(**kwargs)
            n_train = int(0.7 * len(data))
            generator = torch.Generator().manual_seed(42)
        else:
            data = _RESISCImages(root, transforms.Compose([resize, normalize]))
            n_train = int(0.8 * len(data))
            generator = torch.Generator().manual_seed(42)
        _, data = random_split(data, [n_train, len(data) - n_train], generator=generator)
    else:
        data = getattr(datasets, folder)(split="test", **kwargs)

    return DataLoader(data, batch_size=batch_size, shuffle=False)
