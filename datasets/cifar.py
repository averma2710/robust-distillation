from typing import Optional, Tuple, Union

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode

CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR100_STD = (0.2675, 0.2565, 0.2761)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class DualViewCIFAR100(Dataset):
    def __init__(
        self,
        base_dataset: datasets.CIFAR100,
        indices: Optional[torch.Tensor] = None,
        is_train: bool = True,
        return_teacher: bool = False,
        teacher_size: int = 224,
    ):
        self.base_dataset = base_dataset
        self.indices = indices
        self.is_train = is_train
        self.return_teacher = return_teacher

        # 1. Shared geometric transform (ONLY for training)
        if self.is_train:
            self.shared_geometric = transforms.Compose([
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
            ])
        else:
            self.shared_geometric = None

        # 2. Student pipeline: keeps 32x32 size, applies CIFAR-100 normalization
        self.student_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
        ])

        # 3. Teacher pipeline: upscales to 224x224, applies ImageNet normalization
        self.teacher_transform = transforms.Compose([
            transforms.Resize(
                (teacher_size, teacher_size),
                interpolation=InterpolationMode.BICUBIC,
                antialias=True,
            ),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])

        # returns how many images are in this split 
    def __len__(self) -> int:
        return len(self.indices) if self.indices is not None else len(self.base_dataset)

        # get the properly transformed image tensors back.
    def __getitem__(self, idx: int):
        real_idx = int(self.indices[idx]) if self.indices is not None else idx
        img, target = self.base_dataset[real_idx]

        if self.shared_geometric is not None:
            img = self.shared_geometric(img)

        student_tensor = self.student_transform(img)
        if self.return_teacher:
            return student_tensor, self.teacher_transform(img), target

        return student_tensor, target


        
        

# Downloads the CIFAR-100 data and splits into train / val / test
# Seed initialized for consistent results
def get_cifar100_datasets(
    data_dir: str = "./data",
    return_teacher_train: bool = False,
    return_teacher_eval: bool = False,
    val_size: int = 5000,
    seed: int = 42,
):
   
    base_train = datasets.CIFAR100(root=data_dir, train=True, download=True, transform=None)
    base_test = datasets.CIFAR100(root=data_dir, train=False, download=True, transform=None)

    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(base_train), generator=generator)
    train_indices = perm[:-val_size]  
    val_indices = perm[-val_size:]   

    train_ds = DualViewCIFAR100(
        base_dataset=base_train,
        indices=train_indices,
        is_train=True,
        return_teacher=return_teacher_train,
    )

    val_ds = DualViewCIFAR100(
        base_dataset=base_train,
        indices=val_indices,
        is_train=False,
        return_teacher=return_teacher_eval,
    )

    test_ds = DualViewCIFAR100(
        base_dataset=base_test,
        indices=None,
        is_train=False,
        return_teacher=return_teacher_eval,
    )

    return train_ds, val_ds, test_ds


# Traning batches are shuffled every epcoch 
# Validation and test batches are fiexed order for reporducible evaluation 

def get_cifar100_dataloaders(
    data_dir: str = "./data",
    batch_size: int = 128,
    num_workers: int = 2,
    return_teacher_train: bool = False,
    return_teacher_eval: bool = False,
    seed: int = 42,
):
    
    train_ds, val_ds, test_ds = get_cifar100_datasets(
        data_dir=data_dir,
        return_teacher_train=return_teacher_train,
        return_teacher_eval=return_teacher_eval,
        seed=seed,
    )

    # Only enable pin_memory on NVIDIA GPUs
    pin_memory = torch.cuda.is_available()

    # DataLoaders for each split
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True, 
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,  
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return train_loader, val_loader, test_loader


# quick test to verify the code 
if __name__ == "__main__":
    print("Testing datasets/cifar.py...")
    train_ds, val_ds, test_ds = get_cifar100_datasets(
        data_dir="./data",
        return_teacher_train=True,   # Test dual-view (student + teacher) on train
        return_teacher_eval=False,   # Test single-view (student only) on val/test
    )

    # 1. Check dataset sizes
    assert len(train_ds) == 45000, f"Expected 45000 train images, got {len(train_ds)}"
    assert len(val_ds) == 5000, f"Expected 5000 val images, got {len(val_ds)}"
    assert len(test_ds) == 10000, f"Expected 10000 test images, got {len(test_ds)}"

    # 2. Check that zero images are shared between train and validation
    overlap = set(train_ds.indices.tolist()).intersection(set(val_ds.indices.tolist()))
    assert len(overlap) == 0, "Error: Train and validation splits overlap!"

    # 3. Check image tensor shapes from training set (dual-view)
    student_img, teacher_img, label = train_ds[0]
    assert student_img.shape == (3, 32, 32), f"Wrong student shape: {student_img.shape}"
    assert teacher_img.shape == (3, 224, 224), f"Wrong teacher shape: {teacher_img.shape}"

    # 4. Check image tensor shape from validation set (single-view)
    val_img, val_label = val_ds[0]
    assert val_img.shape == (3, 32, 32), f"Wrong val shape: {val_img.shape}"

    print("SUCCESS! All CIFAR-100 checks passed:")
    print(f"  - Split sizes: Train={len(train_ds)}, Val={len(val_ds)}, Test={len(test_ds)}")
    print(f"  - Student tensor shape: {tuple(student_img.shape)}")
    print(f"  - Teacher tensor shape: {tuple(teacher_img.shape)}")