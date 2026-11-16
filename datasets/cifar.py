import os
from typing import Callable, Optional, Tuple, Union

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode

CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR100_STD = (0.2675, 0.2565, 0.2761)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Frozen 45k/5k train/val split, committed to the repo. Generated once from
# torch.randperm(50000, generator=manual_seed(42)) (the original split logic),
# so that the split no longer depends on the torch version.
SPLIT_FILE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "splits", "cifar100_train45k_val5k.npz",
)


class GeometricRandAugment(transforms.RandAugment):
    """RandAugment restricted to geometric ops (no colour/brightness/contrast ops).

    Keeps corruption-like photometric changes out of training, so CIFAR-100-C
    stays out-of-distribution for every model.
    """

    def _augmentation_space(self, num_bins: int, image_size: Tuple[int, int]):
        space = super()._augmentation_space(num_bins, image_size)
        keep = ("Identity", "ShearX", "ShearY", "TranslateX", "TranslateY", "Rotate")
        return {k: v for k, v in space.items() if k in keep}


class DualViewCIFAR100(Dataset):
    def __init__(
        self,
        base_dataset: datasets.CIFAR100,
        indices: Optional[torch.Tensor] = None,
        is_train: bool = True,
        return_teacher: bool = False,
        teacher_size: int = 224,
        normalize: bool = True,
        strong_aug: bool = False,
    ):
        # normalize=False: student tensors stay in [0, 1] (models normalize
        # internally); the teacher view is then not built here.
        # strong_aug=True (train only): adds geometric-only RandAugment and
        # random erasing on top of crop + flip.
        if return_teacher and not normalize:
            raise ValueError("return_teacher=True requires normalize=True")
        self.base_dataset = base_dataset
        self.indices = indices
        self.is_train = is_train
        self.return_teacher = return_teacher

        # 1. Shared geometric transform (ONLY for training)
        if self.is_train:
            geometric = [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
            ]
            if strong_aug:
                geometric.append(GeometricRandAugment())
            self.shared_geometric = transforms.Compose(geometric)
        else:
            self.shared_geometric = None

        # 2. Student pipeline: keeps 32x32 size, applies CIFAR-100 normalization
        #    (or stays in [0, 1] when normalize=False)
        student = [transforms.ToTensor()]
        if self.is_train and strong_aug:
            student.append(transforms.RandomErasing(p=0.25, value=0))
        if normalize:
            student.append(transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD))
        self.student_transform = transforms.Compose(student)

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


        
        

def load_split(
    split_file: Optional[str] = SPLIT_FILE, val_size: int = 5000, seed: int = 42
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (train_indices, val_indices) into the 50k CIFAR-100 train set."""
    if split_file is not None:
        with np.load(split_file) as f:
            return torch.from_numpy(f["train_idx"]).long(), torch.from_numpy(f["val_idx"]).long()
    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(50000, generator=generator)
    return perm[:-val_size], perm[-val_size:]


# Downloads the CIFAR-100 data and splits into train / val / test
# Seed initialized for consistent results
def get_cifar100_datasets(
    data_dir: str = "./data",
    return_teacher_train: bool = False,
    return_teacher_eval: bool = False,
    val_size: int = 5000,
    seed: int = 42,
    split_file: Optional[str] = SPLIT_FILE,
    normalize: bool = True,
    strong_aug: bool = False,
):
    # The split comes from the committed split_file. `seed`/`val_size` are only
    # used if split_file=None. This seed is NOT the training seed.
    base_train = datasets.CIFAR100(root=data_dir, train=True, download=True, transform=None)
    base_test = datasets.CIFAR100(root=data_dir, train=False, download=True, transform=None)

    train_indices, val_indices = load_split(split_file, val_size=val_size, seed=seed)

    train_ds = DualViewCIFAR100(
        base_dataset=base_train,
        indices=train_indices,
        is_train=True,
        return_teacher=return_teacher_train,
        normalize=normalize,
        strong_aug=strong_aug,
    )

    val_ds = DualViewCIFAR100(
        base_dataset=base_train,
        indices=val_indices,
        is_train=False,
        return_teacher=return_teacher_eval,
        normalize=normalize,
    )

    test_ds = DualViewCIFAR100(
        base_dataset=base_test,
        indices=None,
        is_train=False,
        return_teacher=return_teacher_eval,
        normalize=normalize,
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
    normalize: bool = True,
    strong_aug: bool = False,
    generator: Optional[torch.Generator] = None,
    worker_init_fn: Optional[Callable[[int], None]] = None,
):
    # `seed` only matters if no split file is used (see get_cifar100_datasets).
    # Pass `generator` / `worker_init_fn` for reproducible shuffling and workers.
    train_ds, val_ds, test_ds = get_cifar100_datasets(
        data_dir=data_dir,
        return_teacher_train=return_teacher_train,
        return_teacher_eval=return_teacher_eval,
        seed=seed,
        normalize=normalize,
        strong_aug=strong_aug,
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
        generator=generator,
        worker_init_fn=worker_init_fn,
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