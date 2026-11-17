import os
import tarfile
import urllib.request
from typing import Tuple, Union

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from datasets.cifar import CIFAR100_MEAN, CIFAR100_STD, IMAGENET_MEAN, IMAGENET_STD

# Official Zenodo download link for CIFAR-100-C (~2.7 GB)
CIFAR100C_URL = "https://zenodo.org/records/3555552/files/CIFAR-100-C.tar?download=1"

# The 15 main test corruptions (used only for final evaluation)
MAIN_CORRUPTIONS = (
    "gaussian_noise", "shot_noise", "impulse_noise",
    "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
    "snow", "frost", "fog", "brightness",
    "contrast", "elastic_transform", "pixelate", "jpeg_compression",
)

# The 4 extra validation corruptions (safe for tuning hyperparameters)
EXTRA_CORRUPTIONS = (
    "speckle_noise", "gaussian_blur", "spatter", "saturate",
)

ALL_CORRUPTIONS = MAIN_CORRUPTIONS + EXTRA_CORRUPTIONS


#   Ensure CIFAR-100-C is downloaded and unpacked
# - Checks if ./data/CIFAR-100-C/labels.npy already exists
# - If it does, skips downloading and returns the folder path
# - If download=True and files are missing, downloads CIFAR-100-C.tar

def ensure_cifar100c_downloaded(data_dir: str = "./data", download: bool = False) -> str:
    cifar_c_dir = os.path.join(data_dir, "CIFAR-100-C")
    labels_path = os.path.join(cifar_c_dir, "labels.npy")

    # 1. If labels.npy is already cached then skip
    if os.path.exists(labels_path):
        return cifar_c_dir

    if not download:
        raise FileNotFoundError(
            f"CIFAR-100-C not found at {cifar_c_dir}. "
            f"Pass download=True to auto-download (~2.7 GB), or manually place "
            f"the extracted CIFAR-100-C folder inside {data_dir}/."
        )

    os.makedirs(data_dir, exist_ok=True)
    tar_path = os.path.join(data_dir, "CIFAR-100-C.tar")
    print(f"Downloading CIFAR-100-C to {tar_path}...")
    urllib.request.urlretrieve(CIFAR100C_URL, tar_path)

    # 4. Extract the .tar file into ./data/CIFAR-100-C/ and remove the .tar file
    print("Extracting CIFAR-100-C.tar...")
    with tarfile.open(tar_path, "r") as tar:
        tar.extractall(path=data_dir)
    os.remove(tar_path)
    print("CIFAR-100-C download and extraction complete!")

    return cifar_c_dir




# - Loads a single corruption at a single severity level
# - Each .npy file holds 50,000 images stacked in blocks of 10,000 per
#   severity level. This class slices out the exact 10,000 images needed.
# - Supports both 32x32 student evaluation and 224x224 teacher evaluation.

class CIFAR100C(Dataset):
    def __init__(
        self,
        cifar_c_dir: str,
        corruption: str,
        severity: int = 1,
        for_teacher: bool = False,
        normalize: bool = True,
        n_per_severity: int = 10000,
    ):
        # normalize=False: return [0, 1] tensors at 32x32 (models normalize
        # internally). n_per_severity: rows per severity block (10000 for the
        # real data; smaller for tiny fake datasets in tests).
        # 1. Validate that the corruption name and severity level (1-5) are valid
        if corruption not in ALL_CORRUPTIONS:
            raise ValueError(
                f"Unknown corruption '{corruption}'. Must be one of {ALL_CORRUPTIONS}"
            )
        if severity not in (1, 2, 3, 4, 5):
            raise ValueError(f"Severity must be an integer 1..5, got {severity}")

        self.corruption = corruption
        self.severity = severity
        self.for_teacher = for_teacher

        # 2. Compute the slice indices for the chosen severity level:
        #    Severity 1 -> [0 : 10000], Severity 2 -> [10000 : 20000], ..., Severity 5 -> [40000 : 50000]
        if for_teacher and not normalize:
            raise ValueError("for_teacher=True requires normalize=True")
        start_idx = (severity - 1) * n_per_severity
        end_idx = severity * n_per_severity

        # 3. Open the .npy files using memory-mapping (mmap_mode="r")
        #    so we only read the 10,000 images we need directly from disk
        img_path = os.path.join(cifar_c_dir, f"{corruption}.npy")
        lbl_path = os.path.join(cifar_c_dir, "labels.npy")

        self.images = np.load(img_path, mmap_mode="r")[start_idx:end_idx]
        self.labels = np.load(lbl_path, mmap_mode="r")[start_idx:end_idx]

        # 4. Set up the exact same normalization transforms as datasets/cifar.py
        if not normalize:
            self.transform = transforms.ToTensor()
        elif self.for_teacher:
            # 224x224 bicubic resize + ImageNet normalization for DINOv2 Teacher
            self.transform = transforms.Compose([
                transforms.Resize((224, 224), interpolation=InterpolationMode.BICUBIC),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ])
        else:
            # 32x32 + CIFAR-100 normalization for ResNet-18 and ViT Students
            self.transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
            ])

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        # 1. Grab the raw 32x32 RGB numpy image and convert to PIL Image
        raw_img = self.images[idx]  # shape: (32, 32, 3), dtype: uint8
        pil_img = Image.fromarray(raw_img)

        # 2. Apply either student (3, 32, 32) or teacher (3, 224, 224) normalization
        tensor_img = self.transform(pil_img)
        label = int(self.labels[idx])

        return tensor_img, label


# Create a PyTorch DataLoader for a single corruption
# and severity level (e.g., corruption="fog", severity=3)

def get_cifar100c_dataloader(
    data_dir: str = "./data",
    corruption: str = "gaussian_noise",
    severity: int = 1,
    batch_size: int = 256,
    num_workers: int = 2,
    for_teacher: bool = False,
    download: bool = False,
    normalize: bool = True,
) -> DataLoader:
    # 1. Verify that ./data/CIFAR-100-C exists (or download if download=True)
    cifar_c_dir = ensure_cifar100c_downloaded(data_dir=data_dir, download=download)

    # 2. Build the dataset for the requested corruption and severity 
    dataset = CIFAR100C(
        cifar_c_dir=cifar_c_dir,
        corruption=corruption,
        severity=severity,
        for_teacher=for_teacher,
        normalize=normalize,
    )

    # 3. Enable pinned memory on NVIDIA GPUs (CUDA)
    pin_memory = torch.cuda.is_available()

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,  # Never shuffle evaluation data
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
