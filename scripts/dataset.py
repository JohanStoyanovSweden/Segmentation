import torch
from torch.utils.data import Dataset
from PIL import Image
import os
import numpy as np
from torchvision import transforms
from pathlib import Path
from torch.utils.data import DataLoader
import nibabel as nib
import torch.nn.functional as F



MAIN_PATH = Path(__file__).parents[1]
data_path = MAIN_PATH / 'data' / 'Task01_BrainTumour'
training_path = data_path / 'imagesTr'
test_path = data_path / 'imagesTs'
label_path = data_path / 'labelsTr'

class MedicalImageMaskDataset(Dataset):
    """
    Dataset with preprocessing and augmentation for medical images.
    """
    
    def __init__(self, image_dir, mask_dir, 
                 target_size=(256, 256),
                 slice_axis=2,
                 augment=False):
        """
        Args:
            image_dir: Directory containing .nii.gz images
            mask_dir: Directory containing .nii.gz masks
            target_size: Resize images to this size (height, width)
            slice_axis: Which axis to extract 2D slices from
            augment: Whether to apply data augmentation (True for training)
        """
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.target_size = target_size
        self.slice_axis = slice_axis
        self.augment = augment
        
        # Get list of image files
        self.images = [f for f in os.listdir(image_dir) 
                       if f.endswith('.nii.gz') or f.endswith('.nii')]
        self.images.sort()
        
    def __len__(self):
        return len(self.images)
    
    
    def normalize_image(self, image):
        """Normalize image to [0, 1] range"""
        if image.max() > image.min():
            image = (image - image.min()) / (image.max() - image.min())
        return image
    
    def resize(self, image, mask):
        """Resize image and mask to target size"""
        # Add batch and channel dimensions for interpolation
        # image = image.unsqueeze(0).unsqueeze(0)
        # mask = image.unsqueeze(0).unsqueeze(0)
        # Resize
        image = image.unsqueeze(0)
        mask = mask.float().unsqueeze(0).unsqueeze(0)
        image = F.interpolate(image, size=self.target_size, 
                             mode='bilinear', align_corners=False)
        mask = F.interpolate(mask, size=self.target_size, 
                            mode='nearest')
        image = image.squeeze(0)
        mask = mask.long().squeeze(0).squeeze(0)

        return image, mask
    
    def augment_data(self, image, mask):
        """Apply random augmentations to image and mask"""
        # Random horizontal flip (50% chance)
        if torch.rand(1) > 0.5:
            image = torch.flip(image, dims=[1])  # Flip width
            mask = torch.flip(mask, dims=[1])
        
        # Random vertical flip (50% chance)
        if torch.rand(1) > 0.5:
            image = torch.flip(image, dims=[0])  # Flip height
            mask = torch.flip(mask, dims=[0])
        
        # Random rotation (0°, 90°, 180°, or 270°)
        k = torch.randint(0, 4, (1,)).item()  # Random number of 90° rotations
        if k > 0:
            image = torch.rot90(image, k, dims=[1, 2])
            mask = torch.rot90(mask, k, dims=[0, 1])
        
        # Random brightness adjustment (only for image, not mask)
        if torch.rand(1) > 0.5:
            brightness_factor = torch.rand(1) * 0.4 + 0.8  # 0.8 to 1.2
            image = image * brightness_factor
            image = torch.clamp(image, 0, 1)  # Keep in [0, 1] range
        
        return image, mask
    
    def __getitem__(self, idx):
        # Get filenames
        img_name = self.images[idx]
        mask_name = img_name
        
        # Load NIfTI files
        img_path = os.path.join(self.image_dir, img_name)
        mask_path = os.path.join(self.mask_dir, mask_name)
        
        image_nii = nib.load(img_path)
        mask_nii = nib.load(mask_path)
        
        # Get numpy arrays
        image = image_nii.get_fdata()
        mask = mask_nii.get_fdata()
        
        # Extract 2D slice
        if self.slice_axis is not None:
            mid_slice = image.shape[self.slice_axis] // 2
            if self.slice_axis == 0:
                image = image[mid_slice, :, :]
                mask = mask[mid_slice, :, :]
            elif self.slice_axis == 1:
                image = image[:, mid_slice, :]
                mask = mask[:, mid_slice, :]
            else:
                image = image[:, :, mid_slice]
                mask = mask[:, :, mid_slice]

        image = torch.from_numpy(image).float()
        mask = torch.from_numpy(mask).long()

        # Now permute to PyTorch format: (H, W, C) -> (C, H, W)
        image = image.permute(2, 0, 1)
        
        # PREPROCESSING
        # 1. Normalize to [0, 1]
        

        image = self.normalize_image(image)
        
        # 2. Resize to consistent dimensions
        image, mask = self.resize(image, mask)
        
        # DATA AUGMENTATION (only during training)
        if self.augment:
            image, mask = self.augment_data(image, mask)
        
        # Add channel dimension
        mask = mask.long()  # Shape: [H, W]
        
        return image, mask
    
if __name__=='__main__':

    from torch.utils.data import DataLoader
    
    # Training dataset WITH augmentation
    train_dataset = MedicalImageMaskDataset(
        image_dir='data/Task01_BrainTumour/imagesTr',
        mask_dir='data/Task01_BrainTumour/labelsTr',
        target_size=(256, 256),
        augment=True  # Enable augmentation for training
    )
    
    # Validation dataset WITHOUT augmentation
    val_dataset = MedicalImageMaskDataset(
        image_dir='data/Task01_BrainTumour/imagesTr',
        mask_dir='data/Task01_BrainTumour/labelsTr',
        target_size=(256, 256),
        augment=False  # No augmentation for validation
    )
    
    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False, num_workers=0)
    
    # Test it
    print("Training batch (with augmentation):")
    for images, masks in train_loader:
        print(f"Images shape: {images.shape}")  # [4, 1, 256, 256]
        # print(f"Masks shape: {masks.shape}")    # [4, 256, 256]
        # print(f"Image range: [{images.min():.2f}, {images.max():.2f}]")
        # print(f"Unique mask values: {torch.unique(masks)}")
