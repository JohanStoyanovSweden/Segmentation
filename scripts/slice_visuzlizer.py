import nibabel as nib
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

MAIN_PATH = Path(__file__).parents[1]
data_path = MAIN_PATH / 'data' / 'Task01_BrainTumour'
training_path = data_path / 'imagesTr'
test_path = data_path / 'imagesTs'

# Load the file
img = nib.load(test_path / 'BRATS_485.nii.gz')
# Get the data as a numpy array
data = img.get_fdata()

# Check the shape
print(data.shape)  # Usually 3D or 4D (x, y, z) or (x, y, z, channels)

# Visualize a slice (e.g., middle slice along z-axis)
plt.imshow(data[:, :, data.shape[2]//2, 4], cmap='gray')
plt.show()