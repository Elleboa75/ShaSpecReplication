import os
import numpy as np
import nibabel as nib

out_dir = "../data/BraTS-2018/MICCAI_BraTS_2018_Data_Training/LGG/Brats18_TCIA09_451_1"
prefix = "Brats18_TCIA09_451_1"
os.makedirs(out_dir, exist_ok=True)

shape = (240, 240, 155)
rng = np.random.default_rng(42)

for mod in ["flair", "t1", "t1ce", "t2"]:
    # Keep background near 0 and foreground intensities > 1 so truncate() bins cleanly
    # Had an error about this so we keep it like this
    arr = np.zeros(shape, dtype=np.float32)
    fg = rng.integers(50, 400, size=(160, 160, 120)).astype(np.float32)
    arr[40:200, 40:200, 15:135] = fg
    nib.save(nib.Nifti1Image(arr, np.eye(4)), os.path.join(out_dir, f"{prefix}_{mod}.nii"))

# Include a small synthetic lesion block with BraTS label IDs (1, 2, 4)
seg = np.zeros(shape, dtype=np.uint8)
seg[100:130, 100:130, 60:90] = 2
seg[108:122, 108:122, 68:82] = 1
seg[112:118, 112:118, 72:78] = 4
nib.save(nib.Nifti1Image(seg, np.eye(4)), os.path.join(out_dir, f"{prefix}_seg.nii"))

print("Saved synthetic NIfTI volumes to:", os.path.abspath(out_dir))