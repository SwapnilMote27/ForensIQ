# build_equal_dataset.py
import os
import shutil
import random
from pathlib import Path

random.seed(42)

RAW_DIR = 'raw_dataset'
EQUAL_DIR = 'equal_dataset'

# Delete old
if os.path.exists(EQUAL_DIR):
    shutil.rmtree(EQUAL_DIR)

# Create structure
for split in ['train', 'val', 'test']:
    for cls in ['authentic', 'forged']:
        os.makedirs(os.path.join(EQUAL_DIR, split, cls), exist_ok=True)

# Get images
auth_images = list(Path(os.path.join(RAW_DIR, 'authentic')).glob('*.*'))
auth_images = [f for f in auth_images if f.suffix.lower() in ['.jpg', '.jpeg', '.png', '.tif']]

forg_images = list(Path(os.path.join(RAW_DIR, 'forged')).glob('*.*'))
forg_images = [f for f in forg_images if f.suffix.lower() in ['.jpg', '.jpeg', '.png', '.tif']]

print(f"Available - Authentic: {len(auth_images)}, Forged: {len(forg_images)}")

# Use ONLY 2000 from each class
LIMIT = 2000

selected_auth = random.sample(auth_images, LIMIT)
selected_forg = random.sample(forg_images, LIMIT)

print(f"Selected - Authentic: {len(selected_auth)}, Forged: {len(selected_forg)}")

# Split ratios
train_ratio = 0.70
val_ratio = 0.15

# Process authentic
for img in selected_auth:
    r = random.random()
    if r < train_ratio:
        dest = os.path.join(EQUAL_DIR, 'train', 'authentic', img.name)
    elif r < train_ratio + val_ratio:
        dest = os.path.join(EQUAL_DIR, 'val', 'authentic', img.name)
    else:
        dest = os.path.join(EQUAL_DIR, 'test', 'authentic', img.name)
    shutil.copy2(img, dest)

# Process forged
for img in selected_forg:
    r = random.random()
    if r < train_ratio:
        dest = os.path.join(EQUAL_DIR, 'train', 'forged', img.name)
    elif r < train_ratio + val_ratio:
        dest = os.path.join(EQUAL_DIR, 'val', 'forged', img.name)
    else:
        dest = os.path.join(EQUAL_DIR, 'test', 'forged', img.name)
    shutil.copy2(img, dest)

# Print statistics
print("\n✅ EQUAL dataset created (2000 authentic + 2000 forged)")
print("\nDataset Statistics:")
for split in ['train', 'val', 'test']:
    auth_cnt = len(list(Path(os.path.join(EQUAL_DIR, split, 'authentic')).glob('*.*')))
    forg_cnt = len(list(Path(os.path.join(EQUAL_DIR, split, 'forged')).glob('*.*')))
    print(f"  {split}: Authentic={auth_cnt}, Forged={forg_cnt}")