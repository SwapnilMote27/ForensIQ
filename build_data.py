# build_data.py
from src.preprocess import DatasetBuilder, ImagePreprocessor

print("=" * 60)
print("Building Image Forgery Dataset")
print("=" * 60)

# Check if raw_dataset exists
import os
if not os.path.exists('raw_dataset/authentic'):
    print("ERROR: raw_dataset/authentic folder not found!")
    print("Please create raw_dataset/authentic/ and add authentic images")
    exit(1)

if not os.path.exists('raw_dataset/forged'):
    print("ERROR: raw_dataset/forged folder not found!")
    print("Please create raw_dataset/forged/ and add forged images")
    exit(1)

# Count images
auth_count = len([f for f in os.listdir('raw_dataset/authentic') if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
forg_count = len([f for f in os.listdir('raw_dataset/forged') if f.lower().endswith(('.jpg', '.jpeg', '.png'))])

print(f"\nFound {auth_count} authentic images")
print(f"Found {forg_count} forged images")

if auth_count == 0 or forg_count == 0:
    print("\nERROR: No images found! Add images to the folders.")
    exit(1)

# Build the dataset
print("\nBuilding dataset splits (70% train, 15% val, 15% test)...")
builder = DatasetBuilder(train_ratio=0.70, val_ratio=0.15, random_seed=42)
stats = builder.build('raw_dataset/', 'dataset/')

print("\n✅ Dataset built successfully!")
print(f"\nStatistics:")
print(f"  Authentic - Train: {stats['authentic']['train']}, Val: {stats['authentic']['val']}, Test: {stats['authentic']['test']}")
print(f"  Forged    - Train: {stats['forged']['train']}, Val: {stats['forged']['val']}, Test: {stats['forged']['test']}")