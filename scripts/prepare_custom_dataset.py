"""
Smart Park — Custom Dataset Preparation Script
Takes CVAT-exported YOLO format annotations and prepares them for Ultralytics training.
Also supports merging with existing Roboflow datasets.

Usage:
    python scripts/prepare_custom_dataset.py --input ./raw_photos --output ./data/custom_dataset
"""

import os
import shutil
import random
import argparse
import yaml
from pathlib import Path


def prepare_dataset(input_dir: str, output_dir: str, split_ratio=(0.8, 0.1, 0.1), merge_with=None):
    """
    Prepare a YOLO-format dataset from raw annotated images.
    
    Args:
        input_dir: Directory containing images and YOLO .txt labels
        output_dir: Where to create the train/val/test split
        split_ratio: (train, val, test) ratios
        merge_with: Optional path to existing dataset to merge with
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    
    # Find all image files
    image_extensions = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
    images = []
    for ext in image_extensions:
        images.extend(input_path.rglob(f'*{ext}'))
        images.extend(input_path.rglob(f'*{ext.upper()}'))
    
    images = list(set(images))  # Deduplicate
    print(f"Found {len(images)} images in {input_dir}")
    
    # Filter to only images that have corresponding label files
    paired = []
    missing_labels = []
    for img in images:
        label_path = img.with_suffix('.txt')
        # Also check in a 'labels' subdirectory
        alt_label = input_path / 'labels' / img.stem
        alt_label = alt_label.with_suffix('.txt')
        
        if label_path.exists():
            paired.append((img, label_path))
        elif alt_label.exists():
            paired.append((img, alt_label))
        else:
            missing_labels.append(img.name)
    
    if missing_labels:
        print(f"WARNING: {len(missing_labels)} images have no labels (skipping):")
        for name in missing_labels[:5]:
            print(f"  - {name}")
        if len(missing_labels) > 5:
            print(f"  ... and {len(missing_labels)-5} more")
    
    print(f"Paired: {len(paired)} image-label pairs")
    
    if not paired:
        print("ERROR: No image-label pairs found. Make sure .txt label files are alongside images.")
        return
    
    # Shuffle and split
    random.shuffle(paired)
    n = len(paired)
    n_train = int(n * split_ratio[0])
    n_val = int(n * split_ratio[1])
    
    splits = {
        'train': paired[:n_train],
        'valid': paired[n_train:n_train+n_val],
        'test': paired[n_train+n_val:],
    }
    
    print(f"Split: train={len(splits['train'])}, val={len(splits['valid'])}, test={len(splits['test'])}")
    
    # Create output directories
    for split_name in ['train', 'valid', 'test']:
        (output_path / split_name / 'images').mkdir(parents=True, exist_ok=True)
        (output_path / split_name / 'labels').mkdir(parents=True, exist_ok=True)
    
    # Copy files
    for split_name, pairs in splits.items():
        for img_path, label_path in pairs:
            shutil.copy2(img_path, output_path / split_name / 'images' / img_path.name)
            shutil.copy2(label_path, output_path / split_name / 'labels' / (img_path.stem + '.txt'))
    
    # Merge with existing dataset if specified
    if merge_with:
        merge_path = Path(merge_with)
        if merge_path.exists():
            print(f"\nMerging with existing dataset: {merge_with}")
            for split_name in ['train', 'valid', 'test']:
                src_images = merge_path / split_name / 'images'
                src_labels = merge_path / split_name / 'labels'
                if src_images.exists():
                    for f in src_images.iterdir():
                        if f.suffix.lower() in image_extensions:
                            shutil.copy2(f, output_path / split_name / 'images' / f.name)
                if src_labels.exists():
                    for f in src_labels.iterdir():
                        if f.suffix == '.txt':
                            shutil.copy2(f, output_path / split_name / 'labels' / f.name)
            
            # Count merged totals
            for split_name in ['train', 'valid', 'test']:
                count = len(list((output_path / split_name / 'images').iterdir()))
                print(f"  {split_name}: {count} images (after merge)")
    
    # Generate data.yaml
    data_yaml = {
        'path': str(output_path.resolve()),
        'train': 'train/images',
        'val': 'valid/images',
        'test': 'test/images',
        'names': {0: 'two_wheeler'},
        'nc': 1,
    }
    
    yaml_path = output_path / 'data.yaml'
    with open(yaml_path, 'w') as f:
        yaml.dump(data_yaml, f, default_flow_style=False)
    
    print(f"\n✅ Dataset prepared at: {output_path}")
    print(f"📄 data.yaml saved to: {yaml_path}")
    print(f"\nTo train on Google Colab, upload this folder and run:")
    print(f"  model.train(data='{yaml_path.name}', epochs=30, imgsz=640)")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Prepare custom dataset for YOLOv8 training')
    parser.add_argument('--input', required=True, help='Directory with annotated images')
    parser.add_argument('--output', default='./data/custom_dataset', help='Output directory')
    parser.add_argument('--merge-with', default=None, help='Path to existing dataset to merge with')
    parser.add_argument('--train-ratio', type=float, default=0.8)
    parser.add_argument('--val-ratio', type=float, default=0.1)
    
    args = parser.parse_args()
    test_ratio = 1.0 - args.train_ratio - args.val_ratio
    
    prepare_dataset(
        args.input,
        args.output,
        split_ratio=(args.train_ratio, args.val_ratio, test_ratio),
        merge_with=args.merge_with,
    )
