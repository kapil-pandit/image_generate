#!/usr/bin/env python
"""
Free Dataset Preparation for LoRA Training
Supports both HuggingFace datasets (with HF_TOKEN for speed) and local custom datasets.
"""

import os
import json
import argparse
from pathlib import Path
from datasets import load_dataset
from PIL import Image
from tqdm import tqdm
import torch

# =============================================================================
# CONFIGURATION
# =============================================================================

# Set HF_TOKEN environment variable for faster downloads
# export HF_TOKEN="your_token_here"  (Linux/Mac)
# $env:HF_TOKEN = "your_token_here"  (Windows PowerShell)
HF_TOKEN = os.getenv("HF_TOKEN", None)

# =============================================================================
# WORKING DATASETS (Require HF_TOKEN for good speed)
# =============================================================================

HF_DATASETS = {
    "wikiart": {
        "name": "huggan/wikiart",
        "split": "train",
        "image_column": "image",
        "caption_columns": ["artist", "genre", "style"],
        "is_classlabel": True,
        "description": "WikiArt - 80k+ artworks with artist/genre/style (ClassLabels)",
        "max_samples": 20000,
    },
    "naruto": {
        "name": "lambdalabs/naruto-blip-captions",
        "split": "train",
        "image_column": "image",
        "caption_columns": ["text"],
        "description": "Naruto anime characters with BLIP captions",
        "max_samples": 5000,
    },
    "pokemon": {
        "name": "lambdalabs/pokemon-blip-captions",
        "split": "train",
        "image_column": "image",
        "caption_columns": ["text"],
        "description": "Pokemon images with BLIP captions (gated, needs auth)",
        "max_samples": 10000,
    },
    "flickr30k": {
        "name": "nlphuji/flickr30k",
        "split": "test",
        "image_column": "image",
        "caption_columns": ["caption"],
        "description": "Flickr30k - 31k images with 5 captions each",
        "max_samples": 5000,
    },
}

# =============================================================================
# LOCAL CUSTOM DATASET (RECOMMENDED FOR QUICK START)
# =============================================================================

def create_custom_dataset(image_folder, caption_file=None, image_size=1024, recursive=True):
    """Create dataset from local images with optional caption file."""
    samples = []
    image_extensions = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tiff'}
    
    if recursive:
        image_files = list(Path(image_folder).rglob("*"))
    else:
        image_files = list(Path(image_folder).glob("*"))
    
    image_files = [f for f in image_files if f.suffix.lower() in image_extensions]
    
    if not image_files:
        print(f"No images found in {image_folder}")
        return samples
    
    # Load captions if provided
    captions = {}
    if caption_file and Path(caption_file).exists():
        print(f"Loading captions from {caption_file}")
        with open(caption_file, encoding="utf-8") as f:
            if caption_file.endswith('.json'):
                captions = json.load(f)
            elif caption_file.endswith(('.txt', '.tsv', '.csv')):
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    # Try tab-separated first
                    parts = line.split('\t', 1)
                    if len(parts) == 2:
                        captions[parts[0]] = parts[1]
                    else:
                        # Try comma-separated
                        parts = line.split(',', 1)
                        if len(parts) == 2:
                            captions[parts[0]] = parts[1]
                        else:
                            captions[parts[0]] = ""
    
    print(f"Loading {len(image_files)} images from {image_folder}...")
    for img_path in tqdm(image_files, desc="Processing local images"):
        try:
            image = Image.open(img_path).convert("RGB")
            if image.size != (image_size, image_size):
                image = image.resize((image_size, image_size), Image.LANCZOS)
            
            # Get caption
            caption = captions.get(img_path.stem, "")
            if not caption:
                # Generate from filename
                caption = img_path.stem.replace("_", " ").replace("-", " ")
                # Add quality tags
                caption = f"masterpiece, best quality, {caption}"
            
            samples.append({
                "image": image,
                "caption": caption,
                "dataset": "custom",
                "path": str(img_path),
            })
        except Exception as e:
            print(f"  Error loading {img_path}: {e}")
    
    return samples


def load_hf_dataset(dataset_key, max_samples=None, image_size=1024):
    """Load dataset from HuggingFace Hub."""
    if dataset_key not in HF_DATASETS:
        raise ValueError(f"Unknown dataset: {dataset_key}. Available: {list(HF_DATASETS.keys())}")
    
    config = HF_DATASETS[dataset_key]
    max_samples = max_samples or config.get("max_samples", 10000)
    
    print(f"Loading {config['name']} (max {max_samples} samples)...")
    
    try:
        # Load with authentication if token provided
        dataset = load_dataset(
            config["name"], 
            split=config["split"], 
            streaming=True,
            token=HF_TOKEN,
        )
        dataset = dataset.take(max_samples)
        
        # Get class label mappings if needed
        classlabel_maps = {}
        if config.get("is_classlabel", False):
            # Need to load non-streaming to get features
            print("  Fetching class label mappings...")
            full_dataset = load_dataset(config["name"], split=config["split"], token=HF_TOKEN)
            for col in config["caption_columns"]:
                if col in full_dataset.features and hasattr(full_dataset.features[col], 'names'):
                    classlabel_maps[col] = full_dataset.features[col].names
            print(f"  Found {len(classlabel_maps)} class label columns")
        
        samples = []
        for item in tqdm(dataset, total=max_samples, desc=f"Processing {dataset_key}"):
            try:
                # Build caption from columns
                caption_parts = []
                for col in config["caption_columns"]:
                    if col in item:
                        val = item[col]
                        if config.get("is_classlabel", False) and col in classlabel_maps:
                            # Convert class index to name
                            if isinstance(val, int) and val < len(classlabel_maps[col]):
                                val = classlabel_maps[col][val]
                        caption_parts.append(str(val))
                
                caption = ", ".join(caption_parts)
                
                if not caption or len(caption) < 3:
                    continue
                
                # Add quality prefixes
                caption = f"masterpiece, best quality, {caption}"
                
                # Get image
                image = item[config["image_column"]]
                if not isinstance(image, Image.Image):
                    continue
                
                if image.mode != "RGB":
                    image = image.convert("RGB")
                
                if image.size != (image_size, image_size):
                    image = image.resize((image_size, image_size), Image.LANCZOS)
                
                samples.append({
                    "image": image,
                    "caption": caption,
                    "dataset": dataset_key,
                })
            except Exception as e:
                continue
        
        print(f"  Loaded {len(samples)} samples from {dataset_key}")
        return samples
        
    except Exception as e:
        print(f"  Error loading {dataset_key}: {e}")
        return []


def save_dataset(samples, output_dir, dataset_name="train_dataset"):
    """Save processed dataset to disk."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    metadata = []
    images_dir = output_dir / "images"
    images_dir.mkdir(exist_ok=True)
    
    print(f"Saving {len(samples)} samples to {output_dir}...")
    for i, sample in enumerate(tqdm(samples, desc="Saving")):
        img_filename = f"{dataset_name}_{i:06d}.png"
        img_path = images_dir / img_filename
        
        sample["image"].save(img_path)
        
        metadata.append({
            "file_name": img_filename,
            "text": sample["caption"],
            "dataset": sample.get("dataset", "unknown"),
        })
    
    with open(output_dir / "metadata.jsonl", "w", encoding="utf-8") as f:
        for item in metadata:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    
    print(f"Dataset saved to {output_dir}")
    print(f"  Images: {images_dir}")
    print(f"  Metadata: {output_dir / 'metadata.jsonl'}")


def create_sample_dataset(output_dir="data_sample", num_samples=20):
    """Create a small sample dataset for testing (generates placeholder images)."""
    print(f"Creating sample dataset with {num_samples} images...")
    
    samples = []
    prompts = [
        "masterpiece, best quality, anime girl, blue hair, school uniform",
        "masterpiece, best quality, landscape, mountains, sunset, photorealistic",
        "masterpiece, best quality, portrait, cyberpunk city, neon lights",
        "masterpiece, best quality, oil painting, flowers, vibrant colors",
        "masterpiece, best quality, watercolor, forest, misty morning",
        "masterpiece, best quality, pixel art, retro game, 16-bit",
        "masterpiece, best quality, 3d render, sci-fi vehicle, octane render",
        "masterpiece, best quality, sketch, charcoal, architecture",
        "masterpiece, best quality, fantasy, dragon, castle, epic",
        "masterpiece, best quality, minimal, geometric, clean lines",
    ]
    
    output_dir = Path(output_dir)
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    
    metadata = []
    for i in range(num_samples):
        # Create a simple colored image as placeholder
        from PIL import ImageDraw
        img = Image.new('RGB', (1024, 1024), color=(i*25, i*15, i*10))
        draw = ImageDraw.Draw(img)
        draw.text((50, 50), f"Sample {i+1}", fill=(255, 255, 255))
        
        img_filename = f"sample_{i:06d}.png"
        img_path = images_dir / img_filename
        img.save(img_path)
        
        caption = prompts[i % len(prompts)]
        metadata.append({
            "file_name": img_filename,
            "text": caption,
            "dataset": "sample",
        })
    
    with open(output_dir / "metadata.jsonl", "w", encoding="utf-8") as f:
        for item in metadata:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    
    print(f"Sample dataset created at {output_dir}")
    return str(output_dir)


def main():
    parser = argparse.ArgumentParser(description="Prepare datasets for LoRA training")
    
    # Data source options
    parser.add_argument("--datasets", nargs="+", default=[],
                        help="HF datasets to download (wikiart, naruto, pokemon, flickr30k)")
    parser.add_argument("--custom-folder", help="Local folder with custom images (RECOMMENDED)")
    parser.add_argument("--custom-captions", help="Caption file for custom images (JSON/TSV/CSV)")
    parser.add_argument("--create-sample", action="store_true", 
                        help="Create a small sample dataset for testing")
    
    # Processing options
    parser.add_argument("--max-samples", type=int, default=3000,
                        help="Max samples per HF dataset")
    parser.add_argument("--image-size", type=int, default=1024,
                        help="Target image size")
    parser.add_argument("--output-dir", default="data",
                        help="Output directory")
    parser.add_argument("--no-recursive", action="store_true",
                        help="Don't search subfolders for custom images")
    
    # Info
    parser.add_argument("--list", action="store_true", help="List available HF datasets")
    
    args = parser.parse_args()
    
    if args.list:
        print("Available HF datasets (require HF_TOKEN for good speed):")
        for key, config in HF_DATASETS.items():
            status = " (GATED)" if "gated" in config.get("description", "").lower() else ""
            print(f"  {key}: {config['description']}{status} (max: {config['max_samples']})")
        print("\nTip: Set HF_TOKEN environment variable for faster downloads")
        print("  Windows: \$env:HF_TOKEN = \"your_token\"")
        print("  Linux/Mac: export HF_TOKEN=\"your_token\"")
        return
    
    all_samples = []
    
    # Create sample dataset (quickest for testing)
    if args.create_sample:
        sample_dir = create_sample_dataset("data_sample", 20)
        print(f"\nSample dataset ready at: {sample_dir}")
        print("Test training with:")
        print(f"  python train_lora.py --train_data_dir {sample_dir} --max_steps 100")
        return
    
    # Load from HuggingFace datasets
    for dataset_key in args.datasets:
        samples = load_hf_dataset(
            dataset_key, 
            max_samples=args.max_samples,
            image_size=args.image_size
        )
        all_samples.extend(samples)
    
    # Load custom dataset (RECOMMENDED)
    if args.custom_folder:
        samples = create_custom_dataset(
            args.custom_folder,
            args.custom_captions,
            image_size=args.image_size,
            recursive=not args.no_recursive
        )
        all_samples.extend(samples)
    
    if not all_samples:
        print("\nNo samples loaded!")
        print("\nOptions:")
        print("  1. Use --create-sample to generate test data")
        print("  2. Use --custom-folder with your own images")
        print("  3. Use --datasets with HF_TOKEN set for HF datasets")
        return
    
    # Shuffle
    import random
    random.shuffle(all_samples)
    
    # Save
    save_dataset(all_samples, args.output_dir, "lora_train")
    
    print(f"\nTotal samples: {len(all_samples)}")
    print("Ready for training!")
    print(f"\nRun training with:")
    print(f"  python train_lora.py --train_data_dir {args.output_dir} --max_steps 2000")


if __name__ == "__main__":
    main()