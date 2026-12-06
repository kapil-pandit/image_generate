#!/usr/bin/env python
"""
Quick Start Script for LoRA Training Pipeline
Runs the complete pipeline: download data -> train LoRA -> test inference
"""

import subprocess
import sys
import os
from pathlib import Path


def run_cmd(cmd, desc, cwd=None):
    """Run command with error handling."""
    print(f"\n{'='*60}")
    print(f"STEP: {desc}")
    print(f"CMD: {cmd}")
    print(f"{'='*60}")
    
    result = subprocess.run(cmd, shell=True, cwd=cwd)
    if result.returncode != 0:
        print(f"ERROR: {desc} failed with code {result.returncode}")
        return False
    return True


def main():
    base_dir = Path(__file__).parent.parent
    training_dir = base_dir / "training"
    
    print("Sana Sprint LoRA Training Pipeline")
    print("==================================")
    print(f"Base directory: {base_dir}")
    print(f"Training directory: {training_dir}")
    
    # Check VRAM
    import torch
    if torch.cuda.is_available():
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"GPU: {torch.cuda.get_device_name(0)} ({vram_gb:.1f} GB VRAM)")
        if vram_gb < 6:
            print("WARNING: Low VRAM detected. Using memory-optimized settings.")
    else:
        print("WARNING: No CUDA GPU detected. Training will be very slow on CPU.")
        return
    
    # Step 1: Prepare datasets
    print("\nAvailable free datasets:")
    print("  1. laion_aesthetics - High aesthetic quality (general)")
    print("  2. wikiart - Art styles and artists")
    print("  3. danbooru - Anime/illustration with detailed tags")
    print("  4. unsplash - High-quality photography")
    print("  5. coco - Objects and scenes with captions")
    
    datasets = input("\nDatasets to use (space-separated, default: laion_aesthetics wikiart danbooru): ").strip()
    if not datasets:
        datasets = "laion_aesthetics wikiart danbooru"
    
    max_samples = input("Max samples per dataset (default: 3000 for 4GB VRAM): ").strip()
    max_samples = int(max_samples) if max_samples else 3000
    
    # Step 1: Download and prepare data
    if not run_cmd(
        f'python prepare_datasets.py --datasets {datasets} --max-samples {max_samples} --output-dir data',
        "Download and prepare datasets",
        cwd=training_dir
    ):
        return
    
    # Step 2: Train LoRA
    steps = input("\nTraining steps (default: 2000): ").strip()
    steps = int(steps) if steps else 2000
    
    rank = input("LoRA rank (default: 32): ").strip()
    rank = int(rank) if rank else 32
    
    if not run_cmd(
        f'python train_lora.py --train_data_dir data --max_steps {steps} --lora_rank {rank} '
        f'--batch_size 1 --grad_accum 4 --learning_rate 1e-4 --mixed_precision bf16 '
        f'--output_dir output/lora_{datasets.replace(" ", "_")}',
        "Train LoRA",
        cwd=training_dir
    ):
        return
    
    # Step 3: Test inference
    lora_output = training_dir / f"output/lora_{datasets.replace(' ', '_')}/final"
    if lora_output.exists():
        test_prompt = input("\nTest prompt (default: 'a beautiful sunset over mountains'): ").strip()
        if not test_prompt:
            test_prompt = "a beautiful sunset over mountains, highly detailed"
        
        run_cmd(
            f'python inference_lora.py --lora_path "{lora_output}" --prompt "{test_prompt}" '
            f'--steps 20 --guidance 4.5 --output output/test',
            "Test inference",
            cwd=training_dir
        )
    
    # Step 4: Start server with LoRA
    print("\n" + "="*60)
    print("TRAINING COMPLETE!")
    print("="*60)
    print(f"LoRA saved to: {lora_output}")
    print("\nTo start server with your trained LoRA:")
    print(f"  $env:LORA_PATH = \"{lora_output}\"")
    print(f"  python server_lora.py")
    print("\nOr on Linux/Mac:")
    print(f"  export LORA_PATH=\"{lora_output}\"")
    print(f"  python server_lora.py")


if __name__ == "__main__":
    main()