#!/usr/bin/env python
"""
LoRA Inference Script
Load trained LoRA weights and generate images
"""

import argparse
import torch
from pathlib import Path
from diffusers import SanaSprintPipeline
from peft import PeftModel
from PIL import Image


def load_pipeline_with_lora(
    base_model_id: str,
    lora_path: str,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
):
    """Load base pipeline and apply LoRA weights."""
    
    print(f"Loading base model: {base_model_id}")
    pipe = SanaSprintPipeline.from_pretrained(
        base_model_id,
        torch_dtype=dtype,
    )
    
    print(f"Loading LoRA from: {lora_path}")
    pipe.transformer = PeftModel.from_pretrained(pipe.transformer, lora_path)
    
    pipe = pipe.to(device)
    
    # Memory optimization
    if device == "cuda":
        pipe.enable_sequential_cpu_offload()
        # pipe.enable_vae_slicing()  # Optional
        # pipe.enable_vae_tiling()   # Optional
    
    return pipe


def generate_image(
    pipe,
    prompt: str,
    negative_prompt: str = "",
    num_inference_steps: int = 20,
    guidance_scale: float = 4.5,
    width: int = 1024,
    height: int = 1024,
    seed: int = -1,
):
    """Generate a single image."""
    
    generator = None
    if seed >= 0:
        generator = torch.Generator(device=pipe.device).manual_seed(seed)
    
    result = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        width=width,
        height=height,
        generator=generator,
    ).images[0]
    
    return result


def batch_generate(
    pipe,
    prompts: list,
    output_dir: str,
    **generation_kwargs
):
    """Generate multiple images."""
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for i, prompt in enumerate(prompts):
        print(f"Generating {i+1}/{len(prompts)}: {prompt[:60]}...")
        image = generate_image(pipe, prompt, **generation_kwargs)
        
        # Save with sanitized filename
        safe_name = "".join(c if c.isalnum() or c in "._- " else "_" for c in prompt[:50])
        filename = f"{i:04d}_{safe_name}.png"
        image.save(output_dir / filename)
    
    print(f"Saved {len(prompts)} images to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Generate images with trained LoRA")
    
    parser.add_argument("--base_model", default="Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers")
    parser.add_argument("--lora_path", required=True, help="Path to trained LoRA weights")
    parser.add_argument("--prompt", default="a beautiful sunset over mountains, highly detailed")
    parser.add_argument("--negative_prompt", default="")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--guidance", type=float, default=4.5)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=-1)
    parser.add_argument("--output", default="training/output/generated")
    parser.add_argument("--batch_file", help="Text file with prompts (one per line)")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    
    args = parser.parse_args()
    
    # Load pipeline
    dtype = torch.bfloat16 if args.device == "cuda" else torch.float32
    pipe = load_pipeline_with_lora(args.base_model, args.lora_path, args.device, dtype)
    
    # Generate
    if args.batch_file:
        with open(args.batch_file) as f:
            prompts = [line.strip() for line in f if line.strip()]
        batch_generate(
            pipe, prompts, args.output,
            negative_prompt=args.negative_prompt,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance,
            width=args.width,
            height=args.height,
            seed=args.seed,
        )
    else:
        image = generate_image(
            pipe, args.prompt,
            negative_prompt=args.negative_prompt,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance,
            width=args.width,
            height=args.height,
            seed=args.seed,
        )
        
        output_path = Path(args.output)
        output_path.mkdir(parents=True, exist_ok=True)
        
        safe_name = "".join(c if c.isalnum() or c in "._- " else "_" for c in args.prompt[:50])
        filename = f"generated_{safe_name}.png"
        image.save(output_path / filename)
        print(f"Saved to {output_path / filename}")


if __name__ == "__main__":
    main()