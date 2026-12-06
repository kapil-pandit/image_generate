#!/usr/bin/env python
"""
Simplified LoRA Training for Sana Sprint
Uses standard diffusers training approach without pipeline wrapper issues.
"""

import os
import argparse
import json
import math
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
from accelerate import Accelerator
from accelerate.utils import set_seed
from peft import LoraConfig, get_peft_model
from diffusers import SanaSprintPipeline, AutoencoderDC, SanaTransformer2DModel
from transformers import GemmaTokenizer, Gemma2Model
import torch.nn as nn


# =============================================================================
# CONFIGURATION
# =============================================================================

class TrainConfig:
    model_id: str = "Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers"
    
    # LoRA
    lora_rank: int = 32
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: list = None
    
    # Training
    batch_size: int = 1
    gradient_accumulation_steps: int = 4
    max_train_steps: int = 2000
    learning_rate: float = 1e-4
    lr_scheduler: str = "cosine"
    lr_warmup_steps: int = 100
    max_grad_norm: float = 1.0
    
    # Memory optimization
    gradient_checkpointing: bool = True
    mixed_precision: str = "bf16"
    allow_tf32: bool = True
    
    # Data
    train_data_dir: str = "training/data"
    resolution: int = 1024
    center_crop: bool = True
    random_flip: bool = True
    
    # Logging/Checkpointing
    output_dir: str = "training/output/lora"
    logging_steps: int = 10
    save_steps: int = 500
    validation_steps: int = 500
    validation_prompts: list = None
    seed: int = 42
    
    def __post_init__(self):
        if self.target_modules is None:
            self.target_modules = [
                "to_q", "to_k", "to_v", "to_out.0",
                "ff.net.0.proj", "ff.net.2",
                "proj_in", "proj_out",
            ]
        if self.validation_prompts is None:
            self.validation_prompts = [
                "a beautiful sunset over mountains, highly detailed",
                "portrait of a cyberpunk character, neon lights",
                "anime style illustration, vibrant colors",
                "photorealistic forest landscape, golden hour",
            ]


# =============================================================================
# DATASET
# =============================================================================

class LoRADataset(Dataset):
    def __init__(self, data_dir, resolution=1024, center_crop=True, random_flip=True):
        self.data_dir = Path(data_dir)
        self.resolution = resolution
        
        metadata_path = self.data_dir / "metadata.jsonl"
        if not metadata_path.exists():
            raise FileNotFoundError(f"Metadata not found: {metadata_path}")
        
        self.samples = []
        with open(metadata_path) as f:
            for line in f:
                self.samples.append(json.loads(line.strip()))
        
        print(f"Loaded {len(self.samples)} samples from {data_dir}")
        
        self.transform = transforms.Compose([
            transforms.Resize(resolution, interpolation=transforms.InterpolationMode.LANCZOS),
            transforms.CenterCrop(resolution) if center_crop else transforms.RandomCrop(resolution),
            transforms.RandomHorizontalFlip() if random_flip else transforms.Lambda(lambda x: x),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        img_path = self.data_dir / "images" / sample["file_name"]
        
        try:
            image = Image.open(img_path).convert("RGB")
            image = self.transform(image)
        except Exception as e:
            print(f"Warning: Failed to load {img_path}: {e}")
            image = torch.zeros(3, self.resolution, self.resolution)
        
        caption = sample.get("caption", sample.get("text", ""))
        
        return {
            "pixel_values": image,
            "caption": caption,
        }


# =============================================================================
# MODEL LOADING
# =============================================================================

def load_models(config: TrainConfig, accelerator: Accelerator):
    """Load transformer with PEFT first, then create pipeline with sequential CPU offload."""
    
    print(f"Loading model from: {config.model_id}")
    dtype = torch.bfloat16 if config.mixed_precision == "bf16" else torch.float16
    
    # Load tokenizer and text encoder
    tokenizer = GemmaTokenizer.from_pretrained(config.model_id, subfolder="tokenizer")
    text_encoder = Gemma2Model.from_pretrained(
        config.model_id, 
        subfolder="text_encoder",
        torch_dtype=dtype,
        low_cpu_mem_usage=False,
    )
    
    # Load VAE
    vae = AutoencoderDC.from_pretrained(
        config.model_id,
        subfolder="vae",
        torch_dtype=dtype,
        low_cpu_mem_usage=False,
    )
    
    # Load transformer with low_cpu_mem_usage=False to avoid meta tensors
    transformer = SanaTransformer2DModel.from_pretrained(
        config.model_id,
        subfolder="transformer",
        torch_dtype=dtype,
        low_cpu_mem_usage=False,
    )
    
    # Add model_type to config for PEFT compatibility (FrozenDict)
    if 'model_type' not in transformer.config:
        transformer.config['model_type'] = "sana"
    
    # Enable gradient checkpointing
    if config.gradient_checkpointing:
        transformer.enable_gradient_checkpointing()
        text_encoder.gradient_checkpointing_enable()
    
    # Freeze base models
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    transformer.requires_grad_(False)
    
    # Configure LoRA
    lora_config = LoraConfig(
        r=config.lora_rank,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=[
            "to_q", "to_k", "to_v", "to_out.0",
            "ff.net.0.proj", "ff.net.2",
            "proj_in", "proj_out",
        ],
        bias="none",
    )
    
    # Apply LoRA to transformer (on CPU, before moving to device)
    transformer = get_peft_model(transformer, lora_config)
    transformer.print_trainable_parameters()
    
    # Enable TF32
    if config.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    
    # Create pipeline with the PEFT-wrapped transformer
    from diffusers import SanaSprintPipeline
    pipe = SanaSprintPipeline(
        tokenizer=GemmaTokenizer.from_pretrained(config.model_id, subfolder="tokenizer"),
        text_encoder=Gemma2Model.from_pretrained(
            config.model_id, subfolder="text_encoder", torch_dtype=torch.bfloat16
        ),
        vae=AutoencoderDC.from_pretrained(
            config.model_id, subfolder="vae", torch_dtype=torch.bfloat16
        ),
        transformer=transformer,
        scheduler=None,  # Will use default
    )
    
    # Enable sequential CPU offload for memory efficiency
    pipe.enable_sequential_cpu_offload()
    
    # Enable gradient checkpointing on pipeline components
    if config.gradient_checkpointing:
        pipe.transformer.enable_gradient_checkpointing()
        if hasattr(pipe, 'text_encoder'):
            pipe.text_encoder.gradient_checkpointing_enable()
    
    # Freeze base models (except LoRA params)
    pipe.vae.requires_grad_(False)
    pipe.text_encoder.requires_grad_(False)
    pipe.transformer.requires_grad_(False)
    # Re-enable gradients for LoRA params only
    for name, param in pipe.transformer.named_parameters():
        if "lora" in name:
            param.requires_grad_(True)
    
    return {
        "tokenizer": tokenizer,
        "text_encoder": text_encoder,
        "vae": vae,
        "transformer": transformer,
        "pipe": pipe,
    }


def encode_prompt_with_pipe(pipe, caption):
    """Encode text prompt to embeddings using pipeline's tokenizer and text encoder."""
    with torch.no_grad():
        inputs = pipe.tokenizer(
            caption,
            max_length=256,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        # Pipeline handles device placement
        inputs = {k: v.to(pipe.device) for k, v in inputs.items()}
        
        prompt_embeds = pipe.text_encoder(**inputs).last_hidden_state
        return prompt_embeds


# =============================================================================
# TRAINING LOOP
# =============================================================================

def train(config: TrainConfig):
    accelerator = Accelerator(
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        mixed_precision=config.mixed_precision,
        log_with=None,
        project_dir=config.output_dir,
    )
    
    set_seed(config.seed)
    Path(config.output_dir).mkdir(parents=True, exist_ok=True)
    
    # Save config
    with open(Path(config.output_dir) / "train_config.json", "w") as f:
        json.dump(config.__dict__, f, indent=2, default=str)
    
    # Load models (pipeline with sequential CPU offload)
    models = load_models(config, accelerator)
    tokenizer = models["tokenizer"]
    text_encoder = models["text_encoder"]
    vae = models["vae"]
    transformer = models["transformer"]
    pipe = models["pipe"]
    
    # Dataset
    train_dataset = LoRADataset(
        config.train_data_dir,
        resolution=config.resolution,
        center_crop=config.center_crop,
        random_flip=config.random_flip,
    )
    
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
    )
    
    # Optimizer (only LoRA params)
    trainable_params = [p for p in transformer.parameters() if p.requires_grad]
    print(f"Trainable parameters: {sum(p.numel() for p in trainable_params) / 1e6:.2f}M")
    
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=config.learning_rate,
        betas=(0.9, 0.999),
        weight_decay=1e-2,
        eps=1e-8,
    )
    
    # LR Scheduler
    from diffusers.optimization import get_scheduler
    lr_scheduler = get_scheduler(
        config.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=config.lr_warmup_steps * config.gradient_accumulation_steps,
        num_training_steps=config.max_train_steps * config.gradient_accumulation_steps,
    )
    
    # Prepare with accelerator (only transformer, optimizer, dataloader, scheduler)
    # Pipeline handles VAE/text_encoder device placement via sequential CPU offload
    transformer, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
        transformer, optimizer, train_dataloader, lr_scheduler
    )
    
    # Training loop
    global_step = 0
    progress_bar = tqdm(range(config.max_train_steps), disable=not accelerator.is_local_main_process)
    
    # Scheduler config for trigflow
    num_train_timesteps = 1000
    sigma_data = 0.5
    
    for epoch in range(math.ceil(config.max_train_steps / len(train_dataloader))):
        transformer.train()
        
        for step, batch in enumerate(train_dataloader):
            with accelerator.accumulate(transformer):
                # Get latents using pipeline's VAE (handles device placement)
                pixel_values = batch["pixel_values"]
                
                with torch.no_grad():
                    # VAE encode using pipeline (handles device placement with offload)
                    vae_output = pipe.vae.encode(pixel_values.to(dtype=pipe.vae.dtype))
                    if hasattr(vae_output, 'latent_dist'):
                        latents = vae_output.latent_dist.sample()
                    elif hasattr(vae_output, 'latents'):
                        latents = vae_output.latents
                    elif hasattr(vae_output, 'latent'):
                        latents = vae_output.latent
                    else:
                        latents = vae_output[0] if isinstance(vae_output, tuple) else vae_output
                    latents = latents * pipe.vae.config.scaling_factor
                
                # Encode prompts using pipeline's text encoder
                prompt_embeds = encode_prompt_with_pipe(pipe, batch["caption"])
                
                # Sample noise
                noise = torch.randn_like(latents)
                bsz = latents.shape[0]
                
                # Sample timesteps
                timesteps = torch.randint(
                    0, num_train_timesteps, (bsz,), device=latents.device
                ).long()
                
                # Trigflow forward process
                t_rad = (timesteps.float() / num_train_timesteps) * (torch.pi / 2)
                t_rad = t_rad.to(latents.device)
                while len(t_rad.shape) < len(latents.shape):
                    t_rad = t_rad.unsqueeze(-1)
                
                cos_t = torch.cos(t_rad)
                sin_t = torch.sin(t_rad)
                noisy_latents = cos_t * latents + sin_t * noise
                
                # Target velocity for trigflow: dx/dt = -sin(t) * x_0 + cos(t) * noise
                target = -sin_t * latents + cos_t * noise
                
                # Guidance
                guidance = torch.ones_like(timesteps, device=latents.device) * 4.5
                
                # Predict velocity
                model_pred = transformer(
                    hidden_states=noisy_latents,
                    encoder_hidden_states=prompt_embeds,
                    timestep=timesteps,
                    guidance=guidance,
                ).sample
                
                # Loss
                loss = F.mse_loss(model_pred.float(), target.float(), reduction="mean")
                
                # Backward
                accelerator.backward(loss)
                
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(transformer.parameters(), config.max_grad_norm)
                
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()
            
            if accelerator.sync_gradients:
                progress_bar.update(1)
                global_step += 1
                
                if global_step % config.logging_steps == 0:
                    logs = {"loss": loss.detach().item(), "lr": lr_scheduler.get_last_lr()[0], "step": global_step}
                    accelerator.log(logs, step=global_step)
                    progress_bar.set_postfix(logs)
                
                if global_step % config.save_steps == 0:
                    save_path = Path(config.output_dir) / f"checkpoint-{global_step}"
                    accelerator.save_state(save_path)
                    print(f"Saved checkpoint to {save_path}")
                
                if global_step % config.validation_steps == 0 and accelerator.is_local_main_process:
                    validate_with_pipe(pipe, transformer, config, accelerator, global_step)
                
                if global_step >= config.max_train_steps:
                    break
        
        if global_step >= config.max_train_steps:
            break
    
    # Final save
    accelerator.wait_for_everyone()
    if accelerator.is_local_main_process:
        final_path = Path(config.output_dir) / "final"
        transformer.save_pretrained(final_path)
        print(f"Training complete! LoRA saved to {final_path}")
    
    accelerator.end_training()


def validate_with_pipe(pipe, transformer, config, accelerator, step):
    """Generate validation images using pipeline."""
    transformer.eval()
    
    val_dir = Path(config.output_dir) / "validation" / f"step_{step}"
    val_dir.mkdir(parents=True, exist_ok=True)
    
    with torch.no_grad():
        for i, prompt in enumerate(config.validation_prompts):
            try:
                # Generate using pipeline (handles all device placement)
                image = pipe(
                    prompt=prompt,
                    num_inference_steps=20,
                    guidance_scale=4.5,
                    generator=torch.Generator(device=pipe.device).manual_seed(config.seed + i),
                ).images[0]
                
                image.save(val_dir / f"val_{i:02d}.png")
            except Exception as e:
                print(f"Validation error for '{prompt}': {e}")
    
    transformer.train()
    print(f"Validation images saved to {val_dir}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Train LoRA for Sana Sprint (Simple)")
    
    parser.add_argument("--model_id", default="Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers")
    parser.add_argument("--lora_rank", type=int, default=32)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--max_steps", type=int, default=2000)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--lr_scheduler", default="cosine")
    parser.add_argument("--warmup_steps", type=int, default=100)
    parser.add_argument("--train_data_dir", default="training/data")
    parser.add_argument("--resolution", type=int, default=1024)
    parser.add_argument("--output_dir", default="training/output/lora")
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--save_steps", type=int, default=500)
    parser.add_argument("--validation_steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mixed_precision", default="bf16", choices=["fp16", "bf16", "no"])
    parser.add_argument("--gradient_checkpointing", action="store_true", default=True)
    
    args = parser.parse_args()
    
    config = TrainConfig()
    for key, value in vars(args).items():
        if hasattr(config, key) and value is not None:
            setattr(config, key, value)
    
    config.gradient_accumulation_steps = args.grad_accum
    config.max_train_steps = args.max_steps
    
    print("=" * 60)
    print("LoRA Training Configuration (Simple)")
    print("=" * 60)
    for key, value in config.__dict__.items():
        print(f"  {key}: {value}")
    print("=" * 60)
    
    train(config)


if __name__ == "__main__":
    main()