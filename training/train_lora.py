#!/usr/bin/env python
"""
LoRA Training Script for Sana Sprint / DiT Models
Optimized for 4GB VRAM (RTX 3050 Laptop)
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
from peft import LoraConfig, get_peft_model, PeftModel
from diffusers import SanaSprintPipeline
from transformers import CLIPTextModel, CLIPTokenizer
import wandb  # optional


# =============================================================================
# CONFIGURATION
# =============================================================================

class TrainConfig:
    # Model
    model_id: str = "Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers"
    revision: Optional[str] = None
    
    # LoRA
    lora_rank: int = 32
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: list = None  # Auto-detect for Sana
    
    # Training
    batch_size: int = 1
    gradient_accumulation_steps: int = 4
    max_train_steps: int = 2000
    learning_rate: float = 1e-4
    lr_scheduler: str = "cosine"
    lr_warmup_steps: int = 100
    max_grad_norm: float = 1.0
    
    # Memory optimization (critical for 4GB VRAM)
    gradient_checkpointing: bool = True
    mixed_precision: str = "bf16"  # bf16 for RTX 3050
    allow_tf32: bool = True
    
    # Data
    train_data_dir: str = "training/data"
    resolution: int = 1024
    center_crop: bool = True
    random_flip: bool = True
    caption_column: str = "text"
    
    # Logging/Checkpointing
    output_dir: str = "training/output/lora"
    logging_steps: int = 10
    save_steps: int = 500
    validation_steps: int = 500
    validation_prompts: list = None
    seed: int = 42
    
    # Optional
    use_wandb: bool = False
    wandb_project: str = "sana-lora"
    wandb_run_name: Optional[str] = None
    resume_from_checkpoint: Optional[str] = None


def get_default_config():
    config = TrainConfig()
    config.target_modules = [
        "to_q", "to_k", "to_v", "to_out.0",  # Attention
        "ff.net.0.proj", "ff.net.2",          # Feed-forward
        "proj_in", "proj_out",                 # Projections
    ]
    config.validation_prompts = [
        "a beautiful sunset over mountains, highly detailed",
        "portrait of a cyberpunk character, neon lights",
        "anime style illustration, vibrant colors",
        "photorealistic forest landscape, golden hour",
    ]
    return config


# =============================================================================
# DATASET
# =============================================================================

class LoRADataset(Dataset):
    def __init__(self, data_dir, resolution=1024, center_crop=True, random_flip=True):
        self.data_dir = Path(data_dir)
        self.resolution = resolution
        
        # Load metadata
        metadata_path = self.data_dir / "metadata.jsonl"
        if not metadata_path.exists():
            raise FileNotFoundError(f"Metadata not found: {metadata_path}")
        
        self.samples = []
        with open(metadata_path) as f:
            for line in f:
                self.samples.append(json.loads(line.strip()))
        
        print(f"Loaded {len(self.samples)} samples from {data_dir}")
        
        # Transforms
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
            # Return a blank image if loading fails
            print(f"Warning: Failed to load {img_path}: {e}")
            image = torch.zeros(3, self.resolution, self.resolution)
        
        # Support both "caption" and "text" keys in metadata
        caption = sample.get("caption", sample.get("text", ""))
        
        return {
            "pixel_values": image,
            "caption": caption,
        }


# =============================================================================
# MODEL SETUP
# =============================================================================

def load_models(config: TrainConfig, accelerator: Accelerator):
    """Load pipeline and prepare for LoRA training."""
    
    print(f"Loading model: {config.model_id}")
    
    # Load pipeline without low_cpu_mem_usage to avoid meta tensors
    pipe = SanaSprintPipeline.from_pretrained(
        config.model_id,
        torch_dtype=torch.bfloat16 if config.mixed_precision == "bf16" else torch.float16,
        revision=config.revision,
        low_cpu_mem_usage=False,  # Avoid meta tensors for accelerator.prepare
    )
    
    # Enable gradient checkpointing for memory efficiency
    if config.gradient_checkpointing:
        pipe.transformer.enable_gradient_checkpointing()
        if hasattr(pipe, 'text_encoder'):
            pipe.text_encoder.gradient_checkpointing_enable()
    
    # Freeze base model (only LoRA params will be trainable)
    pipe.transformer.requires_grad_(False)
    pipe.vae.requires_grad_(False)
    if hasattr(pipe, 'text_encoder'):
        pipe.text_encoder.requires_grad_(False)
    
    # Store base transformer forward BEFORE applying LoRA
    base_transformer = pipe.transformer
    base_forward = base_transformer.forward
    
    # Configure LoRA
    lora_config = LoraConfig(
        r=config.lora_rank,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=config.target_modules,
        bias="none",
        task_type="FEATURE_EXTRACTION",  # Closest match for diffusion models
    )
    
    # Apply LoRA to transformer (this will make only LoRA params trainable)
    pipe.transformer = get_peft_model(pipe.transformer, lora_config)
    pipe.transformer.print_trainable_parameters()
    
    # Enable TF32 for faster training on Ampere+
    if config.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    
    # Create training forward that uses base model's forward directly (bypasses PEFT wrapper)
    def training_forward(hidden_states, encoder_hidden_states, timestep, guidance=None, 
                         encoder_attention_mask=None, attention_kwargs=None, return_dict=True):
        """Training forward that uses base model forward directly."""
        return base_forward(
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            timestep=timestep,
            guidance=guidance,
            encoder_attention_mask=encoder_attention_mask,
            attention_kwargs=attention_kwargs,
            return_dict=return_dict,
        )
    
    # Monkey-patch for training
    pipe.transformer.training_forward = training_forward
    
    return pipe


def encode_prompt(pipe, caption, accelerator):
    """Encode text prompt to embeddings."""
    with torch.no_grad():
        # Sana uses Gemma tokenizer - use a reasonable max length
        max_length = 256  # pipe.tokenizer.model_max_length can be very large
        inputs = pipe.tokenizer(
            caption,
            max_length=max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        
        # Move inputs to device (pipe components are offloaded)
        inputs = {k: v.to(accelerator.device) for k, v in inputs.items()}
        
        # Text encoder will be moved to GPU automatically by sequential offload
        prompt_embeds = pipe.text_encoder(**inputs).last_hidden_state
        return prompt_embeds


# =============================================================================
# TRAINING LOOP
# =============================================================================

def train(config: TrainConfig):
    # Initialize accelerator
    accelerator = Accelerator(
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        mixed_precision=config.mixed_precision,
        log_with="wandb" if config.use_wandb else None,
        project_dir=config.output_dir,
    )
    
    # Set seed
    set_seed(config.seed)
    
    # Create output dir
    Path(config.output_dir).mkdir(parents=True, exist_ok=True)
    
    # Save config
    with open(Path(config.output_dir) / "train_config.json", "w") as f:
        json.dump(config.__dict__, f, indent=2, default=str)
    
    # Load models
    pipe = load_models(config, accelerator)
    
    # Prepare dataset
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
        num_workers=0,  # Windows compatibility
        pin_memory=True,
    )
    
    # Optimizer (only LoRA params)
    # Get only trainable parameters (LoRA params)
    trainable_params = [p for p in pipe.transformer.parameters() if p.requires_grad]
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
    
    # Prepare with accelerator
    pipe.transformer, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
        pipe.transformer, optimizer, train_dataloader, lr_scheduler
    )
    
    # Now enable sequential CPU offload for memory efficiency
    # This moves components between CPU/GPU during forward/backward
    pipe.enable_sequential_cpu_offload()
    
    # Training loop
    global_step = 0
    progress_bar = tqdm(range(config.max_train_steps), disable=not accelerator.is_local_main_process)
    
    for epoch in range(math.ceil(config.max_train_steps / len(train_dataloader))):
        pipe.transformer.train()
        
        for step, batch in enumerate(train_dataloader):
            with accelerator.accumulate(pipe.transformer):
                # Get latents
                pixel_values = batch["pixel_values"].to(accelerator.device, dtype=torch.bfloat16)
                
                with torch.no_grad():
                    # VAE needs to be on device with correct dtype
                    # With sequential CPU offload, we need to ensure VAE is on GPU
                    # Handle different VAE output formats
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
                
                # Encode prompts
                prompt_embeds = encode_prompt(pipe, batch["caption"], accelerator)
                
                # Sample noise
                noise = torch.randn_like(latents)
                bsz = latents.shape[0]
                
                # Sample timesteps for trigflow (SCMScheduler uses 0 to num_train_timesteps)
                # The scheduler timesteps are in radians (0 to pi/2 for trigflow)
                timesteps = torch.randint(
                    0, pipe.scheduler.config.num_train_timesteps, (bsz,), device=latents.device
                ).long()
                
                # Convert timesteps to radians for trigflow
                # num_train_timesteps = 1000, so t in [0, 999] maps to [0, pi/2]
                t_rad = (timesteps.float() / pipe.scheduler.config.num_train_timesteps) * (torch.pi / 2)
                t_rad = t_rad.to(latents.device)
                while len(t_rad.shape) < len(latents.shape):
                    t_rad = t_rad.unsqueeze(-1)
                
                # Trigflow forward process: x_t = cos(t) * x_0 + sin(t) * noise
                cos_t = torch.cos(t_rad)
                sin_t = torch.sin(t_rad)
                noisy_latents = cos_t * latents + sin_t * noise
                
                # Target velocity for trigflow: dx/dt = -sin(t) * x_0 + cos(t) * noise
                target = -sin_t * latents + cos_t * noise
                
                # Predict noise (following pipeline's approach)
                # Prepare timestep for SCM (trigflow uses scm_timestep in [0, pi/2])
                scm_timestep = (timesteps.float() / pipe.scheduler.config.num_train_timesteps) * (torch.pi / 2)
                scm_timestep = scm_timestep.to(latents.device)
                
                # Expand timestep to match latent shape
                scm_timestep_expanded = scm_timestep
                while len(scm_timestep_expanded.shape) < len(noisy_latents.shape):
                    scm_timestep_expanded = scm_timestep_expanded.unsqueeze(-1)
                
                # Guidance
                guidance = torch.ones_like(timesteps) * 4.5
                guidance = guidance.to(latents.device)
                
                # Transformer forward using training_forward (bypasses PEFT wrapper issues)
                transformer_output = pipe.transformer.training_forward(
                    hidden_states=noisy_latents.to(dtype=pipe.transformer.dtype),
                    encoder_hidden_states=prompt_embeds.to(dtype=pipe.transformer.dtype),
                    timestep=scm_timestep,
                    guidance=guidance,
                    encoder_attention_mask=None,
                    attention_kwargs=None,
                    return_dict=False,
                )
                
                noise_pred = transformer_output[0] if isinstance(transformer_output, tuple) else transformer_output
                
                # Apply the same scaling as pipeline for trigflow
                # noise_pred = ((1 - 2*t) * x_t + (1 - 2*t + 2*t^2) * noise_pred) / sqrt(t^2 + (1-t)^2)
                # where t = scm_timestep_expanded
                numerator = (1 - 2 * scm_timestep_expanded) * noisy_latents + \
                           (1 - 2 * scm_timestep_expanded + 2 * scm_timestep_expanded**2) * noise_pred
                denominator = torch.sqrt(scm_timestep_expanded**2 + (1 - scm_timestep_expanded)**2)
                noise_pred = numerator / denominator
                noise_pred = noise_pred.float() * pipe.scheduler.config.sigma_data
                
                # Target is the original noise
                target = noise.float() * pipe.scheduler.config.sigma_data
                
                # Loss
                loss = F.mse_loss(noise_pred.float(), target.float(), reduction="mean")
                
                # Backward
                accelerator.backward(loss)
                
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(pipe.transformer.parameters(), config.max_grad_norm)
                
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()
            
            # Logging
            if accelerator.sync_gradients:
                progress_bar.update(1)
                global_step += 1
                
                if global_step % config.logging_steps == 0:
                    logs = {
                        "loss": loss.detach().item(),
                        "lr": lr_scheduler.get_last_lr()[0],
                        "step": global_step,
                    }
                    accelerator.log(logs, step=global_step)
                    progress_bar.set_postfix(logs)
                
                # Save checkpoint
                if global_step % config.save_steps == 0:
                    save_path = Path(config.output_dir) / f"checkpoint-{global_step}"
                    accelerator.save_state(save_path)
                    print(f"Saved checkpoint to {save_path}")
                
                # Validation
                if global_step % config.validation_steps == 0 and accelerator.is_local_main_process:
                    validate(pipe, config, accelerator, global_step)
                
                if global_step >= config.max_train_steps:
                    break
        
        if global_step >= config.max_train_steps:
            break
    
    # Final save
    accelerator.wait_for_everyone()
    if accelerator.is_local_main_process:
        final_path = Path(config.output_dir) / "final"
        pipe.transformer.save_pretrained(final_path)
        print(f"Training complete! LoRA saved to {final_path}")
    
    accelerator.end_training()


def validate(pipe, config, accelerator, step):
    """Generate validation images using the training pipeline."""
    pipe.transformer.eval()
    
    val_dir = Path(config.output_dir) / "validation" / f"step_{step}"
    val_dir.mkdir(parents=True, exist_ok=True)
    
    with torch.no_grad():
        for i, prompt in enumerate(config.validation_prompts):
            try:
                # Use the already loaded pipeline (with sequential CPU offload)
                image = pipe(
                    prompt=prompt,
                    num_inference_steps=20,
                    guidance_scale=4.5,
                    generator=torch.Generator(device=accelerator.device).manual_seed(config.seed + i),
                ).images[0]
                
                image.save(val_dir / f"val_{i:02d}.png")
            except Exception as e:
                print(f"Validation error for '{prompt}': {e}")
    
    pipe.transformer.train()
    print(f"Validation images saved to {val_dir}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Train LoRA for Sana Sprint")
    
    # Model
    parser.add_argument("--model_id", default="Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers")
    
    # LoRA
    parser.add_argument("--lora_rank", type=int, default=32)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    
    # Training
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--max_steps", type=int, default=2000)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--lr_scheduler", default="cosine")
    parser.add_argument("--warmup_steps", type=int, default=100)
    
    # Data
    parser.add_argument("--train_data_dir", default="training/data")
    parser.add_argument("--resolution", type=int, default=1024)
    
    # Output
    parser.add_argument("--output_dir", default="training/output/lora")
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--save_steps", type=int, default=500)
    parser.add_argument("--validation_steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    
    # Memory
    parser.add_argument("--mixed_precision", default="bf16", choices=["fp16", "bf16", "no"])
    parser.add_argument("--gradient_checkpointing", action="store_true", default=True)
    
    # Wandb
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--wandb_project", default="sana-lora")
    parser.add_argument("--wandb_run_name", default=None)
    
    # Resume
    parser.add_argument("--resume", default=None)
    
    args = parser.parse_args()
    
    # Build config
    config = get_default_config()
    for key, value in vars(args).items():
        if hasattr(config, key) and value is not None:
            setattr(config, key, value)
    
    # Map args
    config.gradient_accumulation_steps = args.grad_accum
    config.max_train_steps = args.max_steps
    config.use_wandb = args.wandb
    
    print("=" * 60)
    print("LoRA Training Configuration")
    print("=" * 60)
    for key, value in config.__dict__.items():
        print(f"  {key}: {value}")
    print("=" * 60)
    
    train(config)


if __name__ == "__main__":
    main()