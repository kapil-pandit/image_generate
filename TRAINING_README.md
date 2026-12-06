# LoRA Training for Sana Sprint - Complete Guide

## Overview
This guide shows how to fine-tune the Sana Sprint 1.6B model using **LoRA (Low-Rank Adaptation)** on free datasets. Optimized for **4GB VRAM (RTX 3050 Laptop)**.

## Quick Start

### 1. Install Requirements
```bash
cd training
pip install -r requirements_train.txt
```

### 2. Download Free Datasets
```bash
# List available datasets
python prepare_datasets.py --list

# Download recommended datasets (3000 samples each for 4GB VRAM)
python prepare_datasets.py --datasets laion_aesthetics wikiart danbooru --max-samples 3000 --output-dir data
```

### 3. Train LoRA
```bash
# Basic training (2000 steps, rank 32)
python train_lora.py --train_data_dir data --max_steps 2000 --lora_rank 32

# For specific style/character (more steps, lower rank)
python train_lora.py --train_data_dir data --max_steps 4000 --lora_rank 16 --learning_rate 5e-5

# Resume from checkpoint
python train_lora.py --train_data_dir data --max_steps 4000 --resume output/lora/checkpoint-2000
```

### 4. Test Inference
```bash
python inference_lora.py --lora_path output/lora/final --prompt "your test prompt"
```

### 5. Run Server with LoRA
```bash
# Windows PowerShell
$env:LORA_PATH = "training/output/lora/final"
python server_lora.py

# Linux/Mac
export LORA_PATH="training/output/lora/final"
python server_lora.py
```

---

## Free Datasets Available

| Dataset | Description | Best For | Size |
|---------|-------------|----------|------|
| `laion_aesthetics` | LAION-Aesthetics 6.5+ | General quality, aesthetics | 50k |
| `laion_improved` | LAION-2B English aesthetic | Large-scale general | 100k |
| `wikiart` | Artworks with artist/style | Art styles, paintings | 20k |
| `danbooru` | Anime illustrations + tags | Anime, characters | 30k |
| `anime_faces` | Anime faces | Character faces | 15k |
| `unsplash` | Professional photography | Realistic, lighting | 10k |
| `flickr30k` | Images with 5 captions | Caption quality | 5k |
| `coco` | Objects/scenes + captions | Composition, objects | 20k |

### Dataset Combinations by Goal

| Goal | Recommended Datasets |
|------|---------------------|
| **General quality** | `laion_aesthetics` + `unsplash` + `coco` |
| **Anime/Illustration** | `danbooru` + `anime_faces` + `wikiart` |
| **Art styles** | `wikiart` + `laion_aesthetics` |
| **Photorealism** | `unsplash` + `laion_aesthetics` + `flickr30k` |
| **Custom style** | Your images + `laion_aesthetics` (for regularization) |

---

## Memory Optimization (Critical for 4GB VRAM)

The training script includes these optimizations:

```python
# In train_lora.py
gradient_checkpointing: bool = True      # Saves ~1.5GB
mixed_precision: str = "bf16"            # bfloat16 for RTX 3050
batch_size: int = 1                      # Minimum
gradient_accumulation_steps: int = 4     # Effective batch = 4
```

### VRAM Usage Breakdown
| Component | VRAM (approx) |
|-----------|---------------|
| Base model (frozen) | ~2.5 GB |
| LoRA params (rank 32) | ~50 MB |
| Gradients + optimizer | ~800 MB |
| Activations (with checkpointing) | ~400 MB |
| **Total** | **~3.8 GB** |

---

## LoRA Hyperparameters Guide

| Parameter | Default | Range | Effect |
|-----------|---------|-------|--------|
| `rank` | 32 | 8-64 | Capacity vs overfitting |
| `alpha` | 32 | =rank | Scaling factor |
| `dropout` | 0.05 | 0-0.1 | Regularization |
| `learning_rate` | 1e-4 | 1e-5 to 5e-4 | Training speed |
| `steps` | 2000 | 1000-10000 | Convergence |

### Recommended Settings by Use Case

| Use Case | Rank | Alpha | LR | Steps |
|----------|------|-------|-----|-------|
| **Style transfer** | 16-32 | 16-32 | 1e-4 | 2000-4000 |
| **Character consistency** | 8-16 | 8-16 | 5e-5 | 3000-6000 |
| **General quality** | 32-64 | 32-64 | 1e-4 | 4000-8000 |
| **Small dataset (<1k)** | 8-16 | 8-16 | 5e-5 | 1000-2000 |

---

## Custom Dataset Training

### 1. Prepare Your Images
```
my_style/
├── image1.jpg
├── image2.jpg
└── image3.png
```

### 2. Create Captions (JSON)
```json
{
  "image1": "masterpiece, best quality, oil painting style, vibrant colors",
  "image2": "masterpiece, best quality, oil painting style, portrait",
  "image3": "masterpiece, best quality, oil painting style, landscape"
}
```

### 3. Train with Custom Data
```bash
python prepare_datasets.py --custom-folder my_style --custom-captions captions.json --output-dir data_custom

python train_lora.py --train_data_dir data_custom --max_steps 3000 --lora_rank 16 --learning_rate 5e-5
```

### 4. Mix with Regularization Data (Recommended)
```bash
# Combine custom + regularization
python prepare_datasets.py --custom-folder my_style --custom-captions captions.json --datasets laion_aesthetics --max-samples 1000 --output-dir data_mixed
```

---

## Monitoring Training

### TensorBoard (Built-in)
```bash
tensorboard --logdir training/output/lora
```

### Weights & Biases (Optional)
```bash
python train_lora.py --wandb --wandb_project sana-lora --wandb_run_name my-experiment
```

### Key Metrics to Watch
- **Loss**: Should decrease steadily
- **LR**: Cosine decay from 1e-4 to 0
- **Validation images**: Generated every 500 steps

---

## Troubleshooting

### OOM Errors
```bash
# Reduce batch size further
--batch_size 1 --grad_accum 8

# Enable more offloading
# In train_lora.py: pipe.enable_sequential_cpu_offload()

# Reduce resolution
--resolution 768
```

### Slow Training
- Ensure `mixed_precision: "bf16"` (not fp16 on RTX 3050)
- Use `num_workers=0` on Windows
- Close other GPU apps

### Poor Quality Results
- Increase training steps
- Check caption quality (captions should be descriptive)
- Try lower learning rate (5e-5)
- Add more diverse training data

### LoRA Not Loading
```bash
# Verify path
ls training/output/lora/final/
# Should contain: adapter_config.json, adapter_model.safetensors

# Check server logs for: "LoRA loaded successfully!"
```

---

## Advanced: Multi-LoRA Training

Train multiple LoRAs and merge them:

```bash
# Train separate LoRAs
python train_lora.py --train_data_dir data_style --output_dir output/lora_style
python train_lora.py --train_data_dir data_character --output_dir output/lora_character

# Merge (using PEFT)
from peft import PeftModel
base = SanaSprintPipeline.from_pretrained(MODEL_ID).transformer
base = PeftModel.from_pretrained(base, "output/lora_style")
base = PeftModel.from_pretrained(base, "output/lora_character")
base = base.merge_and_unload()
base.save_pretrained("output/merged_lora")
```

---

## Expected Results

| Training Steps | Quality Improvement |
|----------------|---------------------|
| 500-1000 | Subtle style adaptation |
| 2000-4000 | Clear style/character consistency |
| 5000+ | Strong specialization, risk of overfitting |

**Typical 4GB VRAM training time**: ~2-4 hours for 2000 steps

---

## File Structure After Training

```
imageGenerator/
├── server.py              # Original server (base model)
├── server_lora.py         # Server with LoRA support
├── training/
│   ├── requirements_train.txt
│   ├── prepare_datasets.py    # Dataset downloader
│   ├── train_lora.py          # LoRA training
│   ├── inference_lora.py      # Test inference
│   ├── quickstart.py          # Interactive pipeline
│   ├── data/                  # Prepared datasets
│   │   ├── images/
│   │   └── metadata.jsonl
│   └── output/
│       └── lora/
│           ├── final/         # Final LoRA weights
│           │   ├── adapter_config.json
│           │   └── adapter_model.safetensors
│           ├── checkpoint-500/
│           ├── checkpoint-1000/
│           └── validation/    # Generated samples
```

---

## Next Steps

1. **Start small**: 1000 steps, rank 16, single dataset
2. **Iterate**: Check validation images every 500 steps
3. **Scale up**: Increase steps/rank based on results
4. **Deploy**: Use `server_lora.py` with `LORA_PATH` env var

Happy training! 🎨