import io
import threading
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from diffusers import SanaSprintPipeline
from peft import PeftModel
from pathlib import Path
import os

app = FastAPI(title="Local DiT Image Generator API with LoRA Support")

# Allow requests from the React dev server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Prevent concurrent requests from colliding on the GPU
gpu_lock = threading.Lock()

# Model configuration
MODEL_ID = os.getenv("MODEL_ID", "Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers")
LORA_PATH = os.getenv("LORA_PATH", None)  # Set to trained LoRA path
TORCH_DTYPE = torch.bfloat16

print(f"Loading {MODEL_ID}...")

# Load base pipeline
pipe = SanaSprintPipeline.from_pretrained(
    MODEL_ID,
    torch_dtype=TORCH_DTYPE,
)

# Load LoRA if specified
if LORA_PATH and Path(LORA_PATH).exists():
    print(f"Loading LoRA from: {LORA_PATH}")
    pipe.transformer = PeftModel.from_pretrained(pipe.transformer, LORA_PATH)
    print("LoRA loaded successfully!")
else:
    if LORA_PATH:
        print(f"Warning: LoRA path not found: {LORA_PATH}")
    print("Running base model without LoRA")

# Memory optimization
if torch.cuda.is_available():
    pipe.enable_sequential_cpu_offload()
    print("Model loaded with sequential CPU offload (VRAM optimized)")
else:
    pipe.to("cpu")
    print("Model loaded on CPU")

print("Model loaded and ready.")


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, description="Text description of the image")
    negative_prompt: str = Field(default="", description="Negative prompt")
    steps: int = Field(default=20, ge=1, le=50, description="Number of denoising steps")
    guidance_scale: float = Field(default=4.5, ge=1.0, le=15.0, description="CFG scale")
    width: int = Field(default=1024, ge=256, le=1024, description="Image width")
    height: int = Field(default=1024, ge=256, le=1024, description="Image height")
    seed: int = Field(default=-1, description="Random seed (-1 for random)")


class ModelInfo(BaseModel):
    model_id: str
    lora_path: str | None
    lora_loaded: bool
    cuda_available: bool
    device: str


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "cuda_available": torch.cuda.is_available(),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }


@app.get("/model/info", response_model=ModelInfo)
def model_info():
    return ModelInfo(
        model_id=MODEL_ID,
        lora_path=LORA_PATH,
        lora_loaded=LORA_PATH is not None and Path(LORA_PATH).exists(),
        cuda_available=torch.cuda.is_available(),
        device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    )


@app.post("/generate")
def generate_image(req: GenerateRequest):
    clean_prompt = req.prompt.strip()
    if not clean_prompt:
        raise HTTPException(status_code=400, detail="Prompt cannot be empty.")

    with gpu_lock:
        try:
            generator = None
            if req.seed >= 0:
                device = "cuda" if torch.cuda.is_available() else "cpu"
                generator = torch.Generator(device=device).manual_seed(req.seed)

            result = pipe(
                prompt=clean_prompt,
                negative_prompt=req.negative_prompt,
                num_inference_steps=req.steps,
                guidance_scale=req.guidance_scale,
                width=req.width,
                height=req.height,
                generator=generator,
            ).images[0]

            buf = io.BytesIO()
            result.save(buf, format="PNG")
            buf.seek(0)

            return StreamingResponse(buf, media_type="image/png")

        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            raise HTTPException(
                status_code=503,
                detail="GPU ran out of memory. Close other GPU apps and try again.",
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)