import io
import threading
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from diffusers import SanaSprintPipeline

app = FastAPI(title="Local DiT Image Generator API")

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

# Load the Diffusion Transformer pipeline once at startup
MODEL_ID = "Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers"
print(f"Loading {MODEL_ID}...")

pipe = SanaSprintPipeline.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.bfloat16,
)
# Offload unused submodules to system RAM to keep VRAM usage low
if torch.cuda.is_available():
    pipe.enable_sequential_cpu_offload()  # More memory efficient than model_cpu_offload
else:
    pipe.to("cpu")
print("Model loaded and ready.")


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, description="Text description of the image")
    steps: int = Field(default=2, ge=1, le=20, description="Number of denoising steps")
    guidance_scale: float = Field(default=4.5, ge=1.0, le=15.0, description="CFG scale")
    seed: int = Field(default=-1, description="Random seed (-1 for random)")


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "cuda_available": torch.cuda.is_available(),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }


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
                num_inference_steps=req.steps,
                guidance_scale=req.guidance_scale,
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