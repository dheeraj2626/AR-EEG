from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
import torch
import os

from backend.models.unet1d import UNet1D

# -----------------------------
# App
# -----------------------------
app = FastAPI(
    title="AI-EEG v2 API",
    description="Artifact-aware EEG denoising (eye-blink, motion, noise)",
    version="2.0"
)

# -----------------------------
# CORS (REQUIRED)
# -----------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # restrict later
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# -----------------------------
# Model
# -----------------------------
CHANNELS = 19
SAMPLES = 1000

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(
    BASE_DIR, "checkpoints", "unet_eeg_denoiser_v2.pt"
)

model = UNet1D(CHANNELS).to(DEVICE)

try:
    model.load_state_dict(
        torch.load(MODEL_PATH, map_location=DEVICE)
    )
except Exception as e:
    raise RuntimeError(f"Model loading failed: {e}")

model.eval()

# -----------------------------
# Schemas
# -----------------------------
class EEGRequest(BaseModel):
    windows: list  # (B, 19, 1000)

class EEGResponse(BaseModel):
    denoised_windows: list

# -----------------------------
# Utils
# -----------------------------
def pad_or_crop(x, target_len=1000):
    t = x.shape[-1]
    if t > target_len:
        return x[..., :target_len]
    if t < target_len:
        pad = target_len - t
        return np.pad(x, ((0,0),(0,0),(0,pad)), mode="constant")
    return x

# -----------------------------
# Routes
# -----------------------------
@app.get("/")
def root():
    return {
        "message": "AI-EEG v2 backend running",
        "model": "Artifact-aware UNet (residual)",
        "channels": CHANNELS
    }

@app.post("/denoise", response_model=EEGResponse)
def denoise(req: EEGRequest):
    try:
        windows = np.array(req.windows, dtype=np.float32)

        if windows.ndim != 3 or windows.shape[1] != CHANNELS:
            raise ValueError(
                f"Invalid EEG shape {windows.shape}, expected (B, 19, T)"
            )

        windows = pad_or_crop(windows, SAMPLES)

        x = torch.tensor(windows, device=DEVICE)

        with torch.no_grad():
            artifact = model(x)     # model predicts artifact
            clean = x - artifact    # residual denoising

        return {
            "denoised_windows": clean.cpu().numpy().tolist()
        }

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
