from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import numpy as np
import torch

from backend.models.unet1d import UNet1D

# -----------------------------
# App
# -----------------------------
app = FastAPI(
    title="AI-EEG v2 API",
    description="Artifact-aware EEG denoising (eye-blink, motion, noise)",
    version="2.0"
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# -----------------------------
# Model
# -----------------------------
CHANNELS = 19
SAMPLES = 1000

model = UNet1D(CHANNELS).to(DEVICE)
model.load_state_dict(
    torch.load(
        "backend/checkpoints/unet_eeg_denoiser_v2.pt",
        map_location=DEVICE
    )
)
model.eval()

# -----------------------------
# Schemas
# -----------------------------
class EEGRequest(BaseModel):
    windows: list  # (N, 19, 1000)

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
        "model": "Artifact-aware UNet",
        "channels": 19
    }

@app.post("/denoise", response_model=EEGResponse)
def denoise_eeg(req: EEGRequest):
    try:
        windows = np.array(req.windows, dtype=np.float32)

        if windows.ndim != 3:
            raise ValueError("Input must be 3D (N, C, T)")
        if windows.shape[1] != CHANNELS:
            raise ValueError("Expected 19 EEG channels")

        windows = pad_or_crop(windows, SAMPLES)

        x = torch.tensor(windows, device=DEVICE)

        with torch.no_grad():
            y = model(x)

        y = y.cpu().numpy()

        return {"denoised_windows": y.tolist()}

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
