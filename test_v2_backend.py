import requests
import numpy as np

URL = "http://127.0.0.1:8000/denoise"

dummy = np.zeros((1, 19, 1000), dtype=np.float32)
payload = {"windows": dummy.tolist()}

r = requests.post(URL, json=payload)

print("Status:", r.status_code)
print("Keys:", r.json().keys())
print("Shape:", np.array(r.json()["denoised_windows"]).shape)

