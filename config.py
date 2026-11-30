"""Integrity checks and GenImage reference counts for the released E18 detector."""
import hashlib
from pathlib import Path

CKPT = Path(__file__).resolve().parent / "checkpoints" / "best.pth"
WEIGHT_SHA = "af2344428a542a22a3cd5aa9a59d74918207aa352482054cc4a2d213d1dfda6d"
MAN_SHA = "12d1d1e2fb5e531739c5e6145624f56ba28817b2ce02aa03e4cfd94d939ee90c"
SCORES = {
    "BigGAN": (11997, 12000), "Midjourney": (11978, 12000),
    "Wukong": (11995, 12000), "SD1.4": (11997, 12000), "SD1.5": (15990, 16000),
    "ADM": (11993, 12000), "GLIDE": (11997, 12000), "VQDM": (11997, 12000),
}

def require(path, want):
    digest = hashlib.sha256()
    with Path(path).open("rb") as fp:
        for block in iter(lambda: fp.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != want:
        raise ValueError(f"SHA256 mismatch: {path}; expected {want}, got {digest.hexdigest()}")
