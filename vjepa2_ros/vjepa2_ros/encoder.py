"""Frame decoding and V-JEPA 2 inference without a ROS dependency."""

import numpy as np
from PIL import Image

CHECKPOINT = "facebook/vjepa2-vitl-fpc64-256"


def decode(msg):
    """Read packed 8-bit pixels while respecting ROS row padding."""
    channels = {"rgb8": 3, "bgr8": 3, "mono8": 1, "rgba8": 4, "bgra8": 4}
    n = channels.get(msg.encoding)
    if n is None:
        raise ValueError(f"Unsupported image encoding {msg.encoding!r}")
    if min(msg.height, msg.width) < 1 or msg.step < msg.width * n:
        raise ValueError("Invalid image dimensions or row stride")
    raw = np.frombuffer(msg.data, dtype=np.uint8)
    if raw.size != msg.step * msg.height:
        raise ValueError("Image length does not match height and step")
    rows = raw.reshape(msg.height, msg.step)[:, : msg.width * n]
    pixels = rows.reshape(msg.height, msg.width, n)
    if n == 1:
        return np.repeat(pixels, 3, axis=2)
    rgb = pixels[:, :, :3]
    return rgb[:, :, ::-1] if msg.encoding.startswith("bgr") else rgb


def crop(rgb, size=256, shortest=292):
    """Resize by the short side, then take a square center crop."""
    h, w, _ = rgb.shape
    scale = shortest / min(h, w)
    width, height = max(shortest, int(scale * w)), max(shortest, int(scale * h))
    image = Image.fromarray(rgb).resize((width, height), Image.Resampling.BILINEAR)
    x, y = round((width - size) / 2), round((height - size) / 2)
    return np.asarray(image.crop((x, y, x + size, y + size)))


class Encoder:
    def __init__(self, model_id="tiny-random", device="cpu", offline=True):
        import torch
        from transformers import VJEPA2Config, VJEPA2Model

        self.device = torch.device(device)
        self.model_id = model_id
        if model_id == "tiny-random":
            # Use real encoder layers and a reproducible seed to test transport.
            config = VJEPA2Config(
                crop_size=32,
                frames_per_clip=64,
                hidden_size=64,
                num_hidden_layers=1,
                num_attention_heads=2,
                pred_hidden_size=64,
                pred_num_attention_heads=2,
                pred_num_hidden_layers=1,
            )
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(7)
                model = VJEPA2Model(config)
            self.size, self.shortest = 32, 36
        elif model_id == CHECKPOINT:
            model = VJEPA2Model.from_pretrained(
                model_id,
                revision="b3c1679b7c34d3255ef3547f27c7b226aefab26f",
                local_files_only=offline,
                use_safetensors=True,
            )
            self.size, self.shortest = 256, 292
        else:
            raise ValueError(f"Choose tiny-random or {CHECKPOINT}")
        self.model = model.to(self.device).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device)

    def prepare(self, rgb):
        return crop(rgb, self.size, self.shortest)

    def encode(self, frames):
        import torch

        if not 2 <= len(frames) <= 64 or len(frames) % 2:
            raise ValueError("Use an even clip length from 2 to 64")
        with torch.inference_mode():
            x = torch.from_numpy(np.stack(frames)).to(self.device, dtype=torch.float32)
            x = ((x / 255.0 - self.mean) / self.std).permute(0, 3, 1, 2)
            tokens = self.model.get_vision_features(x.unsqueeze(0))
            vector = tokens[0].float().mean(dim=0)
            norm = vector.norm()
            if not torch.isfinite(norm) or norm <= 1e-8:
                raise ValueError("Invalid pooled embedding")
            return (vector / norm).cpu().numpy()
