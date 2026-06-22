from pathlib import Path
from PIL import Image, ImageOps
import numpy as np
import torch
from torch import nn

L, F, T, NMIN, NMAX = 8, 2, 2**14, 4, 512
PI2 = 2654435761
TRAIN_SIZE = 512  # resize image to this for training (set None to use full)
EVAL_CHUNK = 32768  # pixels per PSNR chunk (tune down if you still OOM)


class InstantNGP(nn.Module):
    def __init__(self):
        super().__init__()
        self.tables = nn.Parameter(torch.empty(L, T, F).uniform_(-1e-4, 1e-4))
        growth = (NMAX / NMIN) ** (1 / (L - 1))
        self.register_buffer("res", (NMIN * growth ** torch.arange(L)).floor().long())
        self.mlp = nn.Sequential(
            nn.Linear(L * F, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 3),
            nn.Sigmoid(),
        )

    def encode(self, coords):
        scaled = coords[:, None, :] * self.res[None, :, None]
        lo, frac = scaled.floor().long(), scaled.frac()
        levels = torch.arange(L)
        out = 0
        for dx, dy in [(0, 0), (1, 0), (0, 1), (1, 1)]:
            cx, cy = lo[..., 0] + dx, lo[..., 1] + dy
            dense = (cx + (self.res + 1) * cy) % T
            hashed = (cx ^ (cy * PI2)) % T
            idx = torch.where((self.res + 1) ** 2 <= T, dense, hashed)
            wx = frac[..., 0] if dx else 1 - frac[..., 0]
            wy = frac[..., 1] if dy else 1 - frac[..., 1]
            out = out + (wx * wy)[..., None] * self.tables[levels, idx]
        return out.flatten(1)

    def forward(self, coords):
        return self.mlp(self.encode(coords))

    def predict_chunked(self, coords):
        """Forward pass in chunks so large images don't OOM."""
        chunks = coords.split(EVAL_CHUNK)
        return torch.cat([self(c) for c in chunks])


def fit(image_path, steps=1000, batch=4096):
    img = Image.open(image_path).convert("RGB")
    img = ImageOps.exif_transpose(img)

    if TRAIN_SIZE:
        img.thumbnail((TRAIN_SIZE, TRAIN_SIZE), Image.LANCZOS)
        print(f"resized to {img.size} for training")

    pixels = torch.from_numpy(np.array(img)).float() / 255
    H, W, _ = pixels.shape
    ys, xs = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
    coords = torch.stack([xs / (W - 1), ys / (H - 1)], -1).reshape(-1, 2)
    target = pixels.reshape(-1, 3)
    print(f"{W}×{H} = {len(coords):,} pixels")

    model = InstantNGP()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2, betas=(0.9, 0.99), eps=1e-15)

    pred_dir = Path("prediction")
    pred_dir.mkdir(exist_ok=True)

    for step in range(1, steps + 1):
        i = torch.randint(len(coords), (batch,))
        loss = (model(coords[i]) - target[i]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

        need_eval = (step <= 1000) or (step % 200 == 0)
        if need_eval:
            with torch.no_grad():
                pred = model.predict_chunked(coords)

            if step <= 1000:
                img_arr = (pred.reshape(H, W, 3).clamp(0, 1) * 255).byte().numpy()
                Image.fromarray(img_arr).save(pred_dir / f"step_{step:04d}.png")

            if step % 200 == 0:
                psnr = -10 * (pred - target).square().mean().log10().item()
                print(f"step {step:4d}  PSNR {psnr:.1f} dB")

    with torch.no_grad():
        pred = model.predict_chunked(coords)
        pixels = (pred.reshape(H, W, 3).clamp(0, 1) * 255).byte().numpy()
    Image.fromarray(pixels).save("prediction.png")
    print("saved prediction.png")
    return model


if __name__ == "__main__":
    fit(Path("./input_img/c17.JPG"))
