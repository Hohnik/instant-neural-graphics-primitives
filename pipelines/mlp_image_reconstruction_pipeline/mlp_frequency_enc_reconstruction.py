import torch
from PIL import Image

L = 8  # Frequenz-Level.  L = 0  ->  ohne Encoding (der matschige Vergleichslauf)

im = Image.open("image.JPG")
im.thumbnail((256, 256))
im.save("resized.png")
w, h = im.size
img = torch.tensor(im.getdata(), dtype=torch.float32).view(h, w, 3) / 255
y, x = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij")
coords = torch.stack([x, y], dim=-1).view(-1, 2)
pixels = img.view(-1, 3)

# --- Frequency Encoding: pro Koordinate 2 Zahlen (sin, cos) je Frequenz ---------
if L:
    freqs = 2 ** torch.arange(L) * torch.pi  # (L,)
    a = coords[..., None] * freqs  # (N, 2, L)
    features = torch.cat([a.sin(), a.cos()], -1).view(len(coords), -1)  # (N, 2*2*L)
else:
    features = coords
# -------------------------------------------------------------------------------

model = torch.nn.Sequential(
    torch.nn.Linear(features.shape[1], 256),
    torch.nn.ReLU(),
    torch.nn.Linear(256, 256),
    torch.nn.ReLU(),
    torch.nn.Linear(256, 256),
    torch.nn.ReLU(),
    torch.nn.Linear(256, 3),
    torch.nn.Sigmoid(),
)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
for step in range(2000):
    loss = torch.nn.functional.mse_loss(model(features), pixels)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step % 100 == 0:
        print(
            f"step {step}: loss {loss.item():.5f}  psnr {-10 * torch.log10(loss).item():.2f} dB"
        )

with torch.no_grad():
    out = (model(features).view(h, w, 3) * 255).clamp(0, 255).byte()
Image.frombytes("RGB", (w, h), bytes(out.flatten().tolist())).save(
    f"freq_enc_reconstruction_L{L}.png"
)
