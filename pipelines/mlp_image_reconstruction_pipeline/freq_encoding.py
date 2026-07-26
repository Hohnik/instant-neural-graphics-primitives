import torch
from PIL import Image

im = Image.open("image.JPG")
im.thumbnail((256, 256))
w, h = im.size
img = torch.tensor(im.getdata(), dtype=torch.float32).view(h, w, 3) / 255
y, x = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij")
coords = torch.stack([x, y], dim=-1).view(-1, 2)
pixels = img.view(-1, 3)

L = 10
freqs = 2.0 ** torch.arange(L) * torch.pi
coords = torch.cat([torch.sin(coords[..., None] * freqs), torch.cos(coords[..., None] * freqs)], dim=-1).flatten(1)

model = torch.nn.Sequential(
    torch.nn.Linear(4 * L, 256),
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
    loss = torch.nn.functional.mse_loss(model(coords), pixels)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step % 100 == 0:
        print(f"step {step}: loss {loss.item():.5f}")

with torch.no_grad():
    out = (model(coords).view(h, w, 3) * 255).clamp(0, 255).byte()
Image.frombytes("RGB", (w, h), bytes(out.flatten().tolist())).save("reconstruction_freq.png")
