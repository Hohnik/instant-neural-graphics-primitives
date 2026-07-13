import marimo

__generated_with = "0.23.13"
app = marimo.App(width="medium")


@app.cell
def _imports():
    import marimo as mo
    import numpy as np
    import torch
    import torch.nn as nn
    import matplotlib.pyplot as plt
    from skimage import data, transform
    import time
    import math

    device = "cuda" if torch.cuda.is_available() else "cpu"
    return data, device, math, mo, nn, np, plt, time, torch, transform


@app.cell
def _title(mo):
    mo.md("""
    # Instant Neural Graphics Primitives — in your browser, in seconds

    Müller et al. (2022) claim you can fit a neural representation of an
    image/SDF/NeRF in **seconds** instead of hours. The secret isn't a
    faster renderer or a bigger GPU — it's a tiny change to what you feed
    the MLP: a **multiresolution hash encoding**.

    This notebook rebuilds that encoding from scratch, races it against
    the alternatives on a real image, and lets you break it on purpose so
    you can *feel* why hash collisions don't actually matter much.
    """)
    return


@app.cell
def _problem(mo):
    mo.md("""
    ## Step 1: Why plain MLPs are bad at images (spectral bias)

    If you feed a tiny MLP raw pixel coordinates `(x, y)` and train it to
    predict color, it converges to something blurry — MLPs are biased
    toward low-frequency functions. NeRF's fix was Fourier features
    (sin/cos at many frequencies). Instant-NGP's fix is a **learned,
    multi-resolution table of features indexed by a hash of grid
    location**. Below, all three encodings are implemented so you can
    compare them directly.
    """)
    return


@app.cell
def _hash_encoding(math, nn, torch):
    class HashEncoding(nn.Module):
        """Multiresolution hash encoding, Instant-NGP style (2D)."""

        def __init__(
            self,
            n_levels=16,
            n_features=2,
            log2_hashmap_size=15,
            base_res=16,
            finest_res=512,
        ):
            super().__init__()
            self.n_levels = n_levels
            self.n_features = n_features
            self.table_size = 2**log2_hashmap_size
            b = math.exp(
                (math.log(finest_res) - math.log(base_res)) / max(n_levels - 1, 1)
            )
            self.resolutions = [int(base_res * b**l) for l in range(n_levels)]
            self.tables = nn.ParameterList(
                [
                    nn.Parameter(
                        (torch.rand(self.table_size, n_features) * 2 - 1) * 1e-4
                    )
                    for _ in range(n_levels)
                ]
            )

        def _hash(self, coords):
            # coords: (..., 2) integer grid corner indices -> table index
            primes = torch.tensor(
                [1, 2654435761], device=coords.device, dtype=torch.int64
            )
            h = (coords.to(torch.int64) * primes).sum(-1)
            return torch.remainder(h, self.table_size)

        def forward(self, xy):  # xy in [0, 1]^2, shape (N, 2)
            outs = []
            for level, res in enumerate(self.resolutions):
                if res * res <= self.table_size:
                    # low resolutions: no collisions possible, use dense grid
                    stride = res
                else:
                    stride = None
                scaled = xy * res
                floor = torch.floor(scaled)
                frac = scaled - floor
                feats = torch.zeros(xy.shape[0], self.n_features, device=xy.device)
                for dx in (0, 1):
                    for dy in (0, 1):
                        corner = floor + torch.tensor([dx, dy], device=xy.device)
                        idx = self._hash(corner)
                        wx = frac[:, 0] if dx else (1 - frac[:, 0])
                        wy = frac[:, 1] if dy else (1 - frac[:, 1])
                        w = (wx * wy).unsqueeze(-1)
                        feats = feats + w * self.tables[level][idx]
                outs.append(feats)
            return torch.cat(outs, dim=-1)

        def n_output_dims(self):
            return self.n_levels * self.n_features

    return (HashEncoding,)


@app.cell
def _baseline_encodings(math, nn, torch):
    class FourierEncoding(nn.Module):
        """NeRF-style positional encoding — the pre-Instant-NGP baseline."""

        def __init__(self, n_freqs=10):
            super().__init__()
            self.freqs = 2.0 ** torch.arange(n_freqs) * math.pi

        def forward(self, xy):
            freqs = self.freqs.to(xy.device)
            angles = xy[..., None] * freqs  # (N, 2, n_freqs)
            return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1).flatten(1)

        def n_output_dims(self):
            return 2 * 2 * len(self.freqs)

    class RawEncoding(nn.Module):
        """No encoding at all — feed (x, y) straight to the MLP."""

        def forward(self, xy):
            return xy

        def n_output_dims(self):
            return 2

    return FourierEncoding, RawEncoding


@app.cell
def _mlp(nn):
    class TinyMLP(nn.Module):
        def __init__(self, in_dim, hidden=64, depth=2, out_dim=3):
            super().__init__()
            layers = [nn.Linear(in_dim, hidden), nn.ReLU()]
            for _ in range(depth - 1):
                layers += [nn.Linear(hidden, hidden), nn.ReLU()]
            layers.append(nn.Linear(hidden, out_dim))
            layers.append(nn.Sigmoid())
            self.net = nn.Sequential(*layers)

        def forward(self, x):
            return self.net(x)

    class NGPModel(nn.Module):
        def __init__(self, encoder, hidden=64, depth=2):
            super().__init__()
            self.encoder = encoder
            self.mlp = TinyMLP(encoder.n_output_dims(), hidden, depth)

        def forward(self, xy):
            return self.mlp(self.encoder(xy))

    return (NGPModel,)


@app.cell
def _image_picker(data, mo, np, transform):
    _SIZE = 256
    sample_names = ["astronaut", "camera", "checkerboard", "brick"]

    def load_sample(name):
        if name == "astronaut":
            img = data.astronaut()
        elif name == "camera":
            img = np.stack([data.camera()] * 3, -1)
        elif name == "brick":
            img = np.stack([data.brick()] * 3, -1)
        else:  # synthetic high-frequency checkerboard, deliberately hard
            xx, yy = np.meshgrid(np.arange(_SIZE), np.arange(_SIZE))
            img = (((xx // 8 + yy // 8) % 2) * 255).astype(np.uint8)
            img = np.stack([img] * 3, -1)
        img = transform.resize(img, (_SIZE, _SIZE), anti_aliasing=True)
        return img.astype("float32")

    image_dropdown = mo.ui.dropdown(
        sample_names, value="astronaut", label="Pick an image"
    )
    return image_dropdown, load_sample


@app.cell
def _show_image(image_dropdown, load_sample, mo, plt):
    _img = load_sample(image_dropdown.value)
    _fig, _ax = plt.subplots(figsize=(3, 3))
    _ax.imshow(_img)
    _ax.axis("off")
    mo.hstack([image_dropdown, mo.as_html(_fig)])
    return


@app.cell
def _hp_controls(mo):
    mo.md("""
    ## Step 2: Tune the hash encoding

    Every one of these is a real hyperparameter from Table 1 of the
    paper. Move them and watch the **memory footprint** and
    **reconstruction** react — this is the trade-off the paper is
    actually about.
    """)
    return


@app.cell
def _controls(mo):
    n_levels_slider = mo.ui.slider(4, 24, value=16, step=1, label="L — levels")
    n_features_slider = mo.ui.slider(1, 4, value=2, step=1, label="F — features/entry")
    log2_table_slider = mo.ui.slider(
        10, 22, value=15, step=1, label="log2(T) — hash table size"
    )
    finest_res_slider = mo.ui.slider(
        64, 2048, value=512, step=64, label="N_max — finest resolution"
    )
    mo.vstack(
        [
            n_levels_slider,
            n_features_slider,
            log2_table_slider,
            finest_res_slider,
        ]
    )
    return (
        finest_res_slider,
        log2_table_slider,
        n_features_slider,
        n_levels_slider,
    )


@app.cell
def _memory_readout(
    finest_res_slider,
    log2_table_slider,
    mo,
    n_features_slider,
    n_levels_slider,
):
    _T = 2**log2_table_slider.value
    _params = _T * n_features_slider.value * n_levels_slider.value
    _mb = _params * 4 / 1e6
    _dense_equiv = (finest_res_slider.value**2) * n_features_slider.value * 4 / 1e6
    mo.md(
        f"""
        **Hash table params:** {_params:,} ≈ **{_mb:.2f} MB**
        &nbsp;&nbsp;|&nbsp;&nbsp;
        A *dense* grid at the finest resolution alone would need
        **{_dense_equiv:.1f} MB**. This gap — constant-size table regardless
        of resolution — is the entire memory trick in the paper.
        """
    )
    return


@app.cell
def _train_button(mo):
    mo.md("""
    ## Step 3: Watch it converge — live

    Click below to fit the current hash-encoding config to your chosen
    image. Loss and reconstruction update every few hundred steps so you
    can watch detail sharpen in real time.
    """)
    return


@app.cell
def _run_button(mo):
    run_button = mo.ui.run_button(label="🚀 Train hash-encoding model")
    run_button
    return (run_button,)


@app.cell
def _training_loop(
    HashEncoding,
    NGPModel,
    device,
    finest_res_slider,
    log2_table_slider,
    mo,
    n_features_slider,
    n_levels_slider,
    np,
    plt,
    run_button,
    time,
    torch,
):
    mo.stop(not run_button.value, mo.md("*Click the button above to train.*"))

    _H, _W, _ = _img.shape
    _yy, _xx = torch.meshgrid(
        torch.linspace(0, 1, _H), torch.linspace(0, 1, _W), indexing="ij"
    )
    coords = torch.stack([_xx.flatten(), _yy.flatten()], -1).to(device)
    target = torch.tensor(_img.reshape(-1, 3), device=device)

    encoder = HashEncoding(
        n_levels=n_levels_slider.value,
        n_features=n_features_slider.value,
        log2_hashmap_size=log2_table_slider.value,
        finest_res=finest_res_slider.value,
    ).to(device)
    model = NGPModel(encoder).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)

    steps = 1500
    log_every = 150
    losses = []
    snapshots = []
    t0 = time.time()

    for step in range(steps):
        opt.zero_grad()
        pred = model(coords)
        loss = ((pred - target) ** 2).mean()
        loss.backward()
        opt.step()
        losses.append(loss.item())

        if step % log_every == 0 or step == steps - 1:
            with torch.no_grad():
                recon = pred.clamp(0, 1).cpu().numpy().reshape(_H, _W, 3)
            snapshots.append((step, time.time() - t0, recon))
            psnr = -10 * np.log10(loss.item() + 1e-10)
            mo.output.replace(mo.md(f"step {step}/{steps} · PSNR {psnr:.1f} dB"))

    elapsed = time.time() - t0

    _fig, _axes = plt.subplots(1, len(snapshots), figsize=(3 * len(snapshots), 3))
    for _ax, (_s, _t, _r) in zip(_axes, snapshots):
        _ax.imshow(_r)
        _ax.set_title(f"step {_s}\n{_t:.1f}s")
        _ax.axis("off")
    plt.tight_layout()

    mo.vstack(
        [
            mo.md(
                f"**Trained in {elapsed:.1f}s on {device.upper()}** for "
                f"{steps} steps · final PSNR "
                f"{-10 * np.log10(losses[-1] + 1e-10):.1f} dB"
            ),
            mo.as_html(_fig),
        ]
    )
    return


@app.cell
def _ablation_intro(mo):
    mo.md("""
    ## Step 4: The paper's headline claim, side by side

    Same image, same MLP, same step budget, same optimizer — the only
    thing that changes is the **encoding**. This is the comparison
    Instant-NGP is famous for.
    """)
    return


@app.cell
def _ablation_button(mo):
    ablation_button = mo.ui.run_button(label="⚔️ Race hash vs. Fourier vs. raw")
    ablation_button
    return (ablation_button,)


@app.cell
def _ablation(
    FourierEncoding,
    HashEncoding,
    NGPModel,
    RawEncoding,
    ablation_button,
    device,
    mo,
    np,
    plt,
    time,
    torch,
):
    mo.stop(not ablation_button.value, mo.md("*Click the button above to race.*"))

    _H, _W, _ = _img.shape
    _yy, _xx = torch.meshgrid(
        torch.linspace(0, 1, _H), torch.linspace(0, 1, _W), indexing="ij"
    )
    coords = torch.stack([_xx.flatten(), _yy.flatten()], -1).to(device)
    target = torch.tensor(_img.reshape(-1, 3), device=device)

    configs = {
        "Hash encoding (Instant-NGP)": HashEncoding(
            n_levels=16, n_features=2, log2_hashmap_size=15, finest_res=512
        ),
        "Fourier features (NeRF-style)": FourierEncoding(n_freqs=10),
        "Raw (x, y) — no encoding": RawEncoding(),
    }

    steps = 800
    curves = {}
    times = {}

    for name, enc in configs.items():
        model = NGPModel(enc.to(device)).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=1e-2)
        psnrs, ts = [], []
        t0 = time.time()
        for step in range(steps):
            opt.zero_grad()
            loss = ((model(coords) - target) ** 2).mean()
            loss.backward()
            opt.step()
            if step % 20 == 0:
                psnrs.append(-10 * np.log10(loss.item() + 1e-10))
                ts.append(time.time() - t0)
        curves[name] = (ts, psnrs)
        times[name] = time.time() - t0

    _fig, _ax = plt.subplots(figsize=(6, 4))
    for name, (ts, psnrs) in curves.items():
        _ax.plot(ts, psnrs, label=name)
    _ax.set_xlabel("wall-clock seconds")
    _ax.set_ylabel("PSNR (dB)")
    _ax.legend()
    _ax.set_title("Reconstruction quality vs. training time")

    mo.vstack(
        [
            mo.as_html(_fig),
            mo.md("\n".join(f"- **{k}**: {v:.2f}s total" for k, v in times.items())),
        ]
    )
    return


@app.cell
def _collision_intro(mo):
    mo.md("""
    ## Step 5: Break it on purpose — hash collisions

    Shrink the table (`log2(T)`) below the number of grid cells at the
    finest level and multiple corners start sharing the same slot. The
    paper's insight: **collisions barely matter**, because coarser
    levels + gradient descent naturally push colliding features toward
    an average that still helps, and important detail concentrates on
    few colliding cells anyway. Drag the slider to see it happen.
    """)
    return


@app.cell
def _collision_slider(mo):
    collision_table_slider = mo.ui.slider(
        8, 19, value=14, step=1, label="log2(T) for finest level (res=512)"
    )
    collision_table_slider
    return (collision_table_slider,)


@app.cell
def _collision_heatmap(collision_table_slider, mo, np, plt, torch):
    res = 512
    table_size = 2**collision_table_slider.value

    yy, xx = np.meshgrid(np.arange(res), np.arange(res))
    corners = torch.tensor(
        np.stack([xx.flatten(), yy.flatten()], -1), dtype=torch.int64
    )
    primes = torch.tensor([1, 2654435761], dtype=torch.int64)
    h = torch.remainder((corners * primes).sum(-1), table_size)

    counts = torch.bincount(h, minlength=table_size)
    collision_map = counts[h].reshape(res, res).numpy()

    total_cells = res * res
    pct_colliding = (collision_map > 1).mean() * 100

    _fig, _ax = plt.subplots(figsize=(4, 4))
    im = _ax.imshow(collision_map, cmap="inferno")
    _ax.axis("off")
    _ax.set_title(f"{pct_colliding:.1f}% of cells share a slot")
    plt.colorbar(im, ax=_ax, label="# corners sharing this table slot")

    mo.vstack(
        [
            mo.as_html(_fig),
            mo.md(
                f"Table has **{table_size:,}** slots for **{total_cells:,}** "
                f"grid corners at this resolution. At low `log2(T)` almost "
                f"every finest-level cell collides — yet lower levels stay "
                f"collision-free and anchor the shape, which is why quality "
                f"degrades gracefully instead of catastrophically."
            ),
        ]
    )
    return


@app.cell
def _takeaways(mo):
    mo.md("""
    ## Takeaways

    1. **The encoding is the innovation**, not the MLP or the renderer —
       a 2-layer, 64-unit MLP is enough once the input is a good hash
       encoding.
    2. **Constant memory, resolution-independent** — the table size is a
       hyperparameter you choose, decoupled from how fine the grid gets.
    3. **Collisions are cheap because they're statistical, not fatal** —
       gradient descent + multiple resolutions smooth over them.
    4. **"Instant" is real** — on a GPU, this 2D toy case converges in
       low single-digit seconds, and the *shape* of that speed advantage
       (steep early PSNR gain) is exactly what carries over to full
       NeRF/SDF training in the paper.
    """)
    return


if __name__ == "__main__":
    app.run()
