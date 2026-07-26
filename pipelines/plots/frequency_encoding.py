"""Frequency-Encoding-Grafik: gamma(x) = (sin(2^i * 2pi x), ...) fuer i = 0..3.
Zeigt, warum zwei fast identische Koordinaten nach dem Encoding unterscheidbar werden.
"""

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, BLUE, GREEN, VERM = "#141414", "#0072B2", "#009E73", "#D55E00"
SHADES = [BLUE, "#3C93C2", "#7FBFDD", "#B9DCEC"]
GAP = 2.4  # vertikaler Abstand der Kurven
P1, P2 = (
    0.500,
    0.516,
)  # die zwei "benachbarten Pixel" - Abstand uebertrieben, sonst unsichtbar

f, a = plt.subplots(figsize=(7.4, 3.6), dpi=220)
f.patch.set_facecolor("white")
x = np.linspace(0, 1, 900)

for i, c in enumerate(SHADES):
    a.plot(x, np.sin(2**i * 2 * np.pi * x) - i * GAP, color=c, lw=2.6)
    a.text(
        1.02, -i * GAP, rf"sin($2^{i}\cdot 2\pi x$)", fontsize=12, va="center", color=c
    )

for xv, c in [(P1, VERM), (P2, GREEN)]:
    a.axvline(xv, color=c, lw=1.8, ls="--")

a.set_xlim(0, 1.3)
a.set_xticks([])
a.set_yticks([])
for s in a.spines.values():
    s.set_visible(False)

f.savefig(
    "frequency_encoding.png", facecolor="white", bbox_inches="tight", pad_inches=0.06
)
print("frequency_encoding.png")
