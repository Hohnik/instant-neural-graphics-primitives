__generated_with = "0.23.10"

import marimo as mo

app = mo.App()


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    from pathlib import Path
    import numpy as np
    from PIL import Image
    return (Image, Path, mo, np, plt)


@app.cell
def _(Image, Path, mo, np, plt):
    pred_dir = Path("prediction")
    history = {}
    for p in sorted(pred_dir.glob("step_*.png")):
        step_num = int(p.stem.split("_")[1])
        history[step_num] = np.array(Image.open(p))
    total = max(history.keys()) if history else 0
    print(f"Loaded {len(history)} predictions (steps 1..{total})")

    def show_step(step):
        img = history[step]
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.imshow(img)
        ax.set_title(f"Step {step} / {total}")
        ax.axis("off")
        plt.tight_layout()

    get_step, set_step = mo.state(1)
    get_prev_cnt, set_prev_cnt = mo.state(0)
    get_next_cnt, set_next_cnt = mo.state(0)
    return (
        get_next_cnt,
        get_prev_cnt,
        get_step,
        set_next_cnt,
        set_prev_cnt,
        set_step,
        show_step,
        total,
    )


@app.cell
def _(mo, total):
    mo.md("## ⚠️ Warning" if total == 0 else "")
    return


# ═══════════════════════════════════════════════════════
# 1) SLIDER
# ═══════════════════════════════════════════════════════
@app.cell
def _(mo, total):
    step_slider = mo.ui.slider(1, max(total, 1), step=1, value=1, label="Step")
    mo.vstack(
        [
            mo.md("## 🎚️ Slider"),
            mo.md(
                "Drag to scrub through all training steps."
                if total > 0
                else "⚠️ No predictions found. Run `python main.py` first."
            ),
            step_slider,
        ]
    )
    return (step_slider,)


@app.cell
def _(show_step, step_slider, total):
    if total > 0:
        show_step(int(step_slider.value))
    return


# ═══════════════════════════════════════════════════════
# 2) NUMBER INPUT
# ═══════════════════════════════════════════════════════
@app.cell
def _(mo, total):
    step_number = mo.ui.number(1, max(total, 1), step=1, value=1, label="Step")
    mo.vstack(
        [
            mo.md("## 🔢 Number Input"),
            mo.md(
                "Type or use the spinner to jump to an exact step."
                if total > 0
                else "⚠️ No predictions found. Run `python main.py` first."
            ),
            step_number,
        ]
    )
    return (step_number,)


@app.cell
def _(show_step, step_number, total):
    if total > 0:
        show_step(int(step_number.value))
    return


# ═══════════════════════════════════════════════════════
# 3) TEXT INPUT
# ═══════════════════════════════════════════════════════
@app.cell
def _(mo, total):
    step_text = mo.ui.text(value="1", label=f"Step (1-{total})" if total > 0 else "Step")
    mo.vstack(
        [
            mo.md("## ⌨️ Text Input"),
            mo.md(
                "Type a step number and press Enter."
                if total > 0
                else "⚠️ No predictions found. Run `python main.py` first."
            ),
            step_text,
        ]
    )
    return (step_text,)


@app.cell
def _(show_step, step_text, total):
    if total > 0:
        try:
            step = int(step_text.value)
        except ValueError:
            step = 1
        step = max(1, min(total, step))
        show_step(step)
    return


# ═══════════════════════════════════════════════════════
# 4) PREV / NEXT BUTTONS
# ═══════════════════════════════════════════════════════
@app.cell
def _(mo):
    prev_btn = mo.ui.button(label="← Prev")
    next_btn = mo.ui.button(label="Next →")
    return (next_btn, prev_btn)


@app.cell
def _(
    get_next_cnt,
    get_prev_cnt,
    get_step,
    next_btn,
    prev_btn,
    set_next_cnt,
    set_prev_cnt,
    set_step,
    total,
):
    if total > 0:
        current = get_step()
        if prev_btn.value is not None and prev_btn.value > get_prev_cnt():
            set_prev_cnt(prev_btn.value)
            current = max(1, current - 1)
        if next_btn.value is not None and next_btn.value > get_next_cnt():
            set_next_cnt(next_btn.value)
            current = min(total, current + 1)
        set_step(current)
    return


@app.cell
def _(get_step, mo, next_btn, prev_btn, show_step, total):
    mo.vstack(
        [
            mo.md("## ⏮️⏭️ Prev / Next Buttons"),
            mo.md(
                "Click to move one step backward or forward."
                if total > 0
                else "⚠️ No predictions found. Run `python main.py` first."
            ),
            mo.hstack([prev_btn, next_btn], justify="center"),
        ]
    )
    if total > 0:
        show_step(get_step())
    return


if __name__ == "__main__":
    app.run()
