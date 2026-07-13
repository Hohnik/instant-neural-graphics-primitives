import marimo

__generated_with = "0.23.10"
app = marimo.App()


@app.cell
def _():
    import marimo as mo
    from pathlib import Path
    import numpy as np
    from PIL import Image
    import matplotlib.pyplot as plt

    def sync(self, other):
        other.value = self.value

    return Image, Path, mo, np, plt


@app.cell
def _(Image, Path, np):
    pred_dir = Path("prediction")
    history = {
        int(p.stem.split("_")[1]): np.array(Image.open(p))
        for p in sorted(pred_dir.glob("step_*.png"))
    }
    total = max(history.keys()) if history else 0
    print(f"Loaded {len(history)} predictions (steps 1..{total})")
    return history, total


@app.cell
def _(mo, total):
    get_state, set_state = mo.state(1)
    slider = mo.ui.slider(
        1, max(total, 1), step=1, value=1, label="Step", on_change=set_state
    )
    text = mo.ui.text(value="1", label="Step", on_change=set_state)

    def dec(_):
        if (s:= get_state()) == 1: 
           return
        set_state(s-1)
    def inc(_):
        if (s:= get_state()) == total: 
           return
        set_state(s+1)

    prev_btn = mo.ui.button(label="← Prev", on_click=dec)
    next_btn = mo.ui.button(label="Next →", on_click=inc)
    return get_state, next_btn, prev_btn, slider, text


@app.cell
def _(get_state, mo, next_btn, prev_btn, slider, text):
    mo.vstack([  mo.hstack([slider, text, get_state()]), mo.hstack([prev_btn, next_btn])])
    return


@app.cell
def _(get_state, history, mo, plt, total):
    _step = int(get_state()) if total > 0 else 0
    if total > 0:
        _fig, _ax = plt.subplots(figsize=(6, 6))
        _ax.imshow(history[_step])
        _ax.set_title(f"Step {_step} / {total}")
        _ax.axis("off")
        plt.tight_layout()
        _out = mo.vstack(
            [
                mo.md(f"**Step {_step}** / {total}"),
                plt.gcf(),
            ]
        )
    else:
        _out = mo.md("⚠️ No predictions found. Run `python main.py` first.")
    _out
    return


if __name__ == "__main__":
    app.run()
