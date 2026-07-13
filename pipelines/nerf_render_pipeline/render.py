import glob
import os
import subprocess

import modal

app = modal.App("nerf-render")

image = (
    modal.Image.from_registry("nvidia/cuda:12.1.0-devel-ubuntu22.04", add_python="3.10")
    .apt_install("git", "colmap", "ffmpeg", "libgl1", "libglib2.0-0", "clang")
    .pip_install("numpy<2", "torch==2.1.2", "torchvision==0.16.2")
    .run_commands(
        "pip install ninja wheel",
        "TCNN_CUDA_ARCHITECTURES=80 pip install --no-build-isolation "
        "'git+https://github.com/NVlabs/tiny-cuda-nn/#subdirectory=bindings/torch'",
    )
    .pip_install("nerfstudio")
)

volume = modal.Volume.from_name("nerf-data", create_if_missing=True)
VOL_PATH = "/data"


@app.function(image=image, gpu="A100-40GB", timeout=3600, volumes={VOL_PATH: volume})
def process_and_train():
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    subprocess.run(
        [
            "ns-process-data", "images",
            "--data", f"{VOL_PATH}/photos",
            "--output-dir", f"{VOL_PATH}/processed",
            "--no-gpu",
        ],
        check=True,
    )

    subprocess.run(
        [
            "ns-train", "instant-ngp",
            "--output-dir", f"{VOL_PATH}/outputs",
            "--data", f"{VOL_PATH}/processed",
            "--viewer.quit-on-train-completion", "True",
            "--max-num-iterations", "30000",
        ],
        check=True,
    )

    config_matches = glob.glob(f"{VOL_PATH}/outputs/processed/instant-ngp/*/config.yml")
    if not config_matches:
        raise RuntimeError("No config.yml found after training.")
    config_path = sorted(config_matches)[-1]

    os.makedirs(f"{VOL_PATH}/renders", exist_ok=True)
    subprocess.run(
        [
            "ns-render", "interpolate",
            "--load-config", config_path,
            "--pose-source", "train",
            "--order-poses", "True",
            "--output-path", f"{VOL_PATH}/renders/output.mp4",
        ],
        check=True,
    )

    volume.commit()


@app.local_entrypoint()
def main():
    process_and_train.remote()
