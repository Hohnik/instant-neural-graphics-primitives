from pathlib import Path
import subprocess
from time import gmtime, strftime

Path("./output").mkdir(exist_ok=True)

now = strftime("%H_%M-%d_%m-%Y", gmtime())

subprocess.run(
    [
        "modal",
        "volume",
        "get",
        "nerf-data",
        "/renders/output.mp4",
        f"./output/output_{now}.mp4",
    ],
    check=True,
)
print(f"Video saved to ./output/output_{now}.mp4")
