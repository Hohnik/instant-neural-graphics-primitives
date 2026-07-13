import os
import modal

volume = modal.Volume.from_name("nerf-data", create_if_missing=True)

photo_dir = "./photos"

if not os.path.isdir(photo_dir):
    raise SystemExit(f"'{photo_dir}' doesn't exist. Add your images there first.")

files = [f for f in os.scandir(photo_dir) if f.is_file()]
print(f"Uploading {len(files)} images to volume 'nerf-data'...")
with volume.batch_upload(force=True) as batch:
    for i, f in enumerate(files, 1):
        print(f"  [{i}/{len(files)}] {f.name}")
        batch.put_file(f.path, f"/photos/{f.name}")
print("Upload complete.")
