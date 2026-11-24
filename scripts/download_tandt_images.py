"""Download official Tanks and Temples image sets, accepting only valid ZIPs."""
import argparse
import ast
import os
from pathlib import Path
import re
import shutil
import subprocess
import zipfile

GROUPS = {
    "training": ("Barn", "Caterpillar", "Church", "Courthouse", "Ignatius", "Meetingroom", "Truck"),
    "intermediate": ("Family", "Francis", "Horse", "Lighthouse", "M60", "Panther", "Playground", "Train"),
    "advanced": ("Auditorium", "Ballroom", "Courtroom", "Museum", "Palace", "Temple"),
}
DATA = Path(__file__).resolve().parents[1] / "data/tanks_and_temples"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=("all", *GROUPS), default="all")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    official = ast.parse((DATA / "download_t2_dataset.py").read_text())
    ids = next(ast.literal_eval(node.value) for node in official.body if isinstance(node, ast.Assign)
               and any(isinstance(target, ast.Name) and target.id == "id_download_dict" for target in node.targets))
    scenes = sum(GROUPS.values(), ()) if args.group == "all" else GROUPS[args.group]
    directory = DATA / "image_sets"
    failed = []
    gdown = shutil.which("gdown")
    if not args.list and gdown is None:
        parser.error("Install gdown or add the existing executable to PATH.")
    for scene in scenes:
        name = f"{scene}.zip"
        file_id = ids[name]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", file_id):
            raise ValueError(f"Invalid official file ID for {scene}")
        url = f"https://drive.google.com/file/d/{file_id}/view"
        target = directory / name
        if args.list:
            print(f"{scene}\t{url}")
            continue
        if zipfile.is_zipfile(target):
            print(f"ZIP exists: {target.name}", flush=True)
            continue
        directory.mkdir(parents=True, exist_ok=True)
        pending = target.with_suffix(".download")
        result = subprocess.run([gdown, "--continue", file_id, "-O", str(pending)])
        if result.returncode or not zipfile.is_zipfile(pending):
            failed.append((scene, url))
            continue
        if target.exists():
            invalid = target.with_suffix(".invalid")
            if not invalid.exists():
                target.rename(invalid)
        os.replace(pending, target)
        print(f"ZIP header verified: {target.name}", flush=True)
    if failed:
        for scene, url in failed:
            print(f"Unavailable: {scene} — {url}", flush=True)
        raise SystemExit(f"{len(failed)} archives could not be downloaded")


if __name__ == "__main__":
    main()
