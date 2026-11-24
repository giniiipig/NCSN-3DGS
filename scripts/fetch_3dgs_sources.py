"""Fetch official 3DGS training sources and pinned CUDA submodules as archives."""

import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import tarfile
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = "graphdeco-inria/gaussian-splatting"
RASTERIZER = "graphdeco-inria/diff-gaussian-rasterization"
GITHUB_MODULES = {
    "submodules/diff-gaussian-rasterization": RASTERIZER,
    "submodules/fused-ssim": "rahul-goel/fused-ssim",
}


def fetch(url, *options):
    return subprocess.check_output(
        ["curl", "-fsSL", "--retry", "2", "--connect-timeout", "15",
         "--max-time", "180", *options, url]
    )


def github_json(repo, path):
    return json.loads(fetch(
        f"https://api.github.com/repos/{repo}/{path}",
        "-H", "Accept: application/vnd.github+json",
    ))


def submodules(repo, revision):
    tree = github_json(repo, f"git/trees/{revision}?recursive=1")
    if tree.get("truncated"):
        raise ValueError(f"Incomplete source tree for {repo}")
    return {entry["path"]: entry["sha"] for entry in tree["tree"] if entry["mode"] == "160000"}


def github_archive(repo, revision):
    return f"https://codeload.github.com/{repo}/tar.gz/{revision}"


def unpack(url, revision, destination, archive):
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError(f"Invalid source revision: {revision}")
    print(f"Fetching {url}", flush=True)
    fetch(url, "-o", str(archive))
    with tarfile.open(archive, "r:gz") as contents:
        for member in contents:
            parts = PurePosixPath(member.name).parts
            if not parts or parts[0] == "/" or ".." in parts:
                raise ValueError(f"Unsafe archive path: {member.name}")
            if not (member.isdir() or member.isfile()):
                raise ValueError(f"Unsupported archive entry: {member.name}")
            target = destination.joinpath(*parts[1:])
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif len(parts) > 1:
                target.parent.mkdir(parents=True, exist_ok=True)
                with contents.extractfile(member) as src, target.open("xb") as out:
                    shutil.copyfileobj(src, out)
    with archive.open("rb") as src:
        digest = hashlib.sha256()
        for chunk in iter(lambda: src.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"revision": revision, "archive": url, "sha256": digest.hexdigest()}


def main():
    destination = ROOT / "vendor" / "gaussian-splatting"
    if destination.exists():
        raise SystemExit(f"Source directory already exists: {destination}")
    revision = github_json(UPSTREAM, "commits/main")["sha"]
    modules = submodules(UPSTREAM, revision)
    rasterizer_rev = modules["submodules/diff-gaussian-rasterization"]
    glm_rev = submodules(RASTERIZER, rasterizer_rev)["third_party/glm"]
    knn_path = "submodules/simple-knn"
    knn_rev = modules[knn_path]
    jobs = [(".", github_archive(UPSTREAM, revision), revision)]
    jobs.extend(
        (path, github_archive(repo, modules[path]), modules[path])
        for path, repo in GITHUB_MODULES.items()
    )
    jobs.extend([
        (knn_path, f"https://gitlab.inria.fr/bkerbl/simple-knn/-/archive/{knn_rev}/simple-knn-{knn_rev}.tar.gz", knn_rev),
        ("submodules/diff-gaussian-rasterization/third_party/glm",
         github_archive("g-truc/glm", glm_rev), glm_rev),
    ])

    with TemporaryDirectory(dir=ROOT, prefix=".3dgs-fetch-") as temporary:
        stage = Path(temporary) / "source"
        archive = Path(temporary) / "source.tar.gz"
        manifest = {
            path: unpack(url, commit, stage / path, archive)
            for path, url, commit in jobs
        }
        for path in (
            "train.py", "render.py", "metrics.py", "submodules/simple-knn/setup.py",
            "submodules/diff-gaussian-rasterization/setup.py",
            "submodules/diff-gaussian-rasterization/third_party/glm/glm/glm.hpp",
            "submodules/fused-ssim/setup.py",
        ):
            if not (stage / path).is_file():
                raise ValueError(f"Required source missing: {path}")
        (stage / "SOURCE_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
        destination.parent.mkdir(exist_ok=True)
        stage.rename(destination)
    print(f"Source manifest: {destination / 'SOURCE_MANIFEST.json'}")


if __name__ == "__main__":
    main()
