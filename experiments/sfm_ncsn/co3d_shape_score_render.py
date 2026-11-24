"""Run paired 6-view renders for the coverage and NCSN location ablation."""

from argparse import ArgumentParser
from functools import partial
import json
from pathlib import Path
from unittest.mock import patch

import co3d_shape_prior_render as renderer
from final_validation import file_record, write_json

ARMS = ("A", "V", "C", "N", "D")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "gpu"))
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    np = renderer.configure_local_dependencies()
    import torch
    from scene.dataset_readers import readColmapSceneInfo

    torch.set_num_threads(1)
    reader = partial(readColmapSceneInfo, llffhold=0)
    output = args.output.resolve()
    with patch.object(renderer, "ARMS", ARMS):
        if args.phase == "prepare":
            if args.source is None:
                parser.error("prepare requires --source")
            output.mkdir(parents=True, exist_ok=False)
            renderer.prepare(np, args.source.resolve(), output, reader)
            cfg = output / "config.json"
            config = json.loads(cfg.read_text())
            config.update(arms=list(ARMS), runner=file_record(Path(__file__).resolve()))
            write_json(cfg, config)
        else:
            if not torch.cuda.is_available():
                parser.error("Run GPU phase in the user CUDA terminal")
            config = json.loads((output / "config.json").read_text())
            if config["arms"] != list(ARMS) or config["runner"] != file_record(Path(__file__).resolve()):
                raise ValueError("Prepared ablation or runner changed")
            renderer.gpu(np, torch, output, reader)


if __name__ == "__main__":
    main()
