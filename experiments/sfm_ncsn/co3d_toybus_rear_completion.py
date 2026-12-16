"""Pilot rear-end completion from a Train-only template with frozen input geometry."""
from argparse import ArgumentParser
import csv
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree
import torch
from torch import nn

from co3d_e2_data import ROOT, NOVELTY, THRESHOLD, cameras_from_arrays, checked, encode_input, frame_from_arrays, read
from co3d_e2_eval import batch_condition
from co3d_e2_final_e_gate import model
from co3d_e2_basic_distribution import oracle_score
from co3d_shape_prior_pilot import geometric_support
from ncsn.conditional_points import SIGMAS, langevin_step

SOURCE = ROOT / "runs/co3dv2_toybus_e2_oracle_score"
CHECKPOINT = SOURCE / "score_domain_e/E/step_6000.pth"
PILOT = "416_57423_111044"
VALIDATION = (PILOT, "121_14149_27577", "606_94821_190480")
SEEDS = (0, 1, 2)
NOISE = SIGMAS[-3:]
LIMIT = .12
REAR = .60
SEAM = .74
BUDGET = 128
TRAIN_STEPS = 80
ATTACH_RADIUS = .30


@dataclass
class Body:
    axes: np.ndarray
    lo: np.ndarray
    span: np.ndarray
    heading_margin: float
    long_axis_ratio: float
    axis_agreement: float
    cap_facing_views: int
    sign_uncertain: bool
    hull_clipped: bool

    def normal(self, p):
        return (p @ self.axes.T - self.lo) / self.span

    def canonical(self, p):
        return (p * self.span + self.lo) @ self.axes

    def record(self):
        return dict(self.__dict__, axes=self.axes.tolist(), lo=self.lo.tolist(), span=self.span.tolist(),
                    semantic_rear_verified=False)


def fit_body(scene, *, hull_padding=.42, grid_resolution=27):
    """Fit the body box to six silhouettes; sign points away from the input cameras."""
    frame, cameras = frame_from_arrays(scene), cameras_from_arrays(scene)
    lo, hi = np.quantile(scene["xyz"], [.02, .98], axis=0)
    pad = np.maximum((hi - lo) * hull_padding, .38)
    lo, hi = lo - pad, hi + pad
    grid = np.stack(np.meshgrid(*(np.linspace(a, b, grid_resolution) for a, b in zip(lo, hi)),
                               indexing="ij"), axis=-1).reshape(-1, 3)
    world = frame.world(grid)
    seen, valid = np.zeros(len(grid), dtype=int), np.ones(len(grid), dtype=bool)
    for camera, mask in zip(cameras, scene["masks"], strict=True):
        uv, _, inside = camera.project(world)
        ids = np.flatnonzero(inside)
        u, v = np.floor(uv[ids]).astype(int).T
        valid[ids] &= mask[v, u]
        seen[ids] += 1
    hull = grid[valid & (seen >= 3)]
    if len(hull) < 32:
        raise ValueError("Six-view visual hull has too few samples")
    eig, axes = np.linalg.eigh(np.cov(hull[:, [0, 2]].T))
    _, sparse_axes = np.linalg.eigh(np.cov(scene["xyz"][:, [0, 2]].T))
    direction = axes[:, -1]
    agree = float(abs(direction @ sparse_axes[:, -1]))
    centers = frame.canonical(np.stack([camera.center for camera in cameras]))
    horizontal = centers[:, [0, 2]] - np.median(hull[:, [0, 2]], axis=0)
    horizontal /= np.linalg.norm(horizontal, axis=1, keepdims=True).clip(min=1e-9)
    facing = horizontal @ direction
    if np.mean(facing) > 0:
        direction, facing = -direction, -facing
    axis = np.array([direction[0], 0., direction[1]])
    up = np.array([0., 1., 0.])
    basis = np.stack((np.cross(up, axis), up, axis))
    bounds = np.quantile(hull @ basis.T, [.015, .985], axis=0)
    span = bounds[1] - bounds[0]
    ratio = float(eig[-1] / max(eig[0], 1e-9))
    margin = float(abs(np.mean(facing)))
    clipped = bool(np.mean(np.isclose(hull, lo).any(1) | np.isclose(hull, hi).any(1)) > .04)
    frame_info = Body(basis, bounds[0], span, margin, ratio, agree, int((facing > .20).sum()),
                      bool(margin < .35 or ratio < 1.35 or agree < .65 or clipped), clipped)
    np.testing.assert_allclose(frame_info.canonical(frame_info.normal(scene["xyz"])), scene["xyz"], atol=1e-6)
    return frame_info


def in_rear(body_points):
    return ((body_points >= [-.12, -.12, REAR]) & (body_points <= [1.12, 1.12, 1.12])).all(axis=1)


def load_observation(entry):
    with np.load(checked(entry["observation"])) as source:
        scene = dict(source)
    np.testing.assert_array_equal(scene["views"], entry["views"])
    return scene


def index_template(donor):
    cells = {}
    for name, sample in donor.items():
        keys, bins, counts = np.unique(np.floor(sample / .10).astype(int), axis=0,
                                      return_inverse=True, return_counts=True)
        sums = np.zeros((len(keys), 3))
        np.add.at(sums, bins, sample)
        for key, value in zip(keys, sums / counts[:, None], strict=True):
            cells.setdefault(tuple(key), {})[name] = value
    return cells


def use_template(body, donor, indexed, exclude):
    names = [name for name in donor if name != exclude]
    if exclude in names or len(names) < 3:
        raise ValueError("Template must use other Train objects")
    owned = [(key, [value for name, value in contributors.items() if name != exclude])
             for key, contributors in indexed.items()]
    owned = [(key, values) for key, values in owned if len(values) >= 3]
    owned.sort(key=lambda item: (-len(item[1]), item[0]))
    cloud = np.array([np.mean(values, axis=0) for _, values in owned])
    density = np.array([len(values) for _, values in owned])
    return body.canonical(cloud).astype(np.float32), density, names


def allowed(points, scene, body):
    frame, cameras = frame_from_arrays(scene), cameras_from_arrays(scene)
    return (in_rear(body.normal(points))
            & (cKDTree(scene["xyz"]).query(points)[0] >= NOVELTY)
            & geometric_support(np, frame.world(points), scene["world"], cameras, scene["masks"], frame.scale))


def place_template(points, weights, scene, body):
    valid = allowed(points, scene, body)
    points, weights = points[valid], weights[valid]
    if len(points) == 0:
        return points
    distance = np.full(len(points), np.inf)
    ids = [int(weights.argmax())]
    for _ in range(BUDGET-1):
        distance = np.minimum(distance, np.linalg.norm(points - points[ids[-1]], axis=1))
        score = distance * np.sqrt(weights / weights.max())
        score[distance < NOVELTY] = -1
        if score.max() < 0:
            break
        ids.append(int(score.argmax()))
    return points[ids]


def bounded_replace(start, proposed, scene, body):
    shift = proposed - start
    delta = np.linalg.norm(shift, axis=1, keepdims=True)
    shift *= np.minimum(1, LIMIT / delta.clip(min=1e-8))
    seam = body.normal(start)[:, 2] <= SEAM
    result = start.copy()
    for fraction in (1., .5, .25):
        points = start + fraction * shift
        can_move = (body.normal(points)[:, 2] > SEAM) & ~seam
        for i in np.flatnonzero(allowed(points, scene, body) & can_move & (result == start).all(axis=1)):
            distance = np.linalg.norm(result - points[i], axis=1)
            distance[i] = np.inf
            if distance.min() >= NOVELTY:
                result[i] = points[i]
    np.testing.assert_array_equal(start[seam], result[seam])
    if not allowed(result, scene, body).all():
        raise ValueError("Existing-point clearance or rear bounds violated")
    return result


def load_train(entries, bodies):
    donor, targets = {}, {}
    for name, entry in entries.items():
        if entry["split"] != "train":
            raise ValueError("Target read before freeze must use Train")
        with np.load(checked(entry["target"])) as data:
            full = data["sfm24"]
        target = full[in_rear(bodies[name].normal(full))]
        if len(target) >= 10:
            targets[name] = target
            donor[name] = bodies[name].normal(target)
    return donor, targets


def save_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def inputs():
    manifest = read(SOURCE / "manifest.json")
    split = read(checked(manifest["identity"]["input"]))["splits"]
    if {key: len(split[key]) for key in ("train", "validation", "test")} != {
            "train": 95, "validation": 10, "test": 8}:
        raise ValueError("Unexpected frozen split")
    train = {row["object"]: row for row in manifest["objects"] if row["split"] == "train"}
    val = {row["object"]: row for row in manifest["objects"] if row["split"] == "validation"}
    if len(train) != 95 or len(val) != 10 or set(train) & set(val):
        raise ValueError("Invalid train/validation split")
    return train, val


def panel(out, body, known, points, reference=None):
    labels = ("Input SfM", *points, *(("24-view rear reference",) if reference is not None else ()))
    im = Image.new("RGB", (250*len(labels), 3*190), "#f5f5f4")
    draw = ImageDraw.Draw(im)
    original = body.normal(known)
    clouds = {"Input SfM": np.empty((0, 3)), **{key: body.normal(value) for key, value in points.items()}}
    if reference is not None:
        clouds["24-view rear reference"] = body.normal(reference)
    scale = max(body.span) / 116
    for row, (angle, title) in enumerate(((0., "rear hypothesis"), (.66, "rear oblique"), (1.45, "side seam"))):
        def project(cloud):
            centered = (cloud - .5) * body.span / scale
            return np.column_stack((centered[:, 0]*np.cos(angle) - centered[:, 2]*np.sin(angle), centered[:, 1]))
        for col, label in enumerate(labels):
            draw.text((250*col+6, 190*row+5), label + " / " + title, fill="#202020")
            for cloud, color in ((original, "#8e989f"), (clouds[label], "#263e52")):
                uv = np.rint(project(cloud)*[1, -1] + [250*col + 125, 190*row + 102]).astype(int)
                for x, y in uv:
                    if 250*col+4 < x < 250*(col+1)-4 and 190*row+24 < y < 190*(row+1)-4:
                        draw.ellipse((x-1, y-1, x+1, y+1), fill=color)
    im.save(out)


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(131, 48), nn.SiLU(), nn.Linear(48, 3))

    def forward(self, encoder, points, condition):
        with torch.no_grad():
            encoded = encoder.encode(condition)
            local = encoder.sparse_features(points, encoded)
            global_features = encoded.global_embedding[:, None].expand(-1, points.shape[1], -1)
            features = torch.cat((points, local, global_features), dim=-1)
        return self.head(features)


def label_score(query, sigma, target):
    return oracle_score(query, sigma, torch.from_numpy(target))


def train_models(out, train_rows, tune):
    frozen = model(CHECKPOINT, conditional=True, state_key="model", expected_arm="E", device="cpu")
    score = model(CHECKPOINT, conditional=True, state_key="model", expected_arm="E", device="cpu")
    for param in score.parameters():
        param.requires_grad_(False)
    for module in (score.generated_global, score.head):
        module.requires_grad_(True)
    torch.manual_seed(16)
    residual = Residual()
    b_opt = torch.optim.Adam(residual.parameters(), lr=.002)
    c_opt = torch.optim.Adam((p for p in score.parameters() if p.requires_grad), lr=.0004) if tune else None
    rng = np.random.default_rng(16)
    jitter = torch.Generator().manual_seed(16)
    logs = []
    for step in range(TRAIN_STEPS):
        name, condition, clean, target = train_rows[int(rng.integers(len(train_rows)))]
        points = torch.from_numpy(clean)[None]
        sigma = NOISE[step % len(NOISE)]
        with torch.no_grad():
            desired = (sigma**2 * label_score(points, sigma, target)).clamp(-LIMIT, LIMIT)
        b_loss = (residual(frozen, points, condition) - desired).square().mean()
        b_opt.zero_grad()
        b_loss.backward()
        b_opt.step()
        c_value = None
        if c_opt is not None:
            noisy = points + sigma * torch.randn(points.shape, generator=jitter)
            with torch.no_grad():
                teacher = -sigma * label_score(noisy, sigma, target)
            c_loss = (score(noisy, points.new_tensor([sigma]), condition) - teacher).square().mean()
            c_opt.zero_grad()
            c_loss.backward()
            c_opt.step()
            c_value = float(c_loss.detach())
        if not np.isfinite(float(b_loss.detach())) or (c_value is not None and not np.isfinite(c_value)):
            raise ValueError("Nonfinite pilot loss")
        logs.append(dict(step=step+1, object=name, sigma=sigma, residual_loss=float(b_loss.detach()),
                         score_loss=c_value))
    save_csv(out / "training.csv", logs)
    torch.save(residual.state_dict(), out / "residual.pth")
    if tune:
        torch.save(score.state_dict(), out / "rear_score_short_pilot.pth")
    return frozen, residual.eval(), score.eval()


@torch.inference_mode()
def refine(scene, body, start, frozen, residual, score):
    condition = batch_condition([encode_input(scene)], "cpu")
    xyz = torch.from_numpy(start)[None]
    b = bounded_replace(start, (xyz + residual(frozen, xyz, condition))[0].numpy(), scene, body)
    result = {"A": start, "B": b}
    context = score.encode(condition)
    for seed in SEEDS:
        rng = torch.Generator().manual_seed(seed)
        points = xyz + NOISE[0] * torch.randn(xyz.shape, generator=rng)
        for width in NOISE:
            sigma = xyz.new_tensor([width])
            for _ in range(4):
                points = langevin_step(points, score.predict(points, sigma, context), sigma, torch.zeros_like(points))
        result[f"C_seed{seed}"] = bounded_replace(start, points[0].numpy(), scene, body)
    return result


def metrics(points, reference, scene, body):
    seam = body.normal(points)[:, 2] <= SEAM
    observed = cKDTree(scene["xyz"]).query(points)[0]
    row = dict(added=len(points), seam_points=int(seam.sum()),
               seam_input_distance_mean=float(observed[seam].mean()) if seam.any() else None)
    if len(reference):
        dist = cKDTree(reference).query(points)[0]
        row.update(reference=len(reference), distance=float(dist.mean()), precision=float((dist <= THRESHOLD).mean()),
                   recall=float((cKDTree(points).query(reference)[0] <= THRESHOLD).mean()))
    else:
        row.update(reference=0, distance=None, precision=None, recall=None)
    return row


def pilot_gate(start, scene, body):
    if len(start) == 0:
        return dict(pass_geometry=False, reasons=["no admissible template point"])
    seam = start[body.normal(start)[:, 2] <= SEAM]
    distances = cKDTree(scene["xyz"]).query(seam)[0]
    anchors = int((distances <= ATTACH_RADIUS).sum())
    reasons = []
    if body.sign_uncertain:
        reasons.append("longitudinal axis, camera sign or hull depth bounds are uncertain")
    if len(start) < 16:
        reasons.append("fewer than 16 admissible template points")
    if anchors < 3:
        reasons.append("fewer than 3 seam points within the input-only attachment radius")
    return dict(pass_geometry=not reasons, reasons=reasons, added=len(start), seam=len(seam),
                attachment_radius=ATTACH_RADIUS, anchors=anchors,
                min_seam_distance=float(distances.min()) if len(seam) else None)


def run(out, diagnostic, failure_panels):
    try:
        out.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        raise SystemExit(f"Output already exists: {out}. Pass a new directory with --output.") from None
    train, validation = inputs()
    scenes = {name: load_observation(entry) for name, entry in {**train, **validation}.items()}
    bodies = {name: fit_body(scene) for name, scene in scenes.items()}
    write(out/"orientation.json", {name: bodies[name].record() for name in validation})
    donor, targets = load_train(train, bodies)
    indexed = index_template(donor)
    train_rows, support = [], []
    for name, target in targets.items():
        points, weights, names = use_template(bodies[name], donor, indexed, name)
        if name in names:
            raise ValueError("Train template leaks the target object's surface")
        start = place_template(points, weights, scenes[name], bodies[name])
        if len(start) < 16:
            continue
        condition = batch_condition([encode_input(scenes[name])], "cpu")
        train_rows.append((name, condition, start, target))
        with np.load(checked(train[name]["target"])) as previous:
            old = cKDTree(previous["target"]).query(start)[0]
        new = cKDTree(target).query(start)[0]
        support.append(dict(object=name, added=len(start), old_in_6sigma=float((old <= 6*NOISE[0]).mean()),
                            rear_in_6sigma=float((new <= 6*NOISE[0]).mean()), other_train_donors=len(names)))
    save_csv(out/"train_support.csv", support)

    cases = {}
    gates = {}
    # Establish geometry and frozen baseline for the fixed one-object pilot before adding the next two.
    for name in VALIDATION:
        points, weights, names = use_template(bodies[name], donor, indexed, name)
        if set(names) - set(train):
            raise ValueError("Validation or Test appeared in the template")
        start = place_template(points, weights, scenes[name], bodies[name])
        cases[name] = start
        gates[name] = pilot_gate(start, scenes[name], bodies[name])
        np.savez_compressed(out/f"{name}_baseline.npz", observed=scenes[name]["xyz"], A=start)
        panel(out/f"{name}_baseline.png", bodies[name], scenes[name]["xyz"], {"A": start})
        if name == PILOT:
            gate = gates[name]
            write(out/"pilot_gate.json", gate)
            print(json.dumps(gate), flush=True)
            if not gate["pass_geometry"] and not failure_panels:
                write(out/"completion.json", dict(status="baseline_only", pilot=name, locked_test_opened=False,
                                                  validation_reference_opened=False, **gate))
                return
            if not gate["pass_geometry"]:
                break
    if not train_rows:
        write(out/"completion.json", dict(status="baseline_only", reason="No usable Train rear targets"))
        return
    frozen, residual, score = train_models(out, train_rows, not diagnostic)
    all_results = {}
    for name, start in cases.items():
        if len(start) < 16:
            all_results[name] = {"A": start}
            continue
        scene, body = scenes[name], bodies[name]
        result = refine(scene, body, start, frozen, residual, score)
        for key, xyz in result.items():
            if (len(xyz) != len(start) or not allowed(xyz, scene, body).all()
                    or cKDTree(xyz).query(xyz, k=2)[0][:, 1].min() < NOVELTY):
                raise ValueError(f"Candidate geometry audit failed: {name}/{key}")
        np.savez_compressed(out/f"{name}_frozen.npz", observed=scene["xyz"], **result)
        all_results[name] = result

    # Only now open the Validation 24-view references. None are read in the pilot or fit.
    rows = []
    for name, result in all_results.items():
        scene, body = scenes[name], bodies[name]
        with np.load(checked(validation[name]["target"])) as data:
            full = data["sfm24"]
        reference = full[in_rear(body.normal(full))]
        if len(result["A"]):
            for key, xyz in result.items():
                rows.append(dict(object=name, arm=key, sign_uncertain=body.sign_uncertain,
                                 cap_facing_views=body.cap_facing_views,
                                 **metrics(xyz, reference, scene, body)))
        panel(out/f"{name}_comparison.png", body, scene["xyz"], result, reference)
    save_csv(out/"comparison.csv", rows)
    write(out/"completion.json", dict(status="complete_geometry", cases=list(cases), input_views=6,
         training_objects=len(train), validation_audited=len(validation), locked_test_opened=False,
         seeds=SEEDS, noise=NOISE, training_rows=len(train_rows), steps=TRAIN_STEPS,
         c_mode="archived E diagnostic" if diagnostic else "small rear-conditioned fine-tune",
         failure_panels_only=not gate["pass_geometry"],
         case_gates=gates,
         checkpoint_sha256=sha256(CHECKPOINT.read_bytes()).hexdigest(),
         front_back_semantics="unverified; far longitudinal end of the input-only box"))
    print((out/"comparison.csv").read_text(), end="")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--diagnostic-e", action="store_true", help="Use archived E without rear fine-tuning")
    parser.add_argument("--failure-panels", action="store_true", help="Produce diagnostic point panels after a failed gate")
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.output, args.diagnostic_e, args.failure_panels)
