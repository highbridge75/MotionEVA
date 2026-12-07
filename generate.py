import argparse
import os
import subprocess
import sys

import numpy as np
import torch

from models.config import load_config, resolve_path
from models.model import load_checkpoint
from models.recover_joints import recover_joints
from models.sampling import sample_ab, sample_long
from models.text_encoder import TextEncoder
from utils.download import DISTILBERT, DISTILBERT_FILES, hf_model, released


def prompt_latents(args, fps: int, time_ds: int) -> list:
    n = len(args.prompts)
    values = args.frames if args.frames is not None else args.seconds
    if len(values) == 1:
        values = values * n
    if len(values) != n:
        raise SystemExit(f'{n} prompts but {len(values)} durations')
    frames = values if args.frames is not None else [int(round(s * fps)) for s in values]
    lats = [int(f) // time_ds for f in frames]
    if min(lats) < 1:
        raise SystemExit(f'every prompt needs at least {time_ds} frames, got {frames}')
    return lats


@torch.no_grad()
def generate(model, text, prompts: list, lats: list, seed: int, gen: dict, device) -> torch.Tensor:
    torch.manual_seed(seed)
    target_guidance_scale = gen.get('target_guidance_scale')
    uncond = text.null(1) if target_guidance_scale is not None else None
    common = dict(uncond=uncond, target_guidance_scale=target_guidance_scale, ramp_latents=gen.get('ramp_latents'),
                  attn_window=gen.get('attn_window'), temperature=float(gen.get('temperature', 1.0)))
    if len(prompts) <= 2:
        lat_a = torch.tensor([lats[0]], device=device)
        lat_b = torch.tensor([lats[1] if len(lats) > 1 else 0], device=device)
        text_a = text([prompts[0]])
        text_b = text([prompts[1] if len(prompts) > 1 else prompts[0]])
        return sample_ab(model, lat_a, lat_b, text_a, text_b, kv_cache=bool(gen.get('kv_cache', True)), **common)[0]
    texts = [text([p]) for p in prompts]
    return sample_long(model, torch.tensor([lats], device=device), texts, **common)[0]


def save_motion(out: str, feats: torch.Tensor, prompts: list, lats: list, seed: int, time_ds: int, fps: int,
                mean: np.ndarray, std: np.ndarray, dataset: str) -> np.ndarray:
    ends = np.cumsum(lats) * time_ds
    feats = feats[:int(ends[-1])].float().cpu().numpy()
    motion = (feats * std + mean).astype(np.float32)
    joints = recover_joints(torch.from_numpy(motion), dataset).numpy().astype(np.float32)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    np.savez(out, feats=feats, motion=motion, joints=joints, texts=np.array(prompts), frames=ends.astype(np.int64),
             fps=fps, seed=seed)
    return ends


def main() -> None:
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('--config', required=True, help='configs/babel.yaml or configs/snapmogen.yaml')
    p.add_argument('--ckpt', default=None, help='release checkpoint (default: paths.checkpoint)')
    p.add_argument('--prompts', nargs='+', required=True, help='prompts in order, one per segment')
    d = p.add_mutually_exclusive_group(required=True)
    d.add_argument('--seconds', type=float, nargs='+', help='seconds per prompt (one value: all prompts)')
    d.add_argument('--frames', type=int, nargs='+', help='frames per prompt (one value: all prompts)')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', required=True, help='output .npz (the video is saved next to it as .mp4)')
    p.add_argument('--no-video', action='store_true', help='do not render the .mp4')
    p.add_argument('--device', default='cuda')
    p.add_argument('--target-guidance-scale', type=float, default=None,
                   help='default: generation.target_guidance_scale')
    p.add_argument('--ramp-latents', type=float, default=None, help='default: generation.ramp_latents')
    a = p.parse_args()

    cfg = load_config(a.config)
    gen = dict(cfg['generation'])
    for key, value in (('target_guidance_scale', a.target_guidance_scale), ('ramp_latents', a.ramp_latents)):
        if value is not None:
            gen[key] = value
    if not a.out.endswith('.npz'):
        raise SystemExit('--out must end with .npz')
    mp4 = None if a.no_video else a.out[:-4] + '.mp4'
    for f in (a.out, mp4):
        if f is not None and os.path.exists(f):
            raise SystemExit(f'{f} exists; not overwriting it')
    device = torch.device(a.device)

    released(cfg, ('mean', 'std') if a.ckpt else ('checkpoint', 'mean', 'std'))
    model = load_checkpoint(resolve_path(a.ckpt or cfg['paths']['checkpoint'])).to(device).eval()
    if {k: getattr(model, k) for k in ('nfeats', 'latent_dim', 'hidden_dim', 'time_ds')} != \
            {k: cfg['model'][k] for k in ('nfeats', 'latent_dim', 'hidden_dim', 'time_ds')}:
        raise SystemExit('the checkpoint does not match the model section of the config')
    hf_model(resolve_path(cfg['paths']['text_encoder']), DISTILBERT_FILES, DISTILBERT, 'DistilBERT')
    text = TextEncoder(resolve_path(cfg['paths']['text_encoder'])).to(device)
    mean = np.load(resolve_path(cfg['paths']['mean']))
    std = np.load(resolve_path(cfg['paths']['std']))

    lats = prompt_latents(a, int(gen['fps']), model.time_ds)
    feats = generate(model, text, a.prompts, lats, a.seed, gen, device)
    ends = save_motion(a.out, feats, a.prompts, lats, a.seed, model.time_ds, int(gen['fps']), mean, std, cfg['dataset'])
    T = int(ends[-1])
    print(f'{a.out}: {T} frames ({T / gen["fps"]:.2f} s), {len(a.prompts)} prompts, segment ends {ends.tolist()}', flush=True)
    if mp4 is not None:
        visualize = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'demo', 'visualize.py')
        subprocess.run([sys.executable, visualize, a.out, mp4], check=True)


if __name__ == '__main__':
    main()
