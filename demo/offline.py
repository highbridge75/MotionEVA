import argparse
import csv
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from generate import generate, save_motion  # noqa: E402
from models.config import load_config, resolve_path  # noqa: E402
from models.model import load_checkpoint  # noqa: E402
from models.text_encoder import TextEncoder  # noqa: E402
from utils.download import DISTILBERT, DISTILBERT_FILES, hf_model, released  # noqa: E402

RENDER_WORKERS = 4


def read_prompts(path: str) -> dict:
    seqs = {}
    with open(path, newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f, skipinitialspace=True):
            seqs.setdefault(row['id'].strip(), []).append((row['prompt'].strip(), int(row['length'])))
    return seqs


def render(npz: str, mp4: str) -> None:
    subprocess.run([sys.executable, os.path.join(HERE, 'visualize.py'), npz, mp4], check=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--csv', default=os.path.join(HERE, 'offline_prompts.csv'))
    p.add_argument('--num-samples', type=int, default=5)
    p.add_argument('--out', default='demo_vis')
    p.add_argument('--device', default='cuda')
    a = p.parse_args()

    cfg = load_config(os.path.join(os.path.dirname(HERE), 'configs', 'snapmogen.yaml'))
    gen, P = cfg['generation'], cfg['paths']
    device = torch.device(a.device)
    released(cfg, ('checkpoint', 'mean', 'std'))
    hf_model(resolve_path(P['text_encoder']), DISTILBERT_FILES, DISTILBERT, 'DistilBERT')
    model = load_checkpoint(resolve_path(P['checkpoint'])).to(device).eval()
    text = TextEncoder(resolve_path(P['text_encoder'])).to(device)
    mean, std = np.load(resolve_path(P['mean'])), np.load(resolve_path(P['std']))
    unit, fps = model.time_ds, int(gen['fps'])

    seqs = read_prompts(a.csv)
    with ThreadPoolExecutor(RENDER_WORKERS) as pool:
        jobs = []
        for sid, rows in seqs.items():
            prompts, lats = [r[0] for r in rows], [r[1] // unit for r in rows]
            if min(lats) < 1:
                raise SystemExit(f'prompt{sid}: every prompt needs at least {unit} frames')
            for k in range(1, a.num_samples + 1):
                npz = os.path.join(a.out, f'prompt{sid}', f'sample_{k}.npz')
                mp4 = npz[:-4] + '.mp4'
                if not os.path.exists(npz):
                    feats = generate(model, text, prompts, lats, k - 1, gen, device)
                    save_motion(npz, feats, prompts, lats, k - 1, unit, fps, mean, std, cfg['dataset'])
                if not os.path.exists(mp4):
                    jobs.append(pool.submit(render, npz, mp4))
        for job in jobs:
            job.result()
    print(f'{len(seqs)} prompt sequences x {a.num_samples} samples in {a.out}', flush=True)


if __name__ == '__main__':
    main()
