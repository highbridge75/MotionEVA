import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from models.config import load_config, resolve_path  # noqa: E402
from models.model import load_checkpoint  # noqa: E402
from models.sampling import LatentStream  # noqa: E402
from models.text_encoder import TextEncoder  # noqa: E402
from utils.download import DISTILBERT, DISTILBERT_FILES, hf_model, released  # noqa: E402

FRAMES_PER_UNIT = 4
SPARE_SLOTS = 64
JOINTS = 24
SCALE = 1.62 / 84.28


def qinv_rot_y(ang, v):
    c, s = torch.cos(ang), torch.sin(ang)
    c2, s2 = c * c - s * s, 2 * c * s
    x, y, z = v[..., 0], v[..., 1], v[..., 2]
    return torch.stack((c2 * x - s2 * z, y, s2 * x + c2 * z), -1)


class RootIntegrator:

    def __init__(self, dev, n_joints, scale):
        self.dev, self.nj, self.scale = dev, n_joints, scale
        self.reset()

    def reset(self):
        self.ang = torch.zeros((), device=self.dev)
        self.pos = torch.zeros(3, device=self.dev)

    def state(self):
        return self.ang.clone(), self.pos.clone()

    def restore(self, s):
        self.ang, self.pos = s[0].clone(), s[1].clone()

    def joints(self, raw):
        out = []
        for t in range(raw.shape[0]):
            d = raw[t]
            r_pos = torch.stack((self.pos[0], d[3], self.pos[2]))
            loc = d[148:148 + self.nj * 3].view(self.nj, 3)
            loc = qinv_rot_y(self.ang.expand(loc.shape[0]), loc)
            loc = torch.stack((loc[:, 0] + r_pos[0], loc[:, 1], loc[:, 2] + r_pos[2]), -1)
            out.append(loc * self.scale)
            self.ang = self.ang + d[0] / 2
            vel = torch.stack((d[1], torch.zeros_like(d[1]), d[2]))
            self.pos = self.pos + qinv_rot_y(self.ang, vel)
        return torch.stack(out, 0)


class MotionEVA:

    def __init__(self, device='cuda', config=os.path.join(os.path.dirname(HERE), 'configs', 'snapmogen.yaml')):
        cfg = load_config(config)
        if cfg['dataset'] != 'snapmogen':
            raise ValueError('the demo uses the SnapMoGen model')
        gen = cfg['generation']
        self.dev = torch.device(device)
        released(cfg, ('checkpoint', 'mean', 'std'))
        self.fps, self.nj = int(gen['fps']), JOINTS
        self.target_guidance_scale, self.ramp_latents = float(gen['target_guidance_scale']), gen['ramp_latents']
        self.attn_window = int(gen['attn_window'])
        self.model = load_checkpoint(resolve_path(cfg['paths']['checkpoint'])).to(self.dev).eval().requires_grad_(False)
        text_path = resolve_path(cfg['paths']['text_encoder'])
        hf_model(text_path, DISTILBERT_FILES, DISTILBERT, 'DistilBERT')
        self.text = TextEncoder(text_path).to(self.dev)
        self.uncond = self.text.null(1)
        self.mean = torch.from_numpy(np.load(resolve_path(cfg['paths']['mean']))).float().to(self.dev)
        self.std = torch.from_numpy(np.load(resolve_path(cfg['paths']['std']))).float().to(self.dev)
        raw = torch.from_numpy(np.load(os.path.join(HERE, 'assets', 'stand_pose.npy'))).float().to(self.dev)
        self.stand_joints = RootIntegrator(self.dev, self.nj, SCALE).joints(raw)[0].cpu().numpy()
        self.words = {}

    def encode(self, text):
        if text not in self.words:
            self.words[text] = self.text([text])
        return self.words[text]


class Stream:

    def __init__(self, m: MotionEVA):
        self.m = m
        self.stream = LatentStream(m.model, m.target_guidance_scale, m.ramp_latents, m.attn_window, ring=True)
        self.root = RootIntegrator(m.dev, m.nj, SCALE)
        self.begin()

    def begin(self, seed=0):
        self.texts = []
        self.stream.begin(self.texts, self.m.uncond, torch.Generator(device=self.m.dev).manual_seed(seed),
                          self.m.attn_window + SPARE_SLOTS)
        self.root.reset()
        self.roots = {0: self.root.state()}

    def add_caption(self, text):
        self.texts.append(self.m.encode(text))
        return len(self.texts) - 1

    def commit(self, n_kept):
        self.stream.commit(n_kept)
        self.roots[n_kept] = self.root.state()
        for n in [n for n in self.roots if 0 < n < n_kept - 64]:
            del self.roots[n]

    def rollback(self, n_keep):
        self.stream.rollback(n_keep)
        self.root.restore(self.roots[n_keep])

    @torch.no_grad()
    def unit(self, cap):
        frames = self.stream.step(cap) * self.m.std + self.m.mean
        return frames, self.root.joints(frames)
