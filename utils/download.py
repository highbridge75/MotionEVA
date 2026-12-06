import os

from huggingface_hub import hf_hub_download, snapshot_download

from models.config import ROOT, resolve_path

DISTILBERT = dict(repo_id='distilbert/distilbert-base-uncased', revision='12040accade4e8a0f71eabdb258fecc2e7e948be')
DISTILBERT_FILES = ('config.json', 'model.safetensors', 'tokenizer.json', 'tokenizer_config.json', 'vocab.txt')
WEIGHTS = dict(repo_id='highbridge75/MotionEVA', revision='68a8942dada609bef92c2725260c3d50b9f2eb1b')


def released(cfg: dict, keys: tuple) -> None:
    root = os.path.join(ROOT, 'checkpoints')
    for key in keys:
        f = resolve_path(cfg['paths'][key])
        rel = os.path.relpath(f, root)
        if os.path.exists(f) or rel.startswith(os.pardir):
            continue
        print(f'downloading {rel} of the released weights -> {f}', flush=True)
        hf_hub_download(filename=rel.replace(os.sep, '/'), local_dir=root, **WEIGHTS)


def hf_model(dst: str, files: tuple, spec: dict, name: str) -> None:
    if not all(os.path.exists(os.path.join(dst, f)) for f in files):
        print(f'downloading {name} -> {dst}', flush=True)
        snapshot_download(local_dir=dst, allow_patterns=list(files), **spec)
