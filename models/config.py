import os

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOCAL_PATHS = os.path.join(ROOT, 'configs', 'local_paths.yaml')


def load_config(path: str, local_paths: str = LOCAL_PATHS) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    if local_paths and os.path.exists(local_paths):
        with open(local_paths) as f:
            local = yaml.safe_load(f) or {}
        cfg.setdefault('paths', {}).update(local.get(cfg.get('dataset'), None) or {})
    return cfg


def resolve_path(path: str) -> str:
    return path if os.path.isabs(path) else os.path.join(ROOT, path)
