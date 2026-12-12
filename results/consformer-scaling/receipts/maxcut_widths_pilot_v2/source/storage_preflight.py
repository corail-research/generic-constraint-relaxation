#!/usr/bin/env python3
"""Validate EAI download/setup storage without printing arbitrary environment values."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import tempfile

REQUIRED = ('XDG_CACHE_HOME', 'HF_HOME', 'HF_HUB_CACHE', 'HF_DATASETS_CACHE', 'PIP_CACHE_DIR', 'TMPDIR')
OPTIONAL = ('HF_XET_CACHE', 'HF_ASSETS_CACHE', 'TRANSFORMERS_CACHE', 'CUDA_CACHE_PATH', 'TORCHINDUCTOR_CACHE_DIR', 'TORCH_HOME', 'TORCH_EXTENSIONS_DIR', 'TRITON_CACHE_DIR', 'UV_CACHE_DIR', 'WANDB_CACHE_DIR')


def check_paths(mount, environment):
    """Check real paths, including symlink escapes, and actual small writes."""
    mount = Path(mount).resolve()
    paths, errors = {}, []
    for variable in (*REQUIRED, *OPTIONAL):
        value = environment.get(variable)
        if not value:
            if variable in REQUIRED:
                errors.append(f'{variable} is unset')
            continue
        path = Path(value).expanduser().resolve()
        paths[variable] = str(path)
        if not path.is_relative_to(mount):
            errors.append(f'{variable} resolves outside the persistent mount: {path}')
            continue
        try:
            path.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryFile(dir=path) as probe:
                probe.write(b'cache-storage-probe')
                probe.flush()
        except OSError as exc:
            errors.append(f'{variable} is not writable: {type(exc).__name__}')
    return paths, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mount', required=True, help='Verified Toolkit data mount in this job')
    parser.add_argument('--output', required=True)
    parser.add_argument('--required-free-gib', type=float, default=0)
    args = parser.parse_args()
    mount = Path(args.mount).resolve()
    paths, errors = check_paths(mount, os.environ)
    root_device = os.stat('/').st_dev
    try:
        mount_device = mount.stat().st_dev
        if mount == Path('/') or (not mount.is_mount() and mount_device == root_device):
            errors.append('The supplied mount is not a distinct mounted filesystem; verify the Toolkit data binding')
        usage = shutil.disk_usage(mount)
        free_gib = usage.free / 1024**3
        if free_gib < args.required_free_gib:
            errors.append(f'Free space {free_gib:.2f} GiB is below the requested {args.required_free_gib:.2f} GiB')
    except OSError as exc:
        mount_device, free_gib = None, None
        errors.append(f'Cannot verify mounted storage: {type(exc).__name__}')
    result = {'status': 'failed' if errors else 'passed',
              'observed_at': datetime.now(timezone.utc).isoformat(),
              'mount': str(mount), 'mount_device': mount_device, 'root_device': root_device,
              'free_gib': free_gib, 'required_free_gib': args.required_free_gib,
              'cache_paths': paths, 'errors': errors}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)
    raise SystemExit(bool(errors))


if __name__ == '__main__':
    main()
