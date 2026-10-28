#!/usr/bin/env python3
"""Prepare HW1 dependencies/data from the user's ordinary networked terminal.

The agent's isolated terminal cannot download these files. This script never
changes DNS, routes, proxy settings or system packages. The dependency environment
and datasets stay inside this project; download tools may use ordinary user
caches. Existing validated downloads/captures are reused.
"""
import argparse
import ctypes
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import venv
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PHASE1_ID = '17dnyifA0LOi6CXWGOYgl3db1WSuOOHbl'
REPLICA_ID = '1zHA2AYRtJOmlRaHNuXOvC_OaVxHe56M4'


def run(command):
    print('+ ' + ' '.join(str(part) for part in command), flush=True)
    subprocess.run([str(part) for part in command], cwd=ROOT, check=True)


def check_system_libraries():
    if sys.platform.startswith('linux'):
        try:
            ctypes.CDLL('libGL.so.1')
        except OSError as error:
            raise RuntimeError(
                'OpenCV and Open3D require the system OpenGL loader.\n'
                'In your ordinary Ubuntu terminal, run:\n'
                '  sudo apt-get update\n'
                '  sudo apt-get install -y --no-install-recommends libgl1\n'
                'Then rerun this setup script. Existing Python packages are retained.\n'
                'Loader detail: ' + str(error)) from None


def check_network():
    failed = []
    for host in ('pypi.org', 'files.pythonhosted.org', 'drive.google.com'):
        try:
            socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
        except OSError:
            failed.append(host)
    if failed:
        if any(os.environ.get(name) for name in ('HTTPS_PROXY', 'HTTP_PROXY', 'ALL_PROXY',
                                                'https_proxy', 'http_proxy', 'all_proxy')):
            print('Direct DNS lookup failed; continuing with the inherited proxy configuration.', flush=True)
            return
        raise RuntimeError(
            'DNS is unavailable for: ' + ', '.join(failed) + '.\n'
            'Run this script from your ordinary Ubuntu terminal on the machine '
            'sharing this project directory, rather than the isolated agent terminal. '
            'No DNS or network settings were modified.')


def ensure_environment():
    folder = ROOT / '.venv'
    python = folder / 'bin/python'
    if folder.is_symlink():
        raise RuntimeError('Refusing to modify a symlinked .venv directory.')
    if folder.exists() and not (folder / 'pyvenv.cfg').is_file():
        raise RuntimeError('Existing .venv is not a recognized virtual environment.')
    if not python.exists():
        venv.EnvBuilder(with_pip=False).create(folder)
    has_pip = subprocess.run([str(python), '-m', 'pip', '--version'],
                             capture_output=True).returncode == 0
    if not has_pip:
        bootstrap = Path.home() / '.local/h100-pip.pyz'
        if bootstrap.is_file():
            run([sys.executable, bootstrap, '--python', python, 'install', 'pip'])
        elif importlib.util.find_spec('pip') is not None:
            run([sys.executable, '-m', 'pip', '--python', python, 'install', 'pip'])
        else:
            run([python, '-m', 'ensurepip', '--upgrade'])
    run([python, '-m', 'pip', 'install', '-r', ROOT / 'requirements-reconstruction.txt', 'gdown'])
    run([python, '-c', 'import cv2, open3d, rdflib; print("Native reconstruction dependencies ready")'])
    return python


def verify_zip(path):
    with zipfile.ZipFile(path) as archive:
        bad = archive.testzip()
        if bad is not None:
            raise RuntimeError(f'ZIP CRC verification failed: {bad}')


def download(python, identifier, name):
    folder = ROOT / 'downloads'
    folder.mkdir(exist_ok=True)
    destination = folder / name
    if destination.is_file():
        verify_zip(destination)
        print('Reusing validated archive: ' + str(destination), flush=True)
        return destination
    partial = destination.with_suffix(destination.suffix + '.part')
    run([python, '-m', 'gdown', identifier, '-O', partial, '--continue'])
    verify_zip(partial)
    os.replace(partial, destination)
    return destination


def safe_extract(archive_path, destination):
    """Validate all members and stage extraction without replacing existing data."""
    destination = Path(destination)
    if destination.exists():
        raise RuntimeError('Refusing to replace existing data: ' + str(destination))
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='.' + destination.name + '-', dir=destination.parent))
    try:
        with zipfile.ZipFile(archive_path) as archive:
            members = archive.infolist()
            for entry in members:
                member = PurePosixPath(entry.filename)
                if member.is_absolute() or '..' in member.parts or '\\' in entry.filename:
                    raise ValueError('Unsafe ZIP member: ' + entry.filename)
                if stat.S_ISLNK(entry.external_attr >> 16):
                    raise ValueError('Symlink ZIP member is unsupported: ' + entry.filename)
            needed = sum(member.file_size for member in members)
            if needed + 128 * 1024**2 > shutil.disk_usage(staging).free:
                raise RuntimeError('Insufficient disk space for archive extraction.')
            archive.extractall(staging)
        os.replace(staging, destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return destination


def find_captures(folder):
    if not folder.is_dir():
        return []
    captures = []
    for intrinsics in folder.rglob('intrinsics.json'):
        parent = intrinsics.parent
        if all((parent / name).is_dir() for name in ('rgb', 'depth')) and (parent / 'GT_pose.npy').is_file():
            captures.append(str(parent.resolve()))
    return sorted(captures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replica', action='store_true',
                        help='Also download/extract the official Replica apartment_0 assets; Habitat installation is separate.')
    args = parser.parse_args()
    check_system_libraries()
    check_network()
    python = ensure_environment()
    destination = ROOT / 'eval/first_floor'
    captures = find_captures(destination)
    if not captures:
        archive = download(python, PHASE1_ID, 'first_floor.zip')
        safe_extract(archive, destination)
        captures = find_captures(destination)
        if not captures:
            raise RuntimeError('Archive extracted but no RGB/depth/intrinsics/GT capture directory was found.')
    scene = ROOT / 'replica_v1/apartment_0/habitat/mesh_semantic.ply'
    if args.replica and not scene.is_file():
        archive = download(python, REPLICA_ID, 'apartment_0.zip')
        safe_extract(archive, ROOT / 'replica_v1')
        if not scene.is_file():
            raise RuntimeError('Replica archive extracted; expected scene path not found: ' + str(scene))
    status = {
        'reconstruction_python': str(python),
        'phase1_captures': captures,
        'replica_scene': str(scene) if scene.is_file() else None,
        'habitat_collection_environment_ready': False,
        'next_step': 'Ask the agent to run native checks and Phase 1 reconstruction. Phase 2 still requires Habitat installation and a student-collected capture.',
    }
    output = ROOT / 'artifacts/host_setup.json'
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(status, indent=2) + '\n')
    print('\nREADY: reconstruction dependencies and Phase 1 capture are available.')
    print(json.dumps(status, indent=2))


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, OSError, ValueError, zipfile.BadZipFile, subprocess.CalledProcessError) as error:
        print('\nSetup stopped: ' + str(error), file=sys.stderr)
        raise SystemExit(1)
