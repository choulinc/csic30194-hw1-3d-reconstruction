#!/usr/bin/env python3
"""Install the official Habitat-Sim headless binary in a project-local environment.

Run from the user's normal networked terminal. This does not install or clone
Habitat-Lab; the course simulator package directly uses Habitat-Sim.
"""
import argparse
import ctypes
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / '.tools'
ENVIRONMENT = ROOT / '.habitat'
MAMBA = TOOLS / 'micromamba'
MAMBA_URL = 'https://micro.mamba.pm/api/micromamba/linux-64/latest'


def run(command, env=None):
    print('+ ' + ' '.join(str(value) for value in command), flush=True)
    subprocess.run([str(value) for value in command], cwd=ROOT, env=env, check=True)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    if sys.platform != 'linux' or platform.machine() not in ('x86_64', 'amd64'):
        raise RuntimeError('This installer targets the course Linux x86_64 environment.')
    missing_graphics = []
    for library in ('libEGL.so.1', 'libOpenGL.so.0'):
        try:
            ctypes.CDLL(library)
        except OSError:
            missing_graphics.append(library)
    if missing_graphics:
        raise RuntimeError(
            'Missing system graphics libraries: ' + ', '.join(missing_graphics) + '.\n'
            'In the normal Ubuntu terminal run:\n'
            'sudo apt-get install -y --no-install-recommends libegl1 libegl-mesa0 libopengl0\n'
            'Then run this installer again.') from None
    TOOLS.mkdir(exist_ok=True)
    if not MAMBA.is_file():
        with tempfile.TemporaryDirectory(prefix='micromamba-', dir=TOOLS) as temporary:
            archive = Path(temporary) / 'micromamba.tar.bz2'
            print('Downloading official micromamba executable ...', flush=True)
            urllib.request.urlretrieve(MAMBA_URL, archive)
            with tarfile.open(archive, 'r:bz2') as package:
                member = package.getmember('bin/micromamba')
                if not member.isfile():
                    raise RuntimeError('Unexpected micromamba archive member.')
                stream = package.extractfile(member)
                with stream, MAMBA.with_suffix('.partial').open('wb') as output:
                    shutil.copyfileobj(stream, output)
            MAMBA.with_suffix('.partial').chmod(0o755)
            os.replace(MAMBA.with_suffix('.partial'), MAMBA)
    action = 'install' if (ENVIRONMENT / 'conda-meta/history').is_file() else 'create'
    run([MAMBA, '--root-prefix', TOOLS / 'mamba-root', action,
         '--prefix', ENVIRONMENT, '--yes', '--override-channels',
         '--channel', 'conda-forge', '--channel', 'aihabitat',
         'python=3.9', 'numpy=1.26.4', 'scipy', 'pyyaml', 'pip',
         'habitat-sim=0.3.3', 'headless', 'withbullet'])
    python = ENVIRONMENT / 'bin/python'
    run([python, '-m', 'pip', 'install', 'opencv-python-headless==4.8.0.76',
         'pygame==2.6.1'])
    run([python, '-m', 'pip', 'install', '--no-deps', '-e', ROOT / 'packages/simulator'])
    run([python, '-c',
         'import habitat_sim,magnum,cv2,simulator; '
         'print("Habitat-Sim", habitat_sim.__version__, "ready")'])
    status = {
        'python': str(python), 'habitat_sim_version': '0.3.3',
        'headless': True, 'bullet': True,
        'install_source': 'https://github.com/facebookresearch/habitat-sim/blob/v0.3.3/README.md',
        'micromamba_source': MAMBA_URL,
        'next_step': 'Use this Python interpreter to run scripts/collect_second_floor.py.',
    }
    output = ROOT / 'artifacts/habitat_setup.json'
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(status, indent=2) + '\n')
    print('\nREADY: the separate Habitat-Sim collection environment is installed.')
    print(json.dumps(status, indent=2))


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, OSError, ValueError, subprocess.CalledProcessError) as error:
        print('\nHabitat setup stopped: ' + str(error), file=sys.stderr)
        raise SystemExit(1)
