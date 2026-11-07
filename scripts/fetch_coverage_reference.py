#!/usr/bin/env python3
"""Fetch only the official Replica navmesh/metadata for coverage evaluation.

HTTP byte ranges avoid downloading texture assets. ZIP CRC checks and SHA-256
record the extracted inputs. Assets remain outside the submitted source ZIP.
"""
from html.parser import HTMLParser
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

import requests

ROOT = Path(__file__).resolve().parents[1]
SOURCE = 'https://drive.google.com/uc?export=download&id=1zHA2AYRtJOmlRaHNuXOvC_OaVxHe56M4'
TARGETS = ('apartment_0/habitat/mesh_semantic.navmesh',
           'apartment_0/habitat/info_semantic.json')


class DownloadForm(HTMLParser):
    def __init__(self):
        super().__init__()
        self.action = None
        self.fields = {}

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == 'form' and attrs.get('id') == 'download-form':
            self.action = attrs['action']
        if tag == 'input' and attrs.get('name'):
            self.fields[attrs['name']] = attrs.get('value', '')


class RangedArchive(io.RawIOBase):
    def __init__(self, session, url, params):
        self.session, self.url, self.params, self.position = session, url, params, 0
        response = self.request('bytes=-65536')
        self.length = int(response.headers['Content-Range'].rsplit('/', 1)[1])
        self.tail = response.content

    def request(self, span):
        response = self.session.get(self.url, params=self.params,
            headers={'Range': span, 'Accept-Encoding': 'identity'}, timeout=90)
        response.raise_for_status()
        if response.status_code != 206:
            raise RuntimeError('The asset endpoint did not honor byte ranges.')
        return response

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = offset if whence == 0 else self.position + offset if whence == 1 else self.length + offset
        if self.position < 0:
            raise ValueError('Negative archive seek')
        return self.position

    def read(self, size=-1):
        size = self.length-self.position if size < 0 else min(size, self.length-self.position)
        if size <= 0:
            return b''
        if self.position >= self.length-len(self.tail):
            start = self.position-(self.length-len(self.tail))
            data = self.tail[start:start+size]
        else:
            data = self.request(f'bytes={self.position}-{self.position+size-1}').content
        if len(data) != size:
            raise RuntimeError('Incomplete HTTP byte range')
        self.position += len(data)
        return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--include-mesh', action='store_true',
                        help='Also fetch the vertex-colored semantic mesh for targeted recapture.')
    args = parser.parse_args()
    output = ROOT / 'artifacts/coverage_audit/reference_assets'
    output.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    response = session.get(SOURCE, stream=True, timeout=30)
    response.raise_for_status()
    if 'text/html' in response.headers.get('Content-Type', ''):
        form = DownloadForm()
        form.feed(response.text)
        if not form.action:
            raise RuntimeError('No public download confirmation form found.')
        url, params = form.action, form.fields
    else:
        url, params = response.url, {}
    response.close()
    remote = RangedArchive(session, url, params)
    manifest = {'source': SOURCE, 'archive_bytes': remote.length, 'files': []}
    with zipfile.ZipFile(remote) as archive:
        for name in TARGETS + (('apartment_0/habitat/mesh_semantic.ply',) if args.include_mesh else ()):
            info = archive.getinfo(name)
            data = archive.read(name)  # ZipFile checks the member CRC.
            target = output / Path(name).name
            target.write_bytes(data)
            manifest['files'].append({'member': name, 'bytes': len(data),
                'crc32': f'{info.CRC:08x}', 'sha256': hashlib.sha256(data).hexdigest()})
            print('Verified reference:', name, len(data), 'bytes', flush=True)
    (output / 'source_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()
