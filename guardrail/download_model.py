"""Загрузка финальных весов из GitHub Release с обязательной проверкой SHA-256."""
import hashlib
import json
import os
import tempfile
import urllib.request
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    folder = Path(__file__).resolve().parent / 'model'
    manifest = json.loads((folder/'weights.json').read_text())
    target = folder / manifest['filename']
    if target.exists():
        if target.stat().st_size != manifest['size_bytes'] or sha256(target) != manifest['sha256']:
            raise RuntimeError('Существующие веса не совпадают с манифестом. Сохраните их отдельно перед повторной загрузкой.')
        print('Веса уже загружены; SHA-256 совпадает.')
        return
    request = urllib.request.Request(manifest['url'], headers={'User-Agent':'aimentor-guardrail'})
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=folder, suffix='.part', delete=False) as output:
            temp = Path(output.name)
            with urllib.request.urlopen(request, timeout=120) as response:
                for chunk in iter(lambda: response.read(1024 * 1024), b''):
                    output.write(chunk)
        if temp.stat().st_size != manifest['size_bytes'] or sha256(temp) != manifest['sha256']:
            raise RuntimeError('Проверка размера/SHA-256 не пройдена. Непроверенные веса не установлены.')
        os.replace(temp, target)
        print('Веса загружены; SHA-256 совпадает.')
    finally:
        if temp is not None and temp.exists():
            temp.unlink()  # Только собственный временный файл текущей загрузки.


if __name__ == '__main__':
    main()
