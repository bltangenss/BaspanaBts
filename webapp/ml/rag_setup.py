"""Download pinned public local RAG generator; never needs an API key.

The 1.83 GB model/runtime stay in ignored .cache. Download and execution sources
are official Qwen and ggml-org releases. Existing matching files are reused.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import time
import zipfile
import requests

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / '.cache' / 'rag_runtime'
ART = ROOT / 'artifacts_rag_20261125'
REVISION = '90862c4b9d2787eaed51d12237eafdfe7c5f6077'
TAG = 'b12711'
MODEL = {
    'filename': 'Qwen3-1.7B-Q8_0.gguf',
    'url': f'https://huggingface.co/Qwen/Qwen3-1.7B-GGUF/resolve/{REVISION}/Qwen3-1.7B-Q8_0.gguf',
    'sha256': '061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a',
    'bytes': 1834426016,
}
RUNTIME = {
    'filename': 'llama-b12711-bin-win-vulkan-x64.zip',
    'url': 'https://github.com/ggml-org/llama.cpp/releases/download/b12711/llama-b12711-bin-win-vulkan-x64.zip',
    'sha256': '874ed805054650e1a39f32d644bb89efb0c7821d1b50fa7452296b7137e4eb79',
    'bytes': 39090341,
}


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(2 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def download(spec):
    path = CACHE / spec['filename']
    if path.is_file():
        if path.stat().st_size == spec['bytes'] and sha(path) == spec['sha256']:
            print('Reused verified ' + path.name, flush=True)
            return path
        raise ValueError('Existing artifact differs; preserve it and investigate: ' + path.name)
    partial = path.with_suffix(path.suffix + '.part')
    offset = partial.stat().st_size if partial.exists() else 0
    if offset == spec['bytes']:
        if sha(partial) != spec['sha256']:
            raise ValueError('Completed partial has an invalid checksum; preserved for inspection')
        partial.rename(path)
        return path
    if offset > spec['bytes']:
        raise ValueError('Partial exceeds pinned size; preserved for inspection')
    headers = {'Range': f'bytes={offset}-'} if offset else {}
    started = time.monotonic()
    with requests.get(spec['url'], headers=headers, stream=True, timeout=(30, 90)) as response:
        response.raise_for_status()
        if offset and response.status_code != 206:
            raise RuntimeError('Server did not honor resume; partial file preserved')
        if offset and not response.headers.get('Content-Range', '').startswith(f'bytes {offset}-'):
            raise RuntimeError('Unexpected resume range')
        completed = offset
        last = offset
        with partial.open('ab' if partial.exists() else 'xb') as output:
            for chunk in response.iter_content(65536):
                if not chunk:
                    continue
                if time.monotonic()-started > 1800:
                    raise TimeoutError('Download exceeded30minutes; partial is resumable')
                output.write(chunk)
                completed += len(chunk)
                if completed > spec['bytes']:
                    raise ValueError('Download exceeds pinned size')
                if completed-last >= 128*1024*1024:
                    print(f'{path.name}: {completed}/{spec["bytes"]}', flush=True)
                    last = completed
    if partial.stat().st_size != spec['bytes'] or sha(partial) != spec['sha256']:
        raise ValueError('Downloaded artifact checksum mismatch')
    partial.rename(path)
    print('Verified ' + path.name, flush=True)
    return path


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    ART.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        paths = list(pool.map(download, [MODEL, RUNTIME]))
    destination = CACHE / ('llama-' + TAG + '-vulkan')
    destination.mkdir(exist_ok=True)
    with zipfile.ZipFile(paths[1]) as archive:
        for entry in archive.infolist():
            target = (destination / entry.filename).resolve()
            if not target.is_relative_to(destination.resolve()) or (entry.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError('Unsafe runtime archive member')
            if entry.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            data = archive.read(entry)
            if target.exists():
                if hashlib.sha256(data).hexdigest() != sha(target):
                    raise ValueError('Existing runtime member changed')
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    executables = list(destination.rglob('llama-server.exe'))
    if len(executables) != 1:
        raise ValueError('Expected exactly one llama-server.exe')
    exe = executables[0]
    manifest = {
        'schema_version': 1,
        'model': 'Qwen3-1.7B-Q8_0', 'model_repository': 'Qwen/Qwen3-1.7B-GGUF',
        'revision': REVISION, 'model_license': 'Apache-2.0',
        'model_license_url': f'https://huggingface.co/Qwen/Qwen3-1.7B-GGUF/blob/{REVISION}/LICENSE',
        'model_path': paths[0].relative_to(ROOT).as_posix(), 'model_artifact': MODEL,
        'runtime': 'llama.cpp', 'runtime_tag': TAG, 'runtime_license': 'MIT',
        'runtime_license_url': f'https://github.com/ggml-org/llama.cpp/blob/{TAG}/LICENSE',
        'runtime_archive': RUNTIME,
        'executable_path': exe.relative_to(ROOT).as_posix(),
        'runtime_sha256': {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(destination.rglob('*')) if p.is_file()},
        'backend': 'Vulkan', 'context_tokens': 4096, 'max_output_tokens': 256,
        'gpu_layers': 99, 'threads': 2, 'thinking': False,
        'inference_network': 'loopback only; no external inference API',
    }
    target = ART / 'generator_manifest.json'
    target.write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({'status': 'READY', 'model': manifest['model'], 'manifest': str(target)}, indent=2))


if __name__ == '__main__':
    main()
