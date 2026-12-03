"""`aimemory-extractor fetch`: the only thing in aimemory that downloads a model.

pip installs code only. The daemon never downloads. A model arrives when
someone runs this, with the repository, revision and per-file sha256 written in
extractor.toml's [fetch] section (or given on the command line):

    [fetch]
    repo     = "owner/aimemory-extractor-e4b"
    revision = "<commit>"
    files    = { "extractor.Q8_0.gguf" = "<sha256>", "aimemory_labels.json" = "<sha256>" }

Each file streams to a `.part` file, is hashed as it arrives, and is renamed into
place only when its sha256 matches. A mismatch leaves nothing behind. For a
gated repository, set HF_TOKEN.

Offline hosts skip this entirely: copy the files over and point [gguf] model at
the path.
"""

import hashlib
import os

from . import paths

HF_BASE = "https://huggingface.co"


class FetchError(RuntimeError):
    pass


def target_dir(repo, revision, root=None):
    safe = repo.replace("/", "--")
    return os.path.join(root or paths.model_cache_dir(), safe, revision)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download(url, destination, expected, token="", client=None, progress=None):
    import httpx

    part = destination + ".part"
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    owned = client is None
    client = client or httpx.Client(timeout=httpx.Timeout(30.0, read=300.0),
                                    follow_redirects=True)
    digest = hashlib.sha256()
    try:
        with client.stream("GET", url, headers=headers) as response:
            if response.status_code == 401 or response.status_code == 403:
                raise FetchError(f"{url}: {response.status_code} -- gated or private; "
                                 "set HF_TOKEN")
            if response.status_code >= 400:
                raise FetchError(f"{url}: HTTP {response.status_code}")
            total = int(response.headers.get("content-length") or 0)
            done = 0
            with open(part, "wb") as handle:
                for chunk in response.iter_bytes(1 << 20):
                    handle.write(chunk)
                    digest.update(chunk)
                    done += len(chunk)
                    if progress:
                        progress(done, total)
    except BaseException:
        if os.path.exists(part):
            os.unlink(part)
        raise
    finally:
        if owned:
            client.close()

    actual = digest.hexdigest()
    if actual != expected.lower():
        os.unlink(part)
        raise FetchError(f"{os.path.basename(destination)}: sha256 {actual} does not match "
                         f"the expected {expected}")
    os.replace(part, destination)
    return destination


def fetch(repo, revision, files, root=None, token=None, base=HF_BASE, client=None,
          log=print):
    """Download `files` ({name: sha256}) from a Hugging Face repo. Returns the
    directory they are in. Files already present with the right hash are kept."""
    if not repo or not files:
        raise FetchError("nothing to fetch: set [fetch] repo and files in extractor.toml")
    token = os.environ.get("HF_TOKEN", "") if token is None else token
    directory = target_dir(repo, revision, root)
    os.makedirs(directory, exist_ok=True)
    for name, expected in files.items():
        if not expected or len(expected) != 64:
            raise FetchError(f"{name}: a 64-hex-digit sha256 is required")
        destination = os.path.join(directory, name)
        if os.path.isfile(destination) and sha256_file(destination) == expected.lower():
            log(f"{name}: already present and verified")
            continue
        url = f"{base.rstrip('/')}/{repo}/resolve/{revision}/{name}"
        log(f"{name}: downloading {url}")
        download(url, destination, expected, token=token, client=client)
        log(f"{name}: verified")
    return directory
