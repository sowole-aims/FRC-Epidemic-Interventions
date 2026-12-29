"""Project path helpers (no import-time computation)."""
from pathlib import Path

def find_project_root(start=None):
    """Find the project from a notebook or its parent directories."""
    path = Path.cwd() if start is None else Path(start).expanduser().resolve()
    for candidate in (path, *path.parents):
        if (candidate / "pyproject.toml").is_file() and (candidate / "rp_v").is_dir():
            return candidate
    raise FileNotFoundError("Set the working directory to the RP V project root.")

# Local, trusted project cache. Never load cache files supplied by strangers.
import hashlib
import json
import os
import pickle
import tempfile
import sys
from importlib.metadata import version

CACHE_SCHEMA = 1
CATEGORIES = {'networks','features','transmission','seeds','rankings'}

def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()

def file_digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()

def implementation_signature():
    return {'python': list(sys.version_info[:3]), 'dependencies': {p: version(p) for p in ('numpy','scipy','pandas','networkx')}, 'source': {p.name: file_digest(p) for p in sorted(Path(__file__).parent.glob('*.py'))}}

def graph_cache_identity(graph):
    # Include attributes and insertion order: published seed ties depend on order.
    return hashlib.sha256(pickle.dumps((graph.is_directed(), graph.is_multigraph(), graph.graph, list(graph.nodes(data=True)), list(graph.edges(data=True))), protocol=5)).hexdigest()

class PersistentCache:
    """Single-writer-per-key not required; atomic replacement, last writer wins.

    Keys must include every scientific input. Only use trusted local caches.
    """
    def __init__(self, root):
        self.root = Path(root)
        self.signature = implementation_signature()

    def key(self, category, inputs):
        if category not in CATEGORIES:
            raise ValueError('Unknown cache category')
        return hashlib.sha256(_json({'schema': CACHE_SCHEMA, 'implementation': self.signature, 'category': category, 'inputs': inputs})).hexdigest()

    def path(self, category, inputs):
        return self.root / category / (self.key(category, inputs) + '.cache')

    def get_or_compute(self, category, inputs, compute, validate=None):
        """Return (value, cache_hit). Validator raises or returns False on invalid data."""
        path = self.path(category, inputs)
        def check(value):
            if validate is not None and validate(value) is False:
                raise ValueError('Cache validation failed')
        try:
            with path.open('rb') as f:
                header = json.loads(f.readline(8192))
                payload = f.read()
            if header != {'key': path.stem, 'sha256': hashlib.sha256(payload).hexdigest()}:
                raise ValueError('Cache checksum or key mismatch')
            value = pickle.loads(payload)
            check(value)
            return value, True
        except (OSError, ValueError, EOFError, pickle.UnpicklingError, TypeError, AttributeError, ImportError, AssertionError, KeyError):
            pass
        value = compute()
        check(value)
        payload = pickle.dumps(value, protocol=5)
        header = _json({'key': path.stem, 'sha256': hashlib.sha256(payload).hexdigest()})
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
                tmp = Path(f.name)
                f.write(header + b'\n' + payload)
                f.flush(); os.fsync(f.fileno())
            os.replace(tmp, path)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
        return value, False
