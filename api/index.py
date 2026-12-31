import os

os.environ.setdefault("FOOTNOTE_CACHE", "/tmp/footnote-cache")  # the only writable path on Vercel

from footnote.server import app  # noqa: E402,F401
