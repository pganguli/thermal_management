# Shim for `pip install -e .` on Python 3.6 (setuptools <= 59.6 has no PEP 660
# editable builds, so pip falls back to `setup.py develop`). Metadata is in setup.cfg.
from setuptools import setup

setup()
