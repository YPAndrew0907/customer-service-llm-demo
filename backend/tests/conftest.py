"""Shared fixtures for the llmdemo backend tests.

The encoder (RoBERTa on CPU, a couple of seconds) is loaded once per session. The local
generator (Qwen2.5-0.5B, about 1 GB onto the GPU) is also loaded once per session, and only
when a test asks for the ``generator`` fixture; those tests are marked ``slow``.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

# Before any test module imports the server: the module-level app then registers POST /api/generate and
# POST /api/step_trace, which the generator tests call. Production leaves the flag off; test_local_generator_flag.py
# builds apps with it off through server.create_app().
os.environ["LLMDEMO_LOCAL_GENERATOR"] = "1"

BACKEND = Path(__file__).resolve().parents[1]
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))


@pytest.fixture(scope="session")
def encoder():
    # get_encoder() is lru-cached, so build_trace's defaults and the server share this instance.
    from llmdemo.encoder import get_encoder
    return get_encoder()


@pytest.fixture(scope="session")
def bank(encoder):
    from llmdemo.trace import get_bank
    return get_bank()


@pytest.fixture(scope="session")
def generator():
    # Imported here so collecting the fast tests never touches the generator. get_local_generator()
    # is lru-cached, so the server's /api/generate reuses this instance instead of loading a second copy.
    from llmdemo.generate import get_local_generator
    return get_local_generator()
