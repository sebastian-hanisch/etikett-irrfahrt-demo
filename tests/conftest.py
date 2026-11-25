"""Gemeinsame Fixtures: die Handnetze, an denen jede Einheit von Hand geprüft wird (DEMO-PLAYBOOK §1b)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import etk_netze as N  # noqa: E402


@pytest.fixture
def eine_tuer():
    return N.hand_netz(N.EINE_TUER)


@pytest.fixture
def drei_tueren():
    return N.hand_netz(N.DREI_TUEREN)
