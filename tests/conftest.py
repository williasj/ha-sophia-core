# -*- coding: utf-8 -*-
"""Test root setup.

pytest-homeassistant-custom-component ships its own custom_components package
under testing_config, which shadows this repo's folder. Add this repo's
custom_components to that package's search path so HA finds sophia_core.
"""
from pathlib import Path

import pytest

REPO_COMPONENTS = str(Path(__file__).absolute().parents[1] / "custom_components")


@pytest.fixture(autouse=True)
def _repo_custom_components():
    import custom_components
    paths = custom_components.__path__
    if REPO_COMPONENTS not in list(paths):
        if isinstance(paths, list):
            paths.insert(0, REPO_COMPONENTS)
        else:
            paths.append(REPO_COMPONENTS)
    yield
