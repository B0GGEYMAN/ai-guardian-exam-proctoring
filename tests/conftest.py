import numpy as np
import pytest

from ai_guardian.synthetic import synthetic_dataset


@pytest.fixture(scope="session")
def small_dataset():
    return synthetic_dataset(16, steps=80, seed=7)


@pytest.fixture
def rng():
    return np.random.default_rng(0)
