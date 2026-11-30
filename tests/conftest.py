import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pytest
from src.data_generator import generate_synthetic_data


@pytest.fixture(scope="session")
def synth():
    return generate_synthetic_data()
