import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dev"))


@pytest.fixture(scope="session")
def rot():
    import build_local

    return build_local.load_kernel()
