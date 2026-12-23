"""The paper's tables rebuild from the shipped records: spot checks against the paper."""
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture(scope="module")
def tables():
    if not os.path.isdir(os.path.join(ROOT, "records")):
        pytest.skip("no records/ folder")
    out = subprocess.run([sys.executable, "utilities/rebuild_tables.py"], cwd=ROOT,
                         capture_output=True, text=True, check=True)
    return out.stdout


@pytest.mark.parametrize("line", [
    # Table 1: our agent, Gmsh quasi-structured and the 2024 agent on the 96; ours on the 64
    "| Ours | 96 | 95.7 | 0 | 90.3 | 16 | 1.0 | | |",
    "| Gmsh quasi-structured | 96 | 96 | 7.5 | 2 | 51 | 3.3 | 67% | 100% |",
    "| Narayanan et al. (2024) | 96 | 23 | 2 | 12 | 35 | 2.2 | 98% | 98% |",
    "| Ours | 63.8 | 61.5 | 0.5 | 31.2 | 79 | 1.0 | | |",
    "| and default move budget | 58.2 | 41 | 0 | 34 | 59 | | | |",
    # the ablation table, at par with the paper's q >= 0.1 certificate
    "| 96 | PPO | 73.5 | 10.2 | 4 | 6.2 |",
    "| 64 | clone + PPO | 51.5 | 14 | 2 | 15 |",
    # Table 2: the curved-trained agent and the released agent on curved domains
    "| nomask-sum | 96 | 2 | 33 | 48 | 1.0 | | 95 | 93 | | |",
    "| released | 93 | 4 | 18 | 55 | 1.1 | | 81 | 80 | | |",
    # selection rule and block counts
    "| regularity-first | with curved training | 3 | 96 | 94 |",
    "| Ours | 12 | 14 | 1.00 | 0.56 |  |",
])
def test_table_line(tables, line):
    assert line in tables
