"""run.py build --no-gate-tests: a bisect of old commits skips the unit-test gate; a release build keeps it.
run: python3 -m pytest fork/tests/test_build_no_gate_tests.py   (no GPU; imports run.py)"""
import importlib.util, os

RUN_PY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "run.py")
_spec = importlib.util.spec_from_file_location("run_mod", RUN_PY)
run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run)

G = ["test-pool-fork", "test-rampool-fork"]

def test_default_runs_gate():
    assert run.gate_tests_to_run(G, False, False) == G

def test_no_gate_skips():
    assert run.gate_tests_to_run(G, True, False) == []

def test_release_ignores_switch():
    assert run.gate_tests_to_run(G, True, True) == G
    assert run.gate_tests_to_run(G, False, True) == G
