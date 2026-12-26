"""Legacy shortcut to the strict parser and evidence regressions."""

if __name__ == "__main__":
    import pytest

    raise SystemExit(
        pytest.main(["-q", "tests/agent/test_contracts.py", "tests/agent/test_finalize.py"])
    )
