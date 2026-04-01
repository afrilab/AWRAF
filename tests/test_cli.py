"""
tests/test_cli.py
-----------------
Unit tests for the AWRAF command-line interface.
"""

import sys
import pytest

from awraf.cli import parse_scenarios, parse_algorithms
from awraf.enums import ScenarioType, AlgorithmType


class TestParseScenarios:
    def test_single_valid_scenario(self):
        result = parse_scenarios("SMART_HEALTHCARE:50:10")
        assert result == [(ScenarioType.SMART_HEALTHCARE, 50, 10)]

    def test_multiple_valid_scenarios(self):
        result = parse_scenarios("SMART_HEALTHCARE:50:10,BASELINE_IOT:40:8")
        assert len(result) == 2
        assert result[0] == (ScenarioType.SMART_HEALTHCARE, 50, 10)
        assert result[1] == (ScenarioType.BASELINE_IOT, 40, 8)

    def test_invalid_format_exits(self):
        with pytest.raises(SystemExit):
            parse_scenarios("SMART_HEALTHCARE:50")  # missing servers

    def test_unknown_scenario_name_exits(self):
        with pytest.raises(SystemExit):
            parse_scenarios("UNKNOWN_SCENARIO:50:10")

    def test_non_integer_device_count_exits(self):
        with pytest.raises(SystemExit):
            parse_scenarios("SMART_HEALTHCARE:fifty:10")


class TestParseAlgorithms:
    def test_single_algorithm(self):
        result = parse_algorithms("AWRAF_DYNAMIC")
        assert result == [AlgorithmType.AWRAF_DYNAMIC]

    def test_multiple_algorithms(self):
        result = parse_algorithms("AWRAF_DYNAMIC,GREEDY,RL_BASED")
        assert AlgorithmType.AWRAF_DYNAMIC in result
        assert AlgorithmType.GREEDY in result
        assert AlgorithmType.RL_BASED in result

    def test_invalid_algorithm_exits(self):
        with pytest.raises(SystemExit):
            parse_algorithms("INVALID_ALGO")

    def test_case_insensitive_succeeds(self):
        """CLI parser normalises to uppercase."""
        result = parse_algorithms("awraf_dynamic")
        assert result == [AlgorithmType.AWRAF_DYNAMIC]


class TestMainDemo:
    def test_demo_runs_without_error(self, monkeypatch):
        """
        Run the CLI demo end-to-end with mocked plotting.
        No assertion on output — just verifies it does not raise.
        """
        import matplotlib.pyplot as plt
        monkeypatch.setattr(plt, "show", lambda: None)

        # Patch sys.argv to simulate `awraf-sim --demo`
        monkeypatch.setattr(sys, "argv", ["awraf-sim", "--demo"])

        from awraf.cli import main
        # main() calls sys.exit(0) on success — that's fine
        try:
            main()
        except SystemExit as e:
            assert e.code in (None, 0), f"CLI exited with code {e.code}"
