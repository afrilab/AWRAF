"""
tests/test_utils.py
-------------------
Unit tests for run_statistical_analysis, analyze_and_plot, print_summary_table.
"""

import pytest
import pandas as pd
import numpy as np

from awraf.enums import ScenarioType, AlgorithmType
from awraf.utils import run_statistical_analysis, analyze_and_plot, print_summary_table


MINI_SCENARIOS = [(ScenarioType.BASELINE_IOT, 5, 2)]
MINI_ALGORITHMS = [AlgorithmType.AWRAF_DYNAMIC, AlgorithmType.GREEDY]


class TestRunStatisticalAnalysis:
    def test_returns_dataframe(self):
        df = run_statistical_analysis(MINI_SCENARIOS, MINI_ALGORITHMS, num_trials=2, seed=0)
        assert isinstance(df, pd.DataFrame)

    def test_row_count(self):
        """rows == num_trials × num_scenarios × num_algorithms"""
        df = run_statistical_analysis(MINI_SCENARIOS, MINI_ALGORITHMS, num_trials=3, seed=0)
        expected = 3 * len(MINI_SCENARIOS) * len(MINI_ALGORITHMS)
        assert len(df) == expected

    def test_required_columns(self):
        df = run_statistical_analysis(MINI_SCENARIOS, MINI_ALGORITHMS, num_trials=2, seed=0)
        for col in ["Trial", "Scenario", "Algorithm", "Device_Utility",
                    "Allocation_Success", "Jains_Fairness", "Energy_Efficiency"]:
            assert col in df.columns

    def test_utility_is_numeric(self):
        df = run_statistical_analysis(MINI_SCENARIOS, MINI_ALGORITHMS, num_trials=2, seed=0)
        assert df["Device_Utility"].dtype == float

    def test_success_rate_in_valid_range(self):
        df = run_statistical_analysis(MINI_SCENARIOS, MINI_ALGORITHMS, num_trials=2, seed=0)
        assert df["Allocation_Success"].between(0.0, 1.0).all()

    def test_jains_fairness_in_range(self):
        df = run_statistical_analysis(MINI_SCENARIOS, MINI_ALGORITHMS, num_trials=2, seed=0)
        assert df["Jains_Fairness"].between(0.0, 1.0).all()

    def test_energy_efficiency_non_negative(self):
        df = run_statistical_analysis(MINI_SCENARIOS, MINI_ALGORITHMS, num_trials=2, seed=0)
        assert (df["Energy_Efficiency"] >= 0.0).all()

    def test_zero_trials_raises(self):
        with pytest.raises(ValueError, match="num_trials"):
            run_statistical_analysis(MINI_SCENARIOS, MINI_ALGORITHMS, num_trials=0)

    def test_reproducible_with_same_seed(self):
        df1 = run_statistical_analysis(MINI_SCENARIOS, MINI_ALGORITHMS, num_trials=2, seed=99)
        df2 = run_statistical_analysis(MINI_SCENARIOS, MINI_ALGORITHMS, num_trials=2, seed=99)
        pd.testing.assert_frame_equal(df1.reset_index(drop=True), df2.reset_index(drop=True))


class TestAnalyzeAndPlot:
    @pytest.fixture
    def small_df(self):
        return run_statistical_analysis(MINI_SCENARIOS, MINI_ALGORITHMS, num_trials=2, seed=0)

    def test_returns_dataframe(self, small_df):
        result = analyze_and_plot(small_df, MINI_SCENARIOS, seed=0)
        assert isinstance(result, pd.DataFrame)

    def test_aggregated_columns(self, small_df):
        agg = analyze_and_plot(small_df, MINI_SCENARIOS, seed=0)
        for col in ["Scenario", "Algorithm", "Mean_Utility", "CI_Utility", "Mean_Load"]:
            assert col in agg.columns

    def test_row_count_is_scenarios_times_algorithms(self, small_df):
        agg = analyze_and_plot(small_df, MINI_SCENARIOS, seed=0)
        expected = len(MINI_SCENARIOS) * len(MINI_ALGORITHMS)
        assert len(agg) == expected


class TestPrintSummaryTable:
    def test_no_crash(self, capsys):
        df = run_statistical_analysis(MINI_SCENARIOS, MINI_ALGORITHMS, num_trials=2, seed=0)
        agg = analyze_and_plot(df, MINI_SCENARIOS, seed=0)
        print_summary_table(agg, df)   # must not raise
        captured = capsys.readouterr()
        assert "AWRAF" in captured.out
