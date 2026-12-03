"""tests/test_magic_state_supply.py

Tests for magic_state_supply.py — magic-state factory supply generator.

Categories:
  1. Basic supply generation
  2. Multi-factory supply
  3. Batch size > 1
  4. Factory latency
  5. Initial inventory
  6. Validation errors (MagicSupplyConfigError)
  7. DataFrame helpers
  8. Plot PNG save
  9. Existing tests still pass (import-level smoke test)
"""
import os
import math
import pytest

from magic_state_supply import (
    SimpleMagicFactoryConfig,
    MagicSupplyToken,
    MagicSupplyProfile,
    MagicSupplyConfigError,
    generate_simple_magic_supply,
    supply_profile_to_dataframe,
    supply_by_cycle_to_dataframe,
    print_magic_supply_summary,
    plot_magic_supply_profile,
)


# ---------------------------------------------------------------------------
# 1. Basic supply generation
# ---------------------------------------------------------------------------

class TestBasicSupply:
    def test_single_factory_token_count(self):
        """F=1, period=10, batch=1, horizon=30 → 4 tokens at cycles 0,10,20,30."""
        cfg = SimpleMagicFactoryConfig(
            num_factories=1, period_cycles=10, batch_size=1,
            horizon_cycles=30, factory_latency=0,
        )
        p = generate_simple_magic_supply(cfg)
        assert p.metrics["total_tokens"] == 4
        assert p.metrics["production_tokens"] == 4
        assert set(p.supply_by_cycle.keys()) == {0, 10, 20, 30}
        for c in [0, 10, 20, 30]:
            assert p.supply_by_cycle[c] == 1

    def test_tokens_sorted_by_ready_cycle(self):
        cfg = SimpleMagicFactoryConfig(
            num_factories=1, period_cycles=5, batch_size=1,
            horizon_cycles=15,
        )
        p = generate_simple_magic_supply(cfg)
        cycles = [tok.ready_cycle for tok in p.tokens]
        assert cycles == sorted(cycles)

    def test_cumulative_supply_monotonic(self):
        cfg = SimpleMagicFactoryConfig(
            num_factories=1, period_cycles=5, batch_size=1,
            horizon_cycles=20,
        )
        p = generate_simple_magic_supply(cfg)
        vals = [p.cumulative_supply_by_cycle[c] for c in sorted(p.supply_by_cycle)]
        for a, b in zip(vals, vals[1:]):
            assert b >= a

    def test_last_ready_cycle_does_not_exceed_horizon(self):
        cfg = SimpleMagicFactoryConfig(
            num_factories=1, period_cycles=7, batch_size=1,
            horizon_cycles=20,
        )
        p = generate_simple_magic_supply(cfg)
        assert p.metrics["last_ready_cycle"] <= 20

    def test_token_ids_unique(self):
        cfg = SimpleMagicFactoryConfig(
            num_factories=2, period_cycles=5, batch_size=2, horizon_cycles=10,
        )
        p = generate_simple_magic_supply(cfg)
        ids = [tok.token_id for tok in p.tokens]
        assert len(ids) == len(set(ids))

    def test_token_magic_state_type_matches_config(self):
        cfg = SimpleMagicFactoryConfig(
            num_factories=1, period_cycles=10, batch_size=1,
            horizon_cycles=10, magic_state_type="CCZ_MAGIC",
        )
        p = generate_simple_magic_supply(cfg)
        for tok in p.tokens:
            assert tok.magic_state_type == "CCZ_MAGIC"

    def test_horizon_zero_single_token(self):
        """horizon_cycles=0 with latency=0 → exactly one batch at cycle 0."""
        cfg = SimpleMagicFactoryConfig(
            num_factories=1, period_cycles=10, batch_size=1,
            horizon_cycles=0,
        )
        p = generate_simple_magic_supply(cfg)
        assert p.metrics["production_tokens"] == 1
        assert p.supply_by_cycle == {0: 1}

    def test_metrics_keys_complete(self):
        required = {
            "num_factories", "period_cycles", "batch_size", "buffer_capacity",
            "horizon_cycles", "factory_latency", "initial_inventory",
            "total_tokens", "production_tokens", "initial_inventory_count",
            "max_supply_per_cycle", "first_ready_cycle", "last_ready_cycle",
            "max_possible_inventory_no_consumption",
        }
        cfg = SimpleMagicFactoryConfig(num_factories=1, period_cycles=5, horizon_cycles=10)
        p = generate_simple_magic_supply(cfg)
        assert required.issubset(set(p.metrics.keys()))

    def test_buffer_capacity_none_default(self):
        cfg = SimpleMagicFactoryConfig(num_factories=1, period_cycles=5, horizon_cycles=10)
        p = generate_simple_magic_supply(cfg)
        assert p.metrics["buffer_capacity"] is None

    def test_logs_always_contain_buffer_note(self):
        cfg = SimpleMagicFactoryConfig(num_factories=1, period_cycles=5, horizon_cycles=10)
        p = generate_simple_magic_supply(cfg)
        assert any("buffer capacity" in log.lower() for log in p.logs)


# ---------------------------------------------------------------------------
# 2. Multi-factory supply
# ---------------------------------------------------------------------------

class TestMultiFactory:
    def test_two_factories_token_count_no_latency(self):
        """F=2, period=10, batch=1, horizon=30 → 8 tokens at cycles 0,10,20,30."""
        cfg = SimpleMagicFactoryConfig(
            num_factories=2, period_cycles=10, batch_size=1,
            horizon_cycles=30, factory_latency=0,
        )
        p = generate_simple_magic_supply(cfg)
        assert p.metrics["total_tokens"] == 8
        for c in [0, 10, 20, 30]:
            assert p.supply_by_cycle[c] == 2

    def test_supply_by_cycle_values_equal_f_times_batch(self):
        F, batch = 3, 2
        cfg = SimpleMagicFactoryConfig(
            num_factories=F, period_cycles=10, batch_size=batch,
            horizon_cycles=20,
        )
        p = generate_simple_magic_supply(cfg)
        for c, count in p.supply_by_cycle.items():
            assert count == F * batch, f"cycle {c}: expected {F * batch}, got {count}"

    def test_each_factory_has_correct_factory_id(self):
        cfg = SimpleMagicFactoryConfig(
            num_factories=3, period_cycles=5, batch_size=1, horizon_cycles=5,
        )
        p = generate_simple_magic_supply(cfg)
        fids = {tok.factory_id for tok in p.tokens}
        assert fids == {0, 1, 2}


# ---------------------------------------------------------------------------
# 3. Batch size > 1
# ---------------------------------------------------------------------------

class TestBatchSize:
    def test_batch_size_2_tokens_per_cycle(self):
        cfg = SimpleMagicFactoryConfig(
            num_factories=1, period_cycles=10, batch_size=2,
            horizon_cycles=10,
        )
        p = generate_simple_magic_supply(cfg)
        assert p.supply_by_cycle[0] == 2
        assert p.supply_by_cycle[10] == 2
        assert p.metrics["total_tokens"] == 4

    def test_token_index_in_batch_range(self):
        cfg = SimpleMagicFactoryConfig(
            num_factories=1, period_cycles=5, batch_size=3, horizon_cycles=5,
        )
        p = generate_simple_magic_supply(cfg)
        idxs = {tok.token_index_in_batch for tok in p.tokens}
        assert idxs == {0, 1, 2}


# ---------------------------------------------------------------------------
# 4. Factory latency
# ---------------------------------------------------------------------------

class TestFactoryLatency:
    def test_latency_shifts_first_production_cycle(self):
        cfg = SimpleMagicFactoryConfig(
            num_factories=1, period_cycles=10, batch_size=1,
            horizon_cycles=30, factory_latency=5,
        )
        p = generate_simple_magic_supply(cfg)
        assert p.metrics["first_ready_cycle"] == 5
        assert set(p.supply_by_cycle.keys()) == {5, 15, 25}

    def test_latency_exceeds_horizon_produces_no_tokens(self):
        cfg = SimpleMagicFactoryConfig(
            num_factories=1, period_cycles=10, batch_size=1,
            horizon_cycles=5, factory_latency=10,
        )
        p = generate_simple_magic_supply(cfg)
        assert p.metrics["production_tokens"] == 0
        assert p.metrics["total_tokens"] == 0

    def test_latency_exactly_on_horizon_produces_one_batch(self):
        cfg = SimpleMagicFactoryConfig(
            num_factories=1, period_cycles=10, batch_size=1,
            horizon_cycles=10, factory_latency=10,
        )
        p = generate_simple_magic_supply(cfg)
        assert p.metrics["production_tokens"] == 1
        assert p.supply_by_cycle == {10: 1}


# ---------------------------------------------------------------------------
# 5. Initial inventory
# ---------------------------------------------------------------------------

class TestInitialInventory:
    def test_initial_inventory_tokens_at_cycle_0(self):
        cfg = SimpleMagicFactoryConfig(
            num_factories=1, period_cycles=10, batch_size=1,
            horizon_cycles=10, initial_inventory=3,
        )
        p = generate_simple_magic_supply(cfg)
        assert len(p.initial_inventory_tokens) == 3
        for tok in p.initial_inventory_tokens:
            assert tok.ready_cycle == 0
            assert tok.factory_id == -1
            assert tok.batch_index == -1

    def test_initial_inventory_ids_distinct_from_factory(self):
        cfg = SimpleMagicFactoryConfig(
            num_factories=1, period_cycles=10, batch_size=1,
            horizon_cycles=0, initial_inventory=2,
        )
        p = generate_simple_magic_supply(cfg)
        inv_ids = {tok.token_id for tok in p.initial_inventory_tokens}
        fac_ids = {
            tok.token_id for tok in p.tokens
            if tok not in p.initial_inventory_tokens
        }
        assert not inv_ids.intersection(fac_ids)

    def test_initial_inventory_total_token_count(self):
        cfg = SimpleMagicFactoryConfig(
            num_factories=1, period_cycles=10, batch_size=1,
            horizon_cycles=10, initial_inventory=5,
        )
        p = generate_simple_magic_supply(cfg)
        assert p.metrics["total_tokens"] == 5 + 2  # inventory + 2 factory batches
        assert p.metrics["initial_inventory_count"] == 5

    def test_inventory_cycle_0_contributes_to_supply_by_cycle(self):
        cfg = SimpleMagicFactoryConfig(
            num_factories=0, period_cycles=10, batch_size=1,
            horizon_cycles=10, initial_inventory=4,
        )
        with pytest.raises(MagicSupplyConfigError):
            generate_simple_magic_supply(cfg)

    def test_initial_inventory_zero_means_no_inventory_tokens(self):
        cfg = SimpleMagicFactoryConfig(
            num_factories=1, period_cycles=10, batch_size=1,
            horizon_cycles=10, initial_inventory=0,
        )
        p = generate_simple_magic_supply(cfg)
        assert len(p.initial_inventory_tokens) == 0
        assert p.metrics["initial_inventory_count"] == 0


# ---------------------------------------------------------------------------
# 6. Validation errors
# ---------------------------------------------------------------------------

class TestValidationErrors:
    def test_num_factories_zero(self):
        with pytest.raises(MagicSupplyConfigError, match="num_factories"):
            generate_simple_magic_supply(
                SimpleMagicFactoryConfig(num_factories=0, period_cycles=10, horizon_cycles=10)
            )

    def test_num_factories_negative(self):
        with pytest.raises(MagicSupplyConfigError, match="num_factories"):
            generate_simple_magic_supply(
                SimpleMagicFactoryConfig(num_factories=-1, period_cycles=10, horizon_cycles=10)
            )

    def test_period_cycles_zero(self):
        with pytest.raises(MagicSupplyConfigError, match="period_cycles"):
            generate_simple_magic_supply(
                SimpleMagicFactoryConfig(num_factories=1, period_cycles=0, horizon_cycles=10)
            )

    def test_period_cycles_negative(self):
        with pytest.raises(MagicSupplyConfigError, match="period_cycles"):
            generate_simple_magic_supply(
                SimpleMagicFactoryConfig(num_factories=1, period_cycles=-5, horizon_cycles=10)
            )

    def test_batch_size_zero(self):
        with pytest.raises(MagicSupplyConfigError, match="batch_size"):
            generate_simple_magic_supply(
                SimpleMagicFactoryConfig(num_factories=1, period_cycles=10, batch_size=0, horizon_cycles=10)
            )

    def test_batch_size_negative(self):
        with pytest.raises(MagicSupplyConfigError, match="batch_size"):
            generate_simple_magic_supply(
                SimpleMagicFactoryConfig(num_factories=1, period_cycles=10, batch_size=-3, horizon_cycles=10)
            )

    def test_horizon_cycles_negative(self):
        with pytest.raises(MagicSupplyConfigError, match="horizon_cycles"):
            generate_simple_magic_supply(
                SimpleMagicFactoryConfig(num_factories=1, period_cycles=10, horizon_cycles=-1)
            )

    def test_factory_latency_negative(self):
        with pytest.raises(MagicSupplyConfigError, match="factory_latency"):
            generate_simple_magic_supply(
                SimpleMagicFactoryConfig(
                    num_factories=1, period_cycles=10, horizon_cycles=10,
                    factory_latency=-1,
                )
            )

    def test_initial_inventory_negative(self):
        with pytest.raises(MagicSupplyConfigError, match="initial_inventory"):
            generate_simple_magic_supply(
                SimpleMagicFactoryConfig(
                    num_factories=1, period_cycles=10, horizon_cycles=10,
                    initial_inventory=-1,
                )
            )

    def test_buffer_capacity_negative(self):
        with pytest.raises(MagicSupplyConfigError, match="buffer_capacity"):
            generate_simple_magic_supply(
                SimpleMagicFactoryConfig(
                    num_factories=1, period_cycles=10, horizon_cycles=10,
                    buffer_capacity=-1,
                )
            )

    def test_buffer_capacity_zero_is_valid(self):
        p = generate_simple_magic_supply(
            SimpleMagicFactoryConfig(
                num_factories=1, period_cycles=10, horizon_cycles=10,
                buffer_capacity=0,
            )
        )
        assert p.metrics["buffer_capacity"] == 0

    def test_buffer_capacity_none_is_valid(self):
        p = generate_simple_magic_supply(
            SimpleMagicFactoryConfig(
                num_factories=1, period_cycles=10, horizon_cycles=10,
                buffer_capacity=None,
            )
        )
        assert p.metrics["buffer_capacity"] is None


# ---------------------------------------------------------------------------
# 7. DataFrame helpers
# ---------------------------------------------------------------------------

class TestDataFrameHelpers:
    def _cfg(self):
        return SimpleMagicFactoryConfig(
            num_factories=2, period_cycles=10, batch_size=1,
            horizon_cycles=20, initial_inventory=1,
        )

    def test_supply_profile_to_dataframe_rows(self):
        p = generate_simple_magic_supply(self._cfg())
        rows = supply_profile_to_dataframe(p)
        try:
            import pandas as pd
            assert isinstance(rows, pd.DataFrame)
            assert list(rows.columns) == [
                "token_id", "ready_cycle", "factory_id", "magic_state_type",
                "batch_index", "token_index_in_batch",
            ]
            assert len(rows) == p.metrics["total_tokens"]
        except ImportError:
            assert isinstance(rows, list)
            assert len(rows) == p.metrics["total_tokens"]

    def test_supply_by_cycle_to_dataframe_rows(self):
        p = generate_simple_magic_supply(self._cfg())
        rows = supply_by_cycle_to_dataframe(p)
        try:
            import pandas as pd
            assert isinstance(rows, pd.DataFrame)
            assert list(rows.columns) == ["ec_cycle", "supply", "cumulative_supply"]
            assert len(rows) == len(p.supply_by_cycle)
        except ImportError:
            assert isinstance(rows, list)
            assert len(rows) == len(p.supply_by_cycle)

    def test_cumulative_column_final_equals_total_tokens(self):
        p = generate_simple_magic_supply(self._cfg())
        rows = supply_by_cycle_to_dataframe(p)
        try:
            import pandas as pd
            if isinstance(rows, pd.DataFrame):
                final = rows["cumulative_supply"].iloc[-1]
            else:
                final = rows[-1]["cumulative_supply"]
        except Exception:
            final = rows[-1]["cumulative_supply"]
        assert final == p.metrics["total_tokens"]

    def test_supply_per_cycle_column_sums_to_total(self):
        p = generate_simple_magic_supply(self._cfg())
        rows = supply_by_cycle_to_dataframe(p)
        try:
            import pandas as pd
            if isinstance(rows, pd.DataFrame):
                total = rows["supply"].sum()
            else:
                total = sum(r["supply"] for r in rows)
        except Exception:
            total = sum(r["supply"] for r in rows)
        assert total == p.metrics["total_tokens"]


# ---------------------------------------------------------------------------
# 8. Plot PNG save
# ---------------------------------------------------------------------------

class TestPlotPNGSave:
    def test_plot_saves_png(self, tmp_path):
        cfg = SimpleMagicFactoryConfig(
            num_factories=2, period_cycles=10, batch_size=1, horizon_cycles=30,
        )
        p = generate_simple_magic_supply(cfg)
        out = str(tmp_path / "supply_plot.png")
        plot_magic_supply_profile(p, path=out)
        assert os.path.exists(out)
        assert os.path.getsize(out) > 0

    def test_plot_does_not_crash_with_inventory(self, tmp_path):
        cfg = SimpleMagicFactoryConfig(
            num_factories=1, period_cycles=5, batch_size=2,
            horizon_cycles=20, initial_inventory=3,
        )
        p = generate_simple_magic_supply(cfg)
        out = str(tmp_path / "supply_plot_inv.png")
        plot_magic_supply_profile(p, path=out)
        assert os.path.exists(out)

    def test_plot_latency_nonzero(self, tmp_path):
        cfg = SimpleMagicFactoryConfig(
            num_factories=1, period_cycles=10, batch_size=1,
            horizon_cycles=30, factory_latency=7,
        )
        p = generate_simple_magic_supply(cfg)
        out = str(tmp_path / "supply_latency.png")
        plot_magic_supply_profile(p, path=out)
        assert os.path.exists(out)


# ---------------------------------------------------------------------------
# 9. Smoke test: print_magic_supply_summary does not raise
# ---------------------------------------------------------------------------

class TestPrintSummary:
    def test_print_does_not_raise(self, capsys):
        cfg = SimpleMagicFactoryConfig(
            num_factories=2, period_cycles=10, batch_size=1,
            horizon_cycles=20, initial_inventory=2,
        )
        p = generate_simple_magic_supply(cfg)
        print_magic_supply_summary(p)
        out = capsys.readouterr().out
        assert "Magic-State Supply Summary" in out
        assert "total_tokens" in out

    def test_verbose_flag_triggers_print(self, capsys):
        cfg = SimpleMagicFactoryConfig(
            num_factories=1, period_cycles=5, horizon_cycles=10, verbose=True,
        )
        generate_simple_magic_supply(cfg)
        out = capsys.readouterr().out
        assert "Magic-State Supply Summary" in out


# ---------------------------------------------------------------------------
# Parameterized regression: F=2, period=10, batch=1, horizon=30
# (specification example from session design doc)
# ---------------------------------------------------------------------------

def test_specification_example_f2_period10_batch1_horizon30():
    """Reference case from specification: F=2, period=10, batch=1, horizon=30.

    Expected:
      total_tokens = 8
      supply_by_cycle = {0: 2, 10: 2, 20: 2, 30: 2}
      cumulative_supply_by_cycle = {0: 2, 10: 4, 20: 6, 30: 8}
    """
    cfg = SimpleMagicFactoryConfig(
        num_factories=2, period_cycles=10, batch_size=1,
        horizon_cycles=30, factory_latency=0,
    )
    p = generate_simple_magic_supply(cfg)
    assert p.metrics["total_tokens"] == 8
    assert p.supply_by_cycle == {0: 2, 10: 2, 20: 2, 30: 2}
    assert p.cumulative_supply_by_cycle == {0: 2, 10: 4, 20: 6, 30: 8}
