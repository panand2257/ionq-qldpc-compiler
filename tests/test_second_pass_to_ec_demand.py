"""Tests for ec_demand_pass — PPR-to-EC-Demand Conversion Pass (sequential)."""
from __future__ import annotations

import math
import pathlib
import tempfile
from math import pi

import pytest

import first_pass_ppr as fp
import second_pass_commutation as sp
import third_pass_parallel_layers as tp
import ec_demand_pass as ec


def setup_module():
    import matplotlib
    matplotlib.use("Agg")
    assert fp.load_qiskit_support() is not None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def ppr(pauli: str, angle: float = pi / 4, source: str = "t", idx: int = 0) -> fp.PPR:
    return fp.PPR(pauli, angle, source, idx)


def layer(index: int, *pprs: fp.PPR) -> tp.PPRLayer:
    return tp.PPRLayer(index=index, operations=tuple(pprs))


T_LIKE_ANGLE = pi / 4
CLIFFORD_ANGLE = pi / 2
PAULI_ANGLE = pi


# ---------------------------------------------------------------------------
# Test 1: Config validation
# ---------------------------------------------------------------------------

class TestConfigValidation:
    def test_valid_default_config_does_not_raise(self):
        ec.PPRToECDemandConfig().validate()

    def test_zero_code_distance_raises(self):
        with pytest.raises(ValueError, match="code_distance"):
            ec.PPRToECDemandConfig(code_distance=0).validate()

    def test_negative_code_distance_raises(self):
        with pytest.raises(ValueError, match="code_distance"):
            ec.PPRToECDemandConfig(code_distance=-1).validate()

    def test_negative_injection_cycles_raises(self):
        with pytest.raises(ValueError, match="injection_cycles"):
            ec.PPRToECDemandConfig(injection_cycles=-1).validate()

    def test_negative_feedforward_cycles_raises(self):
        with pytest.raises(ValueError, match="feedforward_cycles"):
            ec.PPRToECDemandConfig(feedforward_cycles=-2).validate()

    def test_negative_ppm_d_factor_raises(self):
        with pytest.raises(ValueError, match="ppm_d_factor"):
            ec.PPRToECDemandConfig(ppm_d_factor=-1).validate()

    def test_zero_injection_cycles_is_valid(self):
        ec.PPRToECDemandConfig(injection_cycles=0).validate()

    def test_large_code_distance_is_valid(self):
        ec.PPRToECDemandConfig(code_distance=101).validate()


# ---------------------------------------------------------------------------
# Test 2: Duration formula
# ---------------------------------------------------------------------------

class TestDurationFormula:
    def test_default_config_d7(self):
        """duration = code_distance + injection_cycles = 7 + 1 = 8."""
        p = ppr("Z", T_LIKE_ANGLE)
        config = ec.PPRToECDemandConfig(code_distance=7, injection_cycles=1)
        result = ec.compute_nonclifford_ppr_duration_cycles(p, config)
        assert result["duration_cycles"] == 8
        assert result["ppm_cycles"] == 7
        assert result["injection_cycles"] == 1
        assert result["feedforward_cycles"] == 0
        assert result["correction_cycles"] == 0

    def test_d5_injection1(self):
        p = ppr("Z", T_LIKE_ANGLE)
        config = ec.PPRToECDemandConfig(code_distance=5, injection_cycles=1)
        result = ec.compute_nonclifford_ppr_duration_cycles(p, config)
        assert result["duration_cycles"] == 6

    def test_feedforward_and_correction_added(self):
        p = ppr("Z", T_LIKE_ANGLE)
        config = ec.PPRToECDemandConfig(
            code_distance=7, injection_cycles=1,
            feedforward_cycles=2, correction_cycles=3,
        )
        result = ec.compute_nonclifford_ppr_duration_cycles(p, config)
        assert result["duration_cycles"] == 7 + 1 + 2 + 3

    def test_ppm_constant_added(self):
        p = ppr("Z", T_LIKE_ANGLE)
        config = ec.PPRToECDemandConfig(
            code_distance=7, ppm_constant_cycles=5, injection_cycles=1,
        )
        result = ec.compute_nonclifford_ppr_duration_cycles(p, config)
        assert result["ppm_cycles"] == 7 + 5
        assert result["duration_cycles"] == 12 + 1

    def test_y_overhead_fires_on_even_y(self):
        p = ppr("YY", T_LIKE_ANGLE)
        config = ec.PPRToECDemandConfig(
            code_distance=7, injection_cycles=1,
            enable_y_basis_overhead=True, even_y_overhead_cycles=4,
        )
        result = ec.compute_nonclifford_ppr_duration_cycles(p, config)
        assert result["duration_cycles"] == 8 + 4

    def test_y_overhead_does_not_fire_on_odd_y(self):
        p = ppr("YII", T_LIKE_ANGLE)
        config = ec.PPRToECDemandConfig(
            code_distance=7, injection_cycles=1,
            enable_y_basis_overhead=True, even_y_overhead_cycles=4,
        )
        result = ec.compute_nonclifford_ppr_duration_cycles(p, config)
        assert result["duration_cycles"] == 8

    def test_weight_penalty(self):
        p = ppr("XYZ", T_LIKE_ANGLE)  # weight=3
        config = ec.PPRToECDemandConfig(
            code_distance=7, injection_cycles=1,
            enable_weight_penalty=True, weight_penalty_per_qubit=2,
        )
        result = ec.compute_nonclifford_ppr_duration_cycles(p, config)
        assert result["duration_cycles"] == 8 + 2 * 3


# ---------------------------------------------------------------------------
# Test 3: Non-Clifford detection
# ---------------------------------------------------------------------------

class TestNonCliffordDetection:
    def test_t_gate_angle_creates_demand(self):
        t = ppr("Z", T_LIKE_ANGLE)
        program = ec.convert_second_pass_to_ec_demands([t])
        assert len(program.demands) == 1
        assert program.demands[0].sequence_position == 0

    def test_tdg_gate_angle_creates_demand(self):
        tdg = ppr("Z", -T_LIKE_ANGLE)
        program = ec.convert_second_pass_to_ec_demands([tdg])
        assert len(program.demands) == 1

    def test_clifford_s_gate_does_not_create_demand(self):
        s = ppr("Z", CLIFFORD_ANGLE)
        program = ec.convert_second_pass_to_ec_demands([s])
        assert len(program.demands) == 0

    def test_pauli_rotation_does_not_create_demand(self):
        pauli_r = ppr("X", PAULI_ANGLE)
        program = ec.convert_second_pass_to_ec_demands([pauli_r])
        assert len(program.demands) == 0

    def test_mixed_sequence_only_t_like_becomes_demand(self):
        t = ppr("ZI", T_LIKE_ANGLE)
        s = ppr("IX", CLIFFORD_ANGLE)
        program = ec.convert_second_pass_to_ec_demands([t, s])
        assert len(program.demands) == 1
        assert program.demands[0].pauli_word == "ZI"

    def test_shim_accepts_layers(self):
        t = ppr("Z", T_LIKE_ANGLE)
        layers = [layer(0, t)]
        program = ec.convert_second_pass_layers_to_ec_demands(layers)
        assert len(program.demands) == 1


# ---------------------------------------------------------------------------
# Test 4: Magic state type
# ---------------------------------------------------------------------------

class TestMagicStateType:
    def test_generic_mode_returns_t_magic(self):
        p = ppr("Z", T_LIKE_ANGLE)
        config = ec.PPRToECDemandConfig(use_generic_t_magic=True)
        assert ec.required_magic_state_type_for_ppr(p, config) == "T_MAGIC"

    def test_generic_mode_tdg_also_returns_t_magic(self):
        p = ppr("Z", -T_LIKE_ANGLE)
        config = ec.PPRToECDemandConfig(use_generic_t_magic=True)
        assert ec.required_magic_state_type_for_ppr(p, config) == "T_MAGIC"

    def test_non_generic_positive_angle_returns_t(self):
        p = ppr("Z", T_LIKE_ANGLE)
        config = ec.PPRToECDemandConfig(use_generic_t_magic=False)
        assert ec.required_magic_state_type_for_ppr(p, config) == "T"

    def test_non_generic_negative_angle_returns_tdg(self):
        p = ppr("Z", -T_LIKE_ANGLE)
        config = ec.PPRToECDemandConfig(use_generic_t_magic=False)
        assert ec.required_magic_state_type_for_ppr(p, config) == "Tdg"

    def test_demand_records_magic_type(self):
        p = ppr("Z", T_LIKE_ANGLE)
        program = ec.convert_second_pass_to_ec_demands([p])
        assert program.demands[0].required_magic_state_type == "T_MAGIC"
        assert program.demands[0].magic_states_required == 1


# ---------------------------------------------------------------------------
# Test 5: Sequential timing
# ---------------------------------------------------------------------------

class TestSequentialTiming:
    """T-like demands are assigned EC-cycle slots sequentially — no parallelism."""

    def test_single_demand_starts_at_zero(self):
        t = ppr("Z", T_LIKE_ANGLE)
        config = ec.PPRToECDemandConfig(code_distance=5, injection_cycles=1)
        program = ec.convert_second_pass_to_ec_demands([t], config=config)
        assert program.demands[0].start_cycle == 0
        assert program.demands[0].end_cycle == 6

    def test_two_demands_same_qubit_are_sequential(self):
        """Even with same qubit, sequential — second starts after first ends."""
        t0 = ppr("Z", T_LIKE_ANGLE, idx=0)
        t1 = ppr("Z", T_LIKE_ANGLE, idx=1)
        config = ec.PPRToECDemandConfig(code_distance=5, injection_cycles=1)
        program = ec.convert_second_pass_to_ec_demands([t0, t1], config=config)
        assert program.demands[0].start_cycle == 0
        assert program.demands[0].end_cycle == 6
        assert program.demands[1].start_cycle == 6
        assert program.demands[1].end_cycle == 12

    def test_two_demands_disjoint_qubits_are_still_sequential(self):
        """Disjoint qubits — no parallelism applied, still sequential."""
        t0 = ppr("ZI", T_LIKE_ANGLE, idx=0)   # qubit 0
        t1 = ppr("IZ", T_LIKE_ANGLE, idx=1)   # qubit 1 — disjoint
        config = ec.PPRToECDemandConfig(code_distance=5, injection_cycles=1)
        program = ec.convert_second_pass_to_ec_demands([t0, t1], config=config)
        assert program.demands[0].start_cycle == 0
        assert program.demands[1].start_cycle == 6   # NOT 0 — strictly sequential

    def test_every_t_demand_cycle_has_exactly_one_demand(self):
        t0 = ppr("ZI", T_LIKE_ANGLE, idx=0)
        t1 = ppr("IZ", T_LIKE_ANGLE, idx=1)
        t2 = ppr("ZZ", T_LIKE_ANGLE, idx=2)
        config = ec.PPRToECDemandConfig(code_distance=5, injection_cycles=1)
        program = ec.convert_second_pass_to_ec_demands([t0, t1, t2], config=config)
        for count in program.t_demand_by_cycle.values():
            assert count == 1

    def test_clifford_does_not_advance_cycle_counter(self):
        """Clifford PPRs are free — they don't consume EC cycles."""
        s = ppr("Z", CLIFFORD_ANGLE, idx=0)
        t = ppr("Z", T_LIKE_ANGLE, idx=1)
        config = ec.PPRToECDemandConfig(code_distance=5, injection_cycles=1)
        program = ec.convert_second_pass_to_ec_demands([s, t], config=config)
        assert program.demands[0].start_cycle == 0  # T starts at 0, not after S

    def test_three_demands_form_chain(self):
        t0 = ppr("Z", T_LIKE_ANGLE, idx=0)
        t1 = ppr("Z", T_LIKE_ANGLE, idx=1)
        t2 = ppr("Z", T_LIKE_ANGLE, idx=2)
        config = ec.PPRToECDemandConfig(code_distance=5, injection_cycles=1)
        program = ec.convert_second_pass_to_ec_demands([t0, t1, t2], config=config)
        assert program.demands[0].start_cycle == 0
        assert program.demands[1].start_cycle == 6
        assert program.demands[2].start_cycle == 12

    def test_makespan_equals_n_demands_times_duration(self):
        """For uniform durations: makespan = n_demands * duration."""
        demands = [ppr("Z", T_LIKE_ANGLE, idx=i) for i in range(5)]
        config = ec.PPRToECDemandConfig(code_distance=5, injection_cycles=1)
        program = ec.convert_second_pass_to_ec_demands(demands, config=config)
        assert program.metrics["makespan_cycles"] == 5 * 6

    def test_shim_layers_give_sequential_timing(self):
        """Layer shim flattens layers and applies sequential timing."""
        t0 = ppr("ZI", T_LIKE_ANGLE, idx=0)
        t1 = ppr("IZ", T_LIKE_ANGLE, idx=1)
        layers = [layer(0, t0, t1)]
        config = ec.PPRToECDemandConfig(code_distance=5, injection_cycles=1)
        program = ec.convert_second_pass_layers_to_ec_demands(layers, config=config)
        # Flattened order within the layer determines sequence; both sequential
        assert program.demands[0].start_cycle == 0
        assert program.demands[1].start_cycle == 6


# ---------------------------------------------------------------------------
# Test 6: Clifford-only sequence
# ---------------------------------------------------------------------------

class TestCliffordOnlySequence:
    def test_clifford_only_sequence_has_zero_t_demand(self):
        s0 = ppr("ZI", CLIFFORD_ANGLE)
        s1 = ppr("IZ", CLIFFORD_ANGLE)
        program = ec.convert_second_pass_to_ec_demands([s0, s1])
        assert len(program.demands) == 0
        assert program.t_demand_by_cycle == {}

    def test_clifford_only_sequence_has_zero_makespan(self):
        s = ppr("Z", CLIFFORD_ANGLE)
        program = ec.convert_second_pass_to_ec_demands([s])
        assert program.metrics["makespan_cycles"] == 0

    def test_clifford_before_t_does_not_shift_t_start(self):
        s = ppr("Z", CLIFFORD_ANGLE)
        t = ppr("Z", T_LIKE_ANGLE)
        config = ec.PPRToECDemandConfig(code_distance=7, injection_cycles=1)
        program = ec.convert_second_pass_to_ec_demands([s, t], config=config)
        assert program.demands[0].start_cycle == 0

    def test_clifford_pprs_excluded_from_metrics_count(self):
        s = ppr("ZI", CLIFFORD_ANGLE)
        t = ppr("IZ", T_LIKE_ANGLE)
        program = ec.convert_second_pass_to_ec_demands([s, t])
        assert program.metrics["num_nonclifford_pprs"] == 1
        assert program.metrics["num_clifford_pprs"] == 1


# ---------------------------------------------------------------------------
# Test 7: Output object structure
# ---------------------------------------------------------------------------

class TestOutputObject:
    def _simple_program(self):
        t = ppr("Z", T_LIKE_ANGLE)
        return ec.convert_second_pass_to_ec_demands([t])

    def test_program_has_demands_list(self):
        program = self._simple_program()
        assert isinstance(program.demands, list)
        assert len(program.demands) == 1

    def test_program_has_flat_sequence(self):
        program = self._simple_program()
        assert isinstance(program.flat_sequence, list)
        assert len(program.flat_sequence) == 1

    def test_program_has_t_demand_by_cycle(self):
        program = self._simple_program()
        assert isinstance(program.t_demand_by_cycle, dict)

    def test_program_has_required_metrics(self):
        program = self._simple_program()
        m = program.metrics
        for key in (
            "num_total_pprs", "num_nonclifford_pprs",
            "total_magic_state_demand", "makespan_cycles", "code_distance",
        ):
            assert key in m, f"Missing metric: {key}"

    def test_demand_has_all_required_fields(self):
        program = self._simple_program()
        d = program.demands[0]
        assert d.demand_id
        assert d.ppr_id
        assert d.pauli_word == "Z"
        assert d.pauli_weight == 1
        assert d.required_magic_state_type == "T_MAGIC"
        assert d.magic_states_required == 1
        assert d.duration_cycles > 0
        assert d.start_cycle == 0
        assert d.end_cycle > 0
        assert isinstance(d.sequence_position, int)

    def test_demand_ids_are_unique(self):
        t0 = ppr("ZI", T_LIKE_ANGLE, idx=0)
        t1 = ppr("IZ", T_LIKE_ANGLE, idx=1)
        program = ec.convert_second_pass_to_ec_demands([t0, t1])
        ids = [d.demand_id for d in program.demands]
        assert len(ids) == len(set(ids))

    def test_empty_input_gives_empty_program(self):
        program = ec.convert_second_pass_to_ec_demands([])
        assert program.demands == []
        assert program.t_demand_by_cycle == {}
        assert program.metrics["num_total_pprs"] == 0

    def test_sequence_position_is_index_in_flat_seq(self):
        s = ppr("ZI", CLIFFORD_ANGLE, idx=0)  # position 0, no demand
        t = ppr("IZ", T_LIKE_ANGLE, idx=1)    # position 1
        program = ec.convert_second_pass_to_ec_demands([s, t])
        assert program.demands[0].sequence_position == 1


# ---------------------------------------------------------------------------
# Test 8: Plotting utility
# ---------------------------------------------------------------------------

class TestPlottingUtility:
    def test_plot_runs_without_error(self):
        t = ppr("Z", T_LIKE_ANGLE)
        program = ec.convert_second_pass_to_ec_demands([t])
        fig, ax = ec.plot_t_demand_vs_ec_cycle(program)
        assert fig is not None
        assert ax is not None

    def test_plot_saves_png(self):
        t = ppr("Z", T_LIKE_ANGLE)
        program = ec.convert_second_pass_to_ec_demands([t])
        with tempfile.TemporaryDirectory() as tmpdir:
            path = str(pathlib.Path(tmpdir) / "test_t_demand.png")
            ec.plot_t_demand_vs_ec_cycle(program, path=path)
            assert pathlib.Path(path).exists()

    def test_plot_empty_program_does_not_raise(self):
        program = ec.convert_second_pass_to_ec_demands([])
        fig, ax = ec.plot_t_demand_vs_ec_cycle(program)
        assert fig is not None

    def test_custom_title_applied(self):
        t = ppr("Z", T_LIKE_ANGLE)
        program = ec.convert_second_pass_to_ec_demands([t])
        fig, ax = ec.plot_t_demand_vs_ec_cycle(program, title="My Test Title")
        assert "My Test Title" in ax.get_title()


# ---------------------------------------------------------------------------
# Test 9: Integration — full pipeline
# ---------------------------------------------------------------------------

class TestIntegrationPipeline:
    def test_pipeline_on_test_circuit(self):
        program = ec.run_first_second_then_ec_demand(fp.create_test_circuit())
        assert program.metrics["num_nonclifford_pprs"] >= 1
        assert program.metrics["total_magic_state_demand"] >= 1
        assert program.metrics["makespan_cycles"] > 0

    def test_pipeline_d3_gives_shorter_makespan_than_d7(self):
        circuit = fp.create_test_circuit()
        p3 = ec.run_first_second_then_ec_demand(
            circuit, config=ec.PPRToECDemandConfig(code_distance=3)
        )
        p7 = ec.run_first_second_then_ec_demand(
            circuit, config=ec.PPRToECDemandConfig(code_distance=7)
        )
        assert p3.metrics["makespan_cycles"] <= p7.metrics["makespan_cycles"]

    def test_toffoli_has_7_t_gates(self):
        qc = fp.QuantumCircuit(3)
        qc.h(2)
        qc.cx(1, 2); qc.tdg(2)
        qc.cx(0, 2); qc.t(2)
        qc.cx(1, 2); qc.tdg(2)
        qc.cx(0, 2); qc.t(1); qc.t(2); qc.h(2)
        qc.cx(0, 1); qc.t(0); qc.tdg(1); qc.cx(0, 1)
        program = ec.run_first_second_then_ec_demand(qc)
        assert program.metrics["num_nonclifford_pprs"] == 7

    def test_toffoli_makespan_is_7_times_duration(self):
        """Sequential: 7 T-gates × duration = makespan."""
        qc = fp.QuantumCircuit(3)
        qc.h(2)
        qc.cx(1, 2); qc.tdg(2)
        qc.cx(0, 2); qc.t(2)
        qc.cx(1, 2); qc.tdg(2)
        qc.cx(0, 2); qc.t(1); qc.t(2); qc.h(2)
        qc.cx(0, 1); qc.t(0); qc.tdg(1); qc.cx(0, 1)
        config = ec.PPRToECDemandConfig(code_distance=7, injection_cycles=1)
        program = ec.run_first_second_then_ec_demand(qc, config=config)
        assert program.metrics["makespan_cycles"] == 7 * 8

    def test_all_clifford_circuit_has_no_demands(self):
        qc = fp.QuantumCircuit(2)
        qc.h(0); qc.cx(0, 1); qc.s(1)
        program = ec.run_first_second_then_ec_demand(qc)
        assert program.metrics["num_nonclifford_pprs"] == 0
        assert program.demands == []

    def test_every_bar_has_height_one(self):
        """Sequential execution: each EC-cycle slot has exactly one T-demand."""
        program = ec.run_first_second_then_ec_demand(fp.create_test_circuit())
        for count in program.t_demand_by_cycle.values():
            assert count == 1

    def test_flat_sequence_matches_second_pass_length(self):
        circuit = fp.create_test_circuit()
        _, raw_seq = fp.expand_circuit_to_raw_pprs(circuit)
        final_seq, _ = sp.commute_cliffords_right_step_by_step(raw_seq)
        program = ec.run_first_second_then_ec_demand(circuit)
        assert len(program.flat_sequence) == len(final_seq)

    def test_angle_units_correct_for_t_gate(self):
        program = ec.run_first_second_then_ec_demand(fp.create_test_circuit())
        for d in program.demands:
            if math.isclose(abs(d.angle), math.pi / 4, abs_tol=1e-9):
                assert d.angle_units in (1, -1)


# ---------------------------------------------------------------------------
# Test 10: Code-distance sweep
# ---------------------------------------------------------------------------

class TestCodeDistanceSweep:
    def test_makespan_scales_with_code_distance(self):
        t = ppr("Z", T_LIKE_ANGLE)
        makespans = {}
        for d in (3, 5, 7, 9):
            config = ec.PPRToECDemandConfig(code_distance=d, injection_cycles=1)
            program = ec.convert_second_pass_to_ec_demands([t], config=config)
            makespans[d] = program.metrics["makespan_cycles"]
        assert makespans[3] <= makespans[5] <= makespans[7] <= makespans[9]

    def test_t_demand_count_unchanged_across_code_distances(self):
        t0 = ppr("ZI", T_LIKE_ANGLE, idx=0)
        t1 = ppr("IZ", T_LIKE_ANGLE, idx=1)
        for d in (3, 5, 7):
            config = ec.PPRToECDemandConfig(code_distance=d)
            program = ec.convert_second_pass_to_ec_demands([t0, t1], config=config)
            assert program.metrics["total_magic_state_demand"] == 2


# ---------------------------------------------------------------------------
# Test 11: DataFrame utility
# ---------------------------------------------------------------------------

class TestDataFrameUtility:
    def test_dataframe_has_correct_columns(self):
        pytest.importorskip("pandas")
        t = ppr("Z", T_LIKE_ANGLE)
        program = ec.convert_second_pass_to_ec_demands([t])
        df = ec.t_demand_profile_to_dataframe(program)
        assert "ec_cycle" in df.columns
        assert "t_demand" in df.columns
        assert "cumulative_t_demand" in df.columns

    def test_dataframe_cumulative_matches_total(self):
        pytest.importorskip("pandas")
        t0 = ppr("ZI", T_LIKE_ANGLE, idx=0)
        t1 = ppr("IZ", T_LIKE_ANGLE, idx=1)
        config = ec.PPRToECDemandConfig(code_distance=5, injection_cycles=1)
        program = ec.convert_second_pass_to_ec_demands([t0, t1], config=config)
        df = ec.t_demand_profile_to_dataframe(program)
        assert df["cumulative_t_demand"].max() == 2

    def test_dataframe_empty_program(self):
        pytest.importorskip("pandas")
        program = ec.convert_second_pass_to_ec_demands([])
        df = ec.t_demand_profile_to_dataframe(program)
        assert list(df.columns) == ["ec_cycle", "t_demand", "cumulative_t_demand"]
