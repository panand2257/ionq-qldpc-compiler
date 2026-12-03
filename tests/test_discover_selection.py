from pathlib import Path

from qasmbench_tools.discover import (
    build_stem_index,
    find_qasm_files,
    select_circuits,
)

MINIMAL_QASM = """
OPENQASM 2.0;
include "qelib1.inc";
qreg q[4];
creg c[4];
h q[0];
cx q[0],q[1];
measure q -> c;
"""


def _make_fake_qasmbench(tmp_path: Path) -> Path:
    root = tmp_path / "QASMBench"
    small = root / "small-size" / "adder_n4"
    small.mkdir(parents=True)
    (small / "adder_n4.qasm").write_text(MINIMAL_QASM)

    medium = root / "medium-size" / "other_circuit"
    medium.mkdir(parents=True)
    (medium / "other_circuit.qasm").write_text(MINIMAL_QASM)

    return root


def test_find_qasm_files_recursive(tmp_path):
    root = _make_fake_qasmbench(tmp_path)
    files = find_qasm_files(root)
    assert len(files) == 2
    assert all(f.suffix == ".qasm" for f in files)


def test_build_stem_index(tmp_path):
    root = _make_fake_qasmbench(tmp_path)
    files = find_qasm_files(root)
    index = build_stem_index(files)
    assert "adder_n4" in index
    assert len(index["adder_n4"]) == 1


def test_select_circuits_copies_found_and_records_missing(tmp_path):
    root = _make_fake_qasmbench(tmp_path)
    output_dir = tmp_path / "selected"

    result = select_circuits(
        qasmbench_root=root,
        circuit_names=["adder_n4", "definitely_not_a_real_circuit"],
        output_dir=output_dir,
    )

    assert "adder_n4" in result.selected
    assert (output_dir / "adder_n4.qasm").exists()
    assert result.copied_to["adder_n4"] == output_dir / "adder_n4.qasm"

    assert result.missing == ["definitely_not_a_real_circuit"]
    assert not result.ambiguous


def test_select_circuits_marks_ambiguous_and_picks_shortest_path(tmp_path):
    root = tmp_path / "QASMBench"
    short_dir = root / "a"
    long_dir = root / "a" / "much" / "deeper" / "nested" / "path"
    short_dir.mkdir(parents=True)
    long_dir.mkdir(parents=True)
    (short_dir / "dup_n2.qasm").write_text(MINIMAL_QASM)
    (long_dir / "dup_n2.qasm").write_text(MINIMAL_QASM)

    output_dir = tmp_path / "selected"
    result = select_circuits(
        qasmbench_root=root, circuit_names=["dup_n2"], output_dir=output_dir
    )

    assert "dup_n2" in result.ambiguous
    assert len(result.ambiguous["dup_n2"]) == 2
    assert result.selected["dup_n2"] == short_dir / "dup_n2.qasm"
    assert (output_dir / "dup_n2.qasm").exists()
