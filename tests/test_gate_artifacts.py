import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def _load(name: str) -> dict:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def test_gate_json_schema_and_passed():
    gate = _load("gate.json")
    assert gate["project"] == "batchverdict"
    assert gate["gate_preregistration"] == "GATE.md"
    assert isinstance(gate["criteria"], list) and len(gate["criteria"]) == 5
    assert isinstance(gate["kill_criteria"], list) and len(gate["kill_criteria"]) == 3
    assert gate["all_success_passed"] is True
    assert gate["kill_triggered"] is False
    assert gate["gate_passed"] is True
    for criterion in gate["criteria"]:
        assert set(criterion) >= {"id", "description", "threshold", "observed", "passed"}
        assert criterion["passed"] is True
    for kill in gate["kill_criteria"]:
        assert set(kill) >= {"id", "description", "observed", "triggered"}
        assert kill["triggered"] is False


def test_gate_criteria_ids_match_preregistration():
    gate = _load("gate.json")
    assert [c["id"] for c in gate["criteria"]] == ["S1", "S2", "S3", "S4", "S5"]
    assert [k["id"] for k in gate["kill_criteria"]] == ["K1", "K2", "K3"]
    gate_text = (ROOT / "GATE.md").read_text(encoding="utf-8")
    for token in ("S1:", "S2:", "S3:", "S4:", "S5:"):
        assert token in gate_text
    assert "Kill:" in gate_text


def test_gate_observed_values_match_checked_in_reports():
    gate = _load("gate.json")
    s1 = _load("s1_issue_2195.json")
    bounds = _load("bounds.json")
    replay = _load("replay.json")
    reversals = _load("reversals.json")
    stabilization = _load("stabilization.json")
    by_id = {c["id"]: c["observed"] for c in gate["criteria"]}
    assert by_id["S1"]["auroc_difference"] == s1["auroc"]["absolute_difference"]
    assert by_id["S2"]["num_datasets"] == bounds["num_datasets"] == 100
    assert by_id["S2"]["accuracy_mismatches"] == bounds["dp_vs_exhaustive_accuracy_mismatches"]
    assert by_id["S2"]["paired_difference_mismatches"] == bounds[
        "dp_vs_exhaustive_paired_difference_mismatches"
    ]
    assert by_id["S3"]["scores_matching_within_1e-6"] == replay["scores_matching_within_1e-6"] == 200
    assert by_id["S4"]["reversal_cases"] == reversals["reversal_cases"]
    assert by_id["S4"]["shared_schedule_cases"] == reversals["shared_schedule_cases"]
    assert by_id["S5"]["logit_cases"] == stabilization["logit_cases"] == 100
    assert by_id["S5"]["probability_controls"] == stabilization["probability_controls"] == 100
    assert by_id["S5"]["false_instability_findings_on_probability_controls"] == 0
    assert bounds["num_datasets"] == 100
    assert replay["scores_checked"] == 200
    assert reversals["n_fixtures"] == 30
    assert reversals["reversal_cases"] >= 20
    assert reversals["unshared_schedule_witnesses"] == 0
    assert stabilization["all_cases"] == 200
    assert stabilization["min_schedules_tested_per_case"] == 20
    assert stabilization["max_schedules_tested_per_case"] == 20


def test_prior_art_probe_evidence_is_present_and_honest():
    prior = _load("prior_art.json")
    assert prior["package"] == "metric-diff"
    assert prior["version"] == "0.2.0a1"
    assert len(prior["wheel_sha256"]) == 64
    assert prior["adjacent_capabilities"]["batch_consistency_diagnostics"]["present"] is True
    assert prior["adjacent_capabilities"]["logit_vs_probability_diagnostics"]["present"] is True
    probe = prior["equivalent_capability_probe"]
    assert probe["exact_contiguous_partition_bounds_api"]["present"] is False
    assert probe["shared_schedule_paired_reversal_witness_api"]["present"] is False
    assert probe["explicit_preprocessing_stabilization_api"]["present"] is False


def test_checked_in_reports_cover_required_evidence_files():
    for name in (
        "gate.json",
        "s1_issue_2195.json",
        "bounds.json",
        "replay.json",
        "reversals.json",
        "stabilization.json",
        "sensitivity.json",
        "prior_art.json",
    ):
        assert (REPORTS / name).is_file(), f"missing checked-in report {name}"
