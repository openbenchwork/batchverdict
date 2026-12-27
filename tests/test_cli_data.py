import json

import numpy as np
import pytest

from batchverdict.cli import main
from batchverdict.data import load_csv, write_csv


def test_csv_write_and_load_roundtrip(tmp_path):
    path = tmp_path / "case.csv"
    labels = [0, 1, 1, 0]
    write_csv(path, labels, {"pred_a": [0.1, -2.0, 0.3, 0.9], "pred_b": [0.2, 0.2, 0.2, 0.2]})
    loaded_labels, preds = load_csv(path)
    assert loaded_labels.tolist() == labels
    assert set(preds) == {"pred_a", "pred_b"}
    assert np.allclose(preds["pred_a"], [0.1, -2.0, 0.3, 0.9])
    with pytest.raises(ValueError):
        load_csv(path, pred_cols=["missing"])


def test_csv_rejects_invalid_labels_and_values(tmp_path):
    bad_label = tmp_path / "bad_label.csv"
    bad_label.write_text("label,pred\n2,0.5\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_csv(bad_label)
    bad_pred = tmp_path / "bad_pred.csv"
    bad_pred.write_text("label,pred\n1,abc\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_csv(bad_pred)
    empty = tmp_path / "empty.csv"
    empty.write_text("label,pred\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_csv(empty)


def test_cli_check_rejects_unstable_and_accepts_explicit_fix(tmp_path, capsys):
    path = tmp_path / "unstable.csv"
    write_csv(path, [0, 0, 0, 1], {"pred": [-2.0, -2.0, -2.0, 0.1]})
    rc = main(["check", "--csv", str(path)])
    out = json.loads(capsys.readouterr().out)
    assert rc == 1
    assert out["unstable"] is True
    assert out["columns"]["pred"]["accuracy_variation"] == pytest.approx(0.25)

    rc_fixed = main(["check", "--csv", str(path), "--declared", "logits"])
    out_fixed = json.loads(capsys.readouterr().out)
    assert rc_fixed == 0
    assert out_fixed["unstable"] is False
    assert out_fixed["columns"]["pred"]["accuracy_variation"] == 0.0


def test_cli_check_accepts_probability_controls(tmp_path, capsys):
    path = tmp_path / "control.csv"
    write_csv(path, [0, 1, 1, 0, 1], {"pred": [0.1, 0.9, 0.8, 0.2, 0.7]})
    rc = main(["check", "--csv", str(path), "--declared", "probabilities"])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert out["unstable"] is False


def test_cli_bounds_single_and_paired(tmp_path, capsys):
    path = tmp_path / "bounds.csv"
    write_csv(path, [0, 0, 0, 1], {"pred_a": [-2.0, -2.0, -2.0, 0.1], "pred_b": [0.1, 0.1, 0.1, 0.1]})
    rc = main(["bounds", "--csv", str(path)])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert out["n"] == 4
    assert out["models"]["pred_a"]["max_accuracy"] == pytest.approx(1.0)
    assert out["models"]["pred_a"]["min_accuracy"] == pytest.approx(0.75)
    assert out["paired"]["shared_schedule"] is True
    assert out["paired"]["difference_range"] >= 0.0


def test_cli_fix_writes_stable_probabilities(tmp_path, capsys):
    src = tmp_path / "raw.csv"
    dst = tmp_path / "fixed.csv"
    write_csv(src, [0, 0, 0, 1], {"pred": [-2.0, -2.0, -2.0, 0.1]})
    rc = main(["fix", "--csv", str(src), "--declared", "logits", "--out", str(dst)])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert out["all_values_in_unit_interval"] is True
    labels, preds = load_csv(dst)
    assert labels.tolist() == [0, 0, 0, 1]
    assert bool(np.all((preds["pred"] >= 0) & (preds["pred"] <= 1)))


@pytest.mark.live
def test_cli_replay_and_sensitivity_live(tmp_path, capsys):
    path = tmp_path / "case.csv"
    write_csv(path, [0, 0, 0, 1], {"pred": [-2.0, -2.0, -2.0, 0.1]})
    rc = main(["replay", "--csv", str(path), "--schedule", "0:3,3:4", "--metric", "accuracy"])
    replay_out = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert replay_out["score"] == pytest.approx(0.75)
    rc_auroc = main(["replay", "--csv", str(path), "--schedule", "0:3,3:4", "--metric", "auroc"])
    auroc_out = json.loads(capsys.readouterr().out)
    assert rc_auroc == 0
    assert 0.0 <= auroc_out["score"] <= 1.0
    rc_sens = main(["sensitivity", "--csv", str(path), "--schedules", "6"])
    sens_out = json.loads(capsys.readouterr().out)
    assert rc_sens == 0
    assert sens_out["n_schedules"] == 6
    assert sens_out["summary"]["accuracy"]["n_schedules"] == 6
