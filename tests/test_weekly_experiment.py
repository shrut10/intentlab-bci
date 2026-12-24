import pytest

from scripts.weekly_experiment import experiment, paired_scores, score, validation_rows


def test_window_control_checks_both_boundaries_and_exact_valid_features():
    result = experiment("robustness")
    assert result["rejected_lengths"]["preprocess"] == [479, 481]
    assert result["rejected_lengths"]["bandpower"] == [479, 481]
    assert result["features_preserved"]


def test_no_silent_row_is_treated_as_perfect():
    assert score([(0.55, 0)])["accuracy"] is None
    assert score([(0.25, 0), (0.75, 0)])["wrong"] == 1


def test_paired_validation_guards():
    a = dict(participant="p", trial_id="a", model="bandpower", right_probability=0.8, label=1)
    b = dict(a, model="covariance_tangent", right_probability=0.1)
    left, right = paired_scores([a, b])["p"]
    assert left["wrong"] == 1 and right["accepted"] == 0
    for rows in [[a], [a, a, b], [a, dict(b, label=0)], [a, dict(b, right_probability="nan")]]:
        with pytest.raises(ValueError):
            paired_scores(rows)


def test_predeclared_comparisons_have_no_evidence_for_a_change():
    for topic, count in [("rest", 4), ("abstention", 15)]:
        result = experiment(topic)
        assert len(result["pairs"]) == count and not result["eligible"]
    assert experiment("transfer") == experiment("abstention")


def test_unsupported_topics_and_held_out_files_fail_closed(tmp_path):
    for topic in ["feedback", "adaptation", None]:
        assert not experiment(topic)["eligible"]
    with pytest.raises(KeyError):
        experiment("unknown")
    with pytest.raises(ValueError):
        validation_rows(tmp_path / "test_predictions.csv")
