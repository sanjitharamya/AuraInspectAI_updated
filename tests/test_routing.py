import pytest

from core.routing import route
from core.schema import VisionResult


def make_result(defect_pct, **overrides):
    values = {
        "fruit_found": True,
        "crop": "tomato",
        "defect_pct": defect_pct,
        "calibration_valid": False,
        "segmentation_quality": "PASS",
    }
    values.update(overrides)
    return VisionResult(**values)


def test_high_defect_routes_to_bin_4_without_size_calibration():
    result = route(make_result(20.0, segmentation_quality="PASS"))
    assert result.ai_suggested_bin == 4
    assert result.final_bin == 4
    assert result.auto_accepted is True
    assert result.review_status == "not_required"
    assert "segmentation_uncertain" not in result.review_reasons


def test_any_defect_above_limit_routes_to_bin_4_without_size_calibration():
    result = route(make_result(10.0, segmentation_quality="PASS"))
    assert result.ai_suggested_bin == 4
    assert result.final_bin == 4
    assert result.auto_accepted is True
    assert result.review_status == "not_required"
    assert "segmentation_uncertain" not in result.review_reasons


def test_defect_at_low_threshold_requires_size_calibration():
    result = route(make_result(5.0))
    assert result.ai_suggested_bin is None
    assert result.final_bin is None
    assert result.review_status == "review_pending"
    assert "calibration_invalid" in result.review_reasons


def test_defect_at_old_high_threshold_is_now_plain_bin_4():
    # There is no separate 5-15% bin any more: 15% is simply above the 5% limit.
    result = route(make_result(15.0))
    assert result.ai_suggested_bin == 4
    assert result.final_bin == 4
    assert result.review_status == "not_required"
    assert "defect_boundary" not in result.review_reasons


def test_defect_just_above_limit_requires_review():
    result = route(make_result(6.0))
    assert result.ai_suggested_bin == 4
    assert result.final_bin is None
    assert result.review_status == "review_pending"
    assert "defect_boundary" in result.review_reasons


def test_missing_fruit_requires_review():
    result = route(
        make_result(None, fruit_found=False, review_reasons=["image_quality"])
    )
    assert result.ai_suggested_bin is None
    assert result.final_bin is None
    assert result.review_status == "review_pending"
    assert "image_quality" in result.review_reasons


def test_invalid_defect_measurement_requires_review():
    result = route(make_result(None))
    assert result.ai_suggested_bin is None
    assert result.final_bin is None
    assert result.review_status == "review_pending"
    assert "segmentation_failure" in result.review_reasons


def test_low_defect_with_valid_size_and_no_size_rules_requires_review():
    result = route(
        make_result(
            1.0,
            calibration_valid=True,
            size_mm=40.0,
        )
    )
    assert result.ai_suggested_bin is None
    assert result.final_bin is None
    assert result.review_status == "review_pending"
    assert "size_boundary" in result.review_reasons


def test_low_defect_large_fruit_routes_to_bin_1(monkeypatch):
    import core.routing as routing_module

    test_config = {
        "project": {"config_version": "test"},
        "routing": {
            "thresholds": {
                "defect_low_pct": 5.0,
            }
        },
        "review_margins": {"initial_placeholder_points": 3},
        "size_thresholds": {
            "tomato": {"large_min_mm": 100.0, "medium_min_mm": 60.0}
        },
    }
    monkeypatch.setattr(routing_module, "_load_config", lambda: test_config)

    result = route(
        make_result(
            1.0,
            calibration_valid=True,
            size_mm=120.0,
            segmentation_quality="PASS",
        )
    )

    assert result.ai_suggested_bin == 1
    assert result.final_bin == 1
    assert result.auto_accepted is True
    assert result.review_status == "not_required"
    assert "segmentation_uncertain" not in result.review_reasons


def test_low_defect_medium_fruit_routes_to_bin_2(monkeypatch):
    import core.routing as routing_module

    test_config = {
        "project": {"config_version": "test"},
        "routing": {
            "thresholds": {
                "defect_low_pct": 5.0,
            }
        },
        "review_margins": {"initial_placeholder_points": 3},
        "size_thresholds": {
            "tomato": {"large_min_mm": 100.0, "medium_min_mm": 60.0}
        },
    }
    monkeypatch.setattr(routing_module, "_load_config", lambda: test_config)

    result = route(
        make_result(
            1.0,
            calibration_valid=True,
            size_mm=80.0,
            segmentation_quality="PASS",
        )
    )

    assert result.ai_suggested_bin == 2
    assert result.final_bin == 2
    assert result.auto_accepted is True
    assert result.review_status == "not_required"
    assert "segmentation_uncertain" not in result.review_reasons

def test_low_defect_below_minimum_size_requires_review(monkeypatch):
    import core.routing as routing_module

    test_config = {
        "project": {"config_version": "test"},
        "routing": {
            "thresholds": {
                "defect_low_pct": 5.0,
            }
        },
        "review_margins": {"initial_placeholder_points": 3},
        "size_thresholds": {
            "tomato": {"large_min_mm": 100.0, "medium_min_mm": 60.0}
        },
    }
    monkeypatch.setattr(routing_module, "_load_config", lambda: test_config)

    result = route(
        make_result(1.0, calibration_valid=True, size_mm=40.0)
    )

    assert result.ai_suggested_bin is None
    assert result.final_bin is None
    assert result.auto_accepted is False
    assert result.review_status == "review_pending"
    assert "below_minimum_size" in result.review_reasons


def test_low_defect_with_invalid_calibration_requires_review(monkeypatch):
    import core.routing as routing_module

    test_config = {
        "project": {"config_version": "test"},
        "routing": {
            "thresholds": {
                "defect_low_pct": 5.0,
            }
        },
        "review_margins": {"initial_placeholder_points": 3},
        "size_thresholds": {
            "tomato": {"large_min_mm": 100.0, "medium_min_mm": 60.0}
        },
    }
    monkeypatch.setattr(routing_module, "_load_config", lambda: test_config)

    result = route(
        make_result(1.0, calibration_valid=False, size_mm=120.0)
    )

    assert result.ai_suggested_bin is None
    assert result.final_bin is None
    assert result.review_status == "review_pending"
    assert "calibration_invalid" in result.review_reasons


def install_boundary_test_config(monkeypatch):
    import core.routing as routing_module

    test_config = {
        "project": {"config_version": "boundary-test"},
        "routing": {
            "thresholds": {
                "defect_low_pct": 5.0,
            }
        },
        "review_margins": {"initial_placeholder_points": 0},
        "size_thresholds": {
            "tomato": {
                "large_min_mm": 100.0,
                "medium_min_mm": 60.0,
            }
        },
    }

    monkeypatch.setattr(
        routing_module,
        "_load_config",
        lambda: test_config,
    )


@pytest.mark.parametrize(
    (
        "defect_pct",
        "expected_bin",
        "expected_auto_accepted",
        "expected_boundary_review",
        "expected_segmentation_review",
    ),
    [
        (4.9, 1, True, False, False),
        (5.0, 1, False, True, False),
        (5.1, 4, True, False, False),
        (14.9, 4, True, False, False),
    ]
)
def test_pure_defect_threshold_boundaries(
    monkeypatch,
    defect_pct,
    expected_bin,
    expected_auto_accepted,
    expected_boundary_review,
    expected_segmentation_review,
):
    install_boundary_test_config(monkeypatch)

    result = route(
        make_result(
            defect_pct,
            calibration_valid=True,
            size_mm=120.0,
        )
    )

    assert result.ai_suggested_bin == expected_bin
    assert result.auto_accepted is expected_auto_accepted
    assert (
        "segmentation_uncertain" in result.review_reasons
    ) is expected_segmentation_review

    if expected_auto_accepted:
        assert result.final_bin == expected_bin
        assert result.review_status == "not_required"
        assert "defect_boundary" not in result.review_reasons
    else:
        assert result.final_bin is None
        assert result.review_status == "review_pending"
        assert (
            "defect_boundary" in result.review_reasons
        ) is expected_boundary_review


@pytest.mark.parametrize(
    ("defect_pct", "expected_bin"),
    [
        (2.0, 1),    # Within 3 points below the 5% limit
        (4.9, 1),    # Just under the limit
        (5.1, 4),    # Just above the limit
        (8.0, 4),    # Within 3 points above the limit
    ],
)
def test_provisional_defect_margin_requires_review(
    monkeypatch, defect_pct, expected_bin
):
    import core.routing as routing_module

    test_config = {
        "project": {"config_version": "margin-test"},
        "routing": {
            "thresholds": {
                "defect_low_pct": 5.0,
            }
        },
        "review_margins": {"initial_placeholder_points": 3},
        "size_thresholds": {
            "tomato": {
                "large_min_mm": 100.0,
                "medium_min_mm": 60.0,
            }
        },
    }
    monkeypatch.setattr(
        routing_module, "_load_config", lambda: test_config
    )

    result = route(
        make_result(
            defect_pct,
            calibration_valid=True,
            size_mm=120.0,
        )
    )

    assert result.ai_suggested_bin == expected_bin
    assert result.final_bin is None
    assert result.auto_accepted is False
    assert result.review_status == "review_pending"
    assert "defect_boundary" in result.review_reasons

def test_high_defect_does_not_require_size_calibration_or_rules():
    result = route(make_result(20.0, calibration_valid=False))

    assert result.ai_suggested_bin == 4
    assert result.final_bin == 4
    assert result.auto_accepted is True
    assert result.review_status == "not_required"
    assert "calibration_invalid" not in result.review_reasons
    assert "defect_boundary" not in result.review_reasons
    assert "segmentation_uncertain" not in result.review_reasons


def test_uncertain_fruit_waits_in_review_bin_with_suggestion_kept():
    # Bin 3 is the review bin: final bin stays empty, AI suggestion is kept.
    result = route(make_result(6.0))
    assert result.final_bin is None
    assert result.ai_suggested_bin == 4
    assert result.review_status == "review_pending"
