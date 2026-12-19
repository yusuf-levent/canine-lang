from canine_lang.constants import (
    ACTIVITY_LABELS,
    ENVIRONMENT_LABELS,
    format_translation_en,
    format_translation_tr,
    normalize_activity,
    normalize_environment,
    parse_edbu_sequence,
)


def test_normalize_activity_handles_casing_and_invalid():
    assert normalize_activity("Playing with Human") == "playing with human"
    assert normalize_activity("  REST  ") == "rest"
    assert normalize_activity("Alerting to Sounds") == "alerting to sounds"
    assert normalize_activity("nonexistent_activity") is None
    assert normalize_activity(None) is None
    assert normalize_activity("") is None


def test_normalize_environment_handles_aliases_and_rejects_vlm_noise():
    assert normalize_environment("Indoor (General)") == "indoor (general)"
    assert normalize_environment("indoor") == "indoor (general)"
    assert normalize_environment("Bathroom") == "bathroom"
    assert normalize_environment("On Grass") == "outdoor / grass"
    assert normalize_environment("outdoor garden") == "outdoor / grass"
    assert normalize_environment("beach") == "outdoor / grass"
    # VLM hallucinations must be masked out (None)
    assert normalize_environment("Mid-Union Sled Ha") is None
    assert normalize_environment("garage") is None
    assert normalize_environment("unknown") is None


def test_canonical_label_counts():
    assert len(ACTIVITY_LABELS) == 8
    assert len(ENVIRONMENT_LABELS) == 7


def test_parse_edbu_sequence_filters_invalid():
    assert parse_edbu_sequence("0 1 14 2") == [0, 1, 14, 2]
    assert parse_edbu_sequence("0 99 -1 foo 3") == [0, 3]
    assert parse_edbu_sequence(None) == []
    assert parse_edbu_sequence("") == []


def test_format_translations():
    pred = {
        "activity": {"label": "playing with human", "confidence": 0.85},
        "environment": {"label": "indoor (general)", "confidence": 0.72},
        "arousal": {"label": "high", "confidence": 0.90},
        "valence": {"label": "positive", "confidence": 0.88},
        "breed": {"label": "husky", "confidence": 0.65},
        "age_group": {"label": "adult", "confidence": 0.77},
        "edbu_tokens": [0, 1, 3],
    }
    tr = format_translation_tr(pred)
    en = format_translation_en(pred)
    assert "insanla oyun" in tr
    assert "0 1 3" in tr
    assert "playing with human" in en
    assert "positive" in en
