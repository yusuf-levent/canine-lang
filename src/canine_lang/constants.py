"""Canonical labels, normalization rules, and Turkish/English interpretation helpers."""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Sequence

EDBU_VOCAB: List[str] = [str(i) for i in range(15)]
EDBU_VOCAB_SIZE: int = len(EDBU_VOCAB)
CTC_BLANK_ID: int = 15
NUM_CTC_CLASSES: int = 16

ACTIVITY_LABELS: List[str] = [
    "rest",
    "alerting to sounds",
    "seeking attention",
    "playing with human",
    "playing with other animals",
    "playing with toy",
    "begging for food",
    "taking shower",
]

ENVIRONMENT_LABELS: List[str] = [
    "indoor (general)",
    "near door",
    "near window",
    "near other animals",
    "vehicle interior",
    "bathroom",
    "outdoor / grass",
]

AROUSAL_LABELS: List[str] = ["low", "medium", "high"]
VALENCE_LABELS: List[str] = ["negative", "neutral", "positive"]

BREED_LABELS: List[str] = [
    "chihuahua",
    "german_shepherd",
    "husky",
    "labrador",
    "pitbull",
    "shiba_inu",
]

AGE_GROUP_LABELS: List[str] = [
    "puppy",
    "juvenile",
    "adolescent",
    "adult",
    "senior",
]

HEAD_LABELS: Dict[str, List[str]] = {
    "activity": ACTIVITY_LABELS,
    "environment": ENVIRONMENT_LABELS,
    "arousal": AROUSAL_LABELS,
    "valence": VALENCE_LABELS,
    "breed": BREED_LABELS,
    "age_group": AGE_GROUP_LABELS,
}

HEAD_NUM_CLASSES: Dict[str, int] = {k: len(v) for k, v in HEAD_LABELS.items()}

ACTIVITY_TO_ID: Dict[str, int] = {lbl: i for i, lbl in enumerate(ACTIVITY_LABELS)}
ENVIRONMENT_TO_ID: Dict[str, int] = {lbl: i for i, lbl in enumerate(ENVIRONMENT_LABELS)}
AROUSAL_TO_ID: Dict[str, int] = {lbl: i for i, lbl in enumerate(AROUSAL_LABELS)}
VALENCE_TO_ID: Dict[str, int] = {lbl: i for i, lbl in enumerate(VALENCE_LABELS)}
BREED_TO_ID: Dict[str, int] = {lbl: i for i, lbl in enumerate(BREED_LABELS)}
AGE_GROUP_TO_ID: Dict[str, int] = {lbl: i for i, lbl in enumerate(AGE_GROUP_LABELS)}

HEAD_TO_ID: Dict[str, Dict[str, int]] = {
    "activity": ACTIVITY_TO_ID,
    "environment": ENVIRONMENT_TO_ID,
    "arousal": AROUSAL_TO_ID,
    "valence": VALENCE_TO_ID,
    "breed": BREED_TO_ID,
    "age_group": AGE_GROUP_TO_ID,
}

# Environment alias map covering BpAE casing quirks and outdoor grouping.
_ENV_ALIAS_MAP: Dict[str, str] = {
    "indoor": "indoor (general)",
    "indoor (general)": "indoor (general)",
    "near door": "near door",
    "near window": "near window",
    "near other animals": "near other animals",
    "vehicle interior": "vehicle interior",
    "bathroom": "bathroom",
    "on grass": "outdoor / grass",
    "outdoor": "outdoor / grass",
    "outdoors": "outdoor / grass",
    "outdoor garden": "outdoor / grass",
    "beach": "outdoor / grass",
    "playground": "outdoor / grass",
    "near tree": "outdoor / grass",
}

ACTIVITY_TR: Dict[str, str] = {
    "rest": "dinlenme / sakin durum",
    "alerting to sounds": "dış sese karşı uyarı / tetikte",
    "seeking attention": "ilgi ve iletişim arayışı",
    "playing with human": "insanla oyun",
    "playing with other animals": "diğer hayvanlarla oyun",
    "playing with toy": "oyuncakla oyun",
    "begging for food": "mama / yiyecek isteme",
    "taking shower": "banyo / duş stresi",
}

ENVIRONMENT_TR: Dict[str, str] = {
    "indoor (general)": "ev içi (genel)",
    "near door": "kapı yakını",
    "near window": "pencere yakını",
    "near other animals": "diğer hayvanların yakını",
    "vehicle interior": "araç içi",
    "bathroom": "banyo",
    "outdoor / grass": "dış mekân / çimenlik",
}

AROUSAL_TR: Dict[str, str] = {
    "low": "düşük uyarılma",
    "medium": "orta uyarılma",
    "high": "yüksek uyarılma",
}

VALENCE_TR: Dict[str, str] = {
    "negative": "olumsuz / gergin",
    "neutral": "nötr",
    "positive": "olumlu / keyifli",
}

BREED_TR: Dict[str, str] = {
    "chihuahua": "Chihuahua",
    "german_shepherd": "Alman Çoban Köpeği",
    "husky": "Husky",
    "labrador": "Labrador",
    "pitbull": "Pitbull",
    "shiba_inu": "Shiba Inu",
}

AGE_GROUP_TR: Dict[str, str] = {
    "puppy": "yavru (puppy)",
    "juvenile": "genç yavru (juvenile)",
    "adolescent": "ergen (adolescent)",
    "adult": "yetişkin (adult)",
    "senior": "yaşlı (senior)",
}

# Dataset display names
DATASET_CATVD = "catvd"
DATASET_BPAE = "bpae"
DATASET_EMOTION = "emotional_canines"


def normalize_text(val: object) -> Optional[str]:
    """Return stripped lowercase string or None if empty/NaN."""
    if val is None:
        return None
    text = str(val).strip()
    if not text or text.lower() in {"nan", "none", "null", "n/a"}:
        return None
    return " ".join(text.lower().split())


def normalize_label(val: object, valid_list: Sequence[str]) -> Optional[str]:
    """Normalize a label strictly against valid_list (case/whitespace insensitive)."""
    text = normalize_text(val)
    if text is None:
        return None
    valid_set = {v.lower(): v for v in valid_list}
    if text in valid_set:
        return valid_set[text]
    underscored = text.replace(" ", "_")
    if underscored in valid_set:
        return valid_set[underscored]
    return None


def normalize_activity(val: object) -> Optional[str]:
    """Normalize BpAE activity strings into canonical ACTIVITY_LABELS."""
    return normalize_label(val, ACTIVITY_LABELS)


def normalize_environment(val: object) -> Optional[str]:
    """Normalize BpAE environment strings into canonical ENVIRONMENT_LABELS.

    Maps casing variants and groups rare outdoor classes into 'outdoor / grass'.
    Returns None for noisy/hallucinated VLM labels (e.g. 'garage', 'mid-union sled ha').
    """
    text = normalize_text(val)
    if text is None:
        return None
    if text in _ENV_ALIAS_MAP:
        return _ENV_ALIAS_MAP[text]
    return None


def parse_edbu_sequence(val: object) -> List[int]:
    """Parse space-separated EDBU token IDs (0..14), skipping invalid tokens."""
    text = normalize_text(val)
    if text is None:
        return []
    out: List[int] = []
    for tok in text.split():
        try:
            idx = int(tok)
        except ValueError:
            continue
        if 0 <= idx < EDBU_VOCAB_SIZE:
            out.append(idx)
    return out


def _extract_top(pred: Mapping[str, object], key: str) -> tuple[str, float]:
    entry = pred.get(key, {})
    if isinstance(entry, Mapping):
        label = str(entry.get("label", "unknown"))
        conf = float(entry.get("confidence", 0.0))
        return label, conf
    return str(entry), 0.0


def format_translation_tr(pred: Mapping[str, object]) -> str:
    """Build a natural-language Turkish interpretation summary from STT prediction."""
    act, act_c = _extract_top(pred, "activity")
    env, env_c = _extract_top(pred, "environment")
    aro, aro_c = _extract_top(pred, "arousal")
    val, val_c = _extract_top(pred, "valence")
    brd, brd_c = _extract_top(pred, "breed")
    age, age_c = _extract_top(pred, "age_group")
    edbu = pred.get("edbu_tokens", [])
    edbu_str = " ".join(str(x) for x in edbu) if edbu else "(yok)"

    lines = [
        f"Niyet / Aktivite: {ACTIVITY_TR.get(act, act)} ({act_c:.0%})",
        f"Duygu Durumu: {VALENCE_TR.get(val, val)} ({val_c:.0%}) | Enerji: {AROUSAL_TR.get(aro, aro)} ({aro_c:.0%})",
        f"Tahmini Ortam: {ENVIRONMENT_TR.get(env, env)} ({env_c:.0%})",
        f"Konuşmacı Profili: {BREED_TR.get(brd, brd)} ({brd_c:.0%}), {AGE_GROUP_TR.get(age, age)} ({age_c:.0%})",
        f"EDBU Fonetik Dizisi: {edbu_str}",
        (
            f"Özet Yorum: Bu köpek büyük olasılıkla **{ACTIVITY_TR.get(act, act)}** bağlamında, "
            f"**{VALENCE_TR.get(val, val)}** ve **{AROUSAL_TR.get(aro, aro)}** durumunda ses çıkarıyor."
        ),
    ]
    return "\n".join(lines)


def format_translation_en(pred: Mapping[str, object]) -> str:
    """Build a natural-language English interpretation summary from STT prediction."""
    act, act_c = _extract_top(pred, "activity")
    env, env_c = _extract_top(pred, "environment")
    aro, aro_c = _extract_top(pred, "arousal")
    val, val_c = _extract_top(pred, "valence")
    brd, brd_c = _extract_top(pred, "breed")
    age, age_c = _extract_top(pred, "age_group")
    edbu = pred.get("edbu_tokens", [])
    edbu_str = " ".join(str(x) for x in edbu) if edbu else "(none)"

    lines = [
        f"Intent / Activity: {act} ({act_c:.0%})",
        f"Emotion: {val} valence ({val_c:.0%}) | {aro} arousal ({aro_c:.0%})",
        f"Environment: {env} ({env_c:.0%})",
        f"Speaker Profile: {brd} ({brd_c:.0%}), {age} ({age_c:.0%})",
        f"EDBU Phonetic Sequence: {edbu_str}",
        (
            f"Summary: This vocalization most likely indicates **{act}** with "
            f"**{val}** valence and **{aro}** arousal."
        ),
    ]
    return "\n".join(lines)
