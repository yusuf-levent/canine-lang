"""Canonical labels, normalization rules, and Turkish/English interpretation helpers."""

from __future__ import annotations

import re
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


# --- InterPet4D Tri-Modal (Audio + RGB Video + 3D Skeleton) Interaction Behaviors ---

INTERACTION_BEHAVIOR_LABELS: List[str] = [
    "sit",
    "paw_shake",
    "lie_down",
    "turn_spin",
    "walk_follow",
    "stay_wait",
    "petting_affection",
    "call_approach",
    "stand_up",
    "jump_play",
]

INTERACTION_BEHAVIOR_TO_ID: Dict[str, int] = {
    lbl: i for i, lbl in enumerate(INTERACTION_BEHAVIOR_LABELS)
}

INTERACTION_BEHAVIOR_TR: Dict[str, str] = {
    "sit": "oturma (sit)",
    "paw_shake": "pati verme / çak (paw/high five)",
    "lie_down": "yatma / uzanma (lie down)",
    "turn_spin": "dönme / spin",
    "walk_follow": "yürüme / takip etme",
    "stay_wait": "bekleme / sabit durma (stay)",
    "petting_affection": "sevilme / okşama",
    "call_approach": "çağrıya gelme / yaklaşma",
    "stand_up": "ayağa kalkma",
    "jump_play": "zıplama / oyun",
}

_INTERPET_PATTERNS: List[tuple[str, re.Pattern[str]]] = [
    ("sit", re.compile(r"\b(sit|sits|sitting|seated|settles)\b", re.IGNORECASE)),
    ("paw_shake", re.compile(r"\b(paw|paws|high[\s-]?five|shake)\b", re.IGNORECASE)),
    ("lie_down", re.compile(r"\b(lie|lies|lying|lay|lays|down)\b", re.IGNORECASE)),
    ("turn_spin", re.compile(r"\b(turn|turns|turning|spin|spins|circle)\b", re.IGNORECASE)),
    ("walk_follow", re.compile(r"\b(walk|walks|walking|follow|follows|following|beside)\b", re.IGNORECASE)),
    ("stay_wait", re.compile(r"\b(stay|stays|staying|wait|waits|waiting|remain)\b", re.IGNORECASE)),
    ("petting_affection", re.compile(r"\b(pet|pets|petting|pat|pats|stroke|strokes|stroking|rub|rubs|hug|cuddle)\b", re.IGNORECASE)),
    ("call_approach", re.compile(r"\b(call|calls|calling|approach|approaches|come\s+over|beckon)\b", re.IGNORECASE)),
    ("stand_up", re.compile(r"\b(stand|stands|standing|get\s+up|rises)\b", re.IGNORECASE)),
    ("jump_play", re.compile(r"\b(jump|jumps|jumping|play|plays|playing|hop|hops)\b", re.IGNORECASE)),
]


def extract_interpet_behaviors(caption: object) -> List[str]:
    """Deterministically extract canonical InterPet4D behavior tags from an English caption."""
    if caption is None:
        return []
    text = str(caption).strip()
    if not text or text.lower() in {"nan", "none"}:
        return []
    found: List[str] = []
    for label, pattern in _INTERPET_PATTERNS:
        if pattern.search(text):
            found.append(label)
    return found


def format_multimodal_tr(
    mm_pred: Mapping[str, object],
    stt_pred: Optional[Mapping[str, object]] = None,
) -> str:
    """Format a Turkish interpretation combining Tri-Modal Audio+Vision+3D predictions and STT."""
    lines: List[str] = ["### 🧠 Çok Modlu (Ses + Görüntü + 3D İskelet) Analizi"]
    top_behaviors = mm_pred.get("top_behaviors", [])
    if isinstance(top_behaviors, list) and top_behaviors:
        formatted = [
            f"**{INTERACTION_BEHAVIOR_TR.get(str(b['label']), str(b['label']))}** ({float(b['prob']):.0%})"
            for b in top_behaviors[:4]
        ]
        lines.append("Tahmini Davranışlar: " + ", ".join(formatted))
    else:
        lines.append("Tahmini Davranışlar: belirgin davranış eşiği aşılmadı.")

    av_align = mm_pred.get("audio_vision_alignment")
    if av_align is not None:
        lines.append(f"Ses–Görüntü Hizalama Skoru (Cosine): `{float(av_align):.3f}`")

    dyn = mm_pred.get("predicted_dynamics")
    if isinstance(dyn, Mapping):
        spd = float(dyn.get("root_speed", 0.0))
        rot = float(dyn.get("rotation_energy", 0.0))
        vert = float(dyn.get("vertical_delta", 0.0))
        lines.append(
            f"Tahmini 3D Hareket Dinamiği: hız=`{spd:.3f}`, dönüş=`{rot:.3f}`, dikey_değişim=`{vert:+.3f}`"
        )

    modes = mm_pred.get("active_modalities", [])
    if modes:
        lines.append(f"Aktif Modlar: `{', '.join(str(m) for m in modes)}`")

    if stt_pred is not None and "summary_tr" in stt_pred:
        lines.append("\n### 🎙️ Ses (STT) Yorumu")
        lines.append(str(stt_pred["summary_tr"]))

    return "\n".join(lines)
