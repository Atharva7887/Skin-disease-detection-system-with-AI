"""Deterministic red-flag detection from patient-reported intake data.

Every rule is a plain Python predicate on ``PatientIntake`` fields.
The LLM is never involved in deciding red flags.
"""
from __future__ import annotations

import re
from typing import Callable, Iterable

from .state import PatientIntake

# ---------------------------------------------------------------------------
# Red-flag rules
# ---------------------------------------------------------------------------
# Each entry: (human-readable description, predicate on PatientIntake).
# If the predicate returns True the description is added to the red-flag list.

RED_FLAG_RULES: list[tuple[str, Callable[[PatientIntake], bool]]] = [
    (
        "Rapid growth or change reported",
        lambda i: i.evolution in ("growing", "changing"),
    ),
    (
        "Bleeding or oozing reported",
        lambda i: i.symptoms is not None and "bleeding" in i.symptoms,
    ),
    (
        # Label states what is actually checked. Behaviour unchanged pending clinician review
        # (docs/CLINICAL_REVIEW.md, R3): it also fires when evolution is unknown or skipped.
        "Present for 4+ weeks and not reported as stable",
        lambda i: (
            i.duration_weeks is not None
            and i.duration_weeks >= 4
            and i.evolution != "stable"
        ),
    ),
    (
        "New pain reported",
        lambda i: i.symptoms is not None and "pain" in i.symptoms,
    ),
    (
        "Itching with change",
        lambda i: (
            i.symptoms is not None
            and "itching" in i.symptoms
            and i.evolution in ("growing", "changing")
        ),
    ),
    (
        "New lesion after age 50",
        lambda i: (
            i.age_band in ("50_64", "65_plus")
            and i.duration_weeks is not None
            and i.duration_weeks <= 12
        ),
    ),
    (
        # NOTE: currently never fires: no intake question collects visual_descriptors (CLINICAL_REVIEW.md, R7).
        "Multiple colours or irregular border described",
        lambda i: bool(
            i.visual_descriptors
            and {"multiple_colours", "irregular_border"} & set(i.visual_descriptors)
        ),
    ),
]

# The message shown immediately when any red flag fires.
RED_FLAG_URGENT_MESSAGE = (
    "Based on what you've described, we recommend you arrange "
    "an in-person dermatology visit soon."
)


def check_red_flags(intake: PatientIntake) -> list[str]:
    """Return a list of red-flag descriptions that apply to *intake*.

    Returns an empty list when nothing is flagged.
    """
    return [desc for desc, test in RED_FLAG_RULES if test(intake)]


# ---------------------------------------------------------------------------
# Keyword floor on the user's own words
# ---------------------------------------------------------------------------
# The rules above read ``PatientIntake``, which is filled in by an LLM (or by the chips). If the extraction misses
# "it started bleeding last week", those rules never see it. This floor scans the raw text the user typed and adds a
# flag on a keyword match, whatever the extraction produced. It can only ADD flags (safety rule 3), so a false match
# costs a false alarm, never a missed referral.
#
# Each entry: (category, flag text, pattern, negatable). The category matches the intake rule that covers the same
# finding, so a flag the intake rules already raised is not repeated. A negatable match is skipped when a negation
# ("no", "not", "never", "without", "...n't") appears in the three words before it: "no bleeding", "it hasn't changed".
_NEGATION = re.compile(r"\b(no|not|never|without|none|nothing|nor|hasnt|hadnt|isnt|wasnt|doesnt|didnt|dont|wont|cant|havent|arent|werent)\b|n't\b", re.I)

KEYWORD_RULES: list[tuple[str, str, re.Pattern, bool]] = [
    ("bleeding", "Bleeding or oozing mentioned in your own words",
     re.compile(r"\b(bleed(s|ing)?|bled|blood(y)?|ooz(e|es|ed|ing)|weep(s|ing)?|discharg(e|es|ing))\b", re.I), True),
    ("growth", "Growth or change mentioned in your own words",
     re.compile(r"\b(grow(s|ing|n)?|grew|getting (bigger|larger|darker|wider)|chang(e|es|ed|ing)|spread(s|ing)?|enlarg\w*)\b", re.I), True),
    ("nonhealing", "A sore that is not healing mentioned in your own words",
     re.compile(r"\b(won'?t|doesn'?t|does not|will not|not|never|hasn'?t|has not)\s+(\w+\s+)?heal\w*|\bnon-?healing\b|\bulcer\w*|\bopen sore\b|\bcrust\w*|\bscab\w*", re.I), False),
    ("pain", "Pain mentioned in your own words",
     re.compile(r"\b(pain(ful)?|hurt(s|ing)?|tender|sting(s|ing)?)\b", re.I), True),
    ("colour_border", "Multiple colours or an irregular border mentioned in your own words",
     re.compile(r"\b(multi-?colou?r\w*|(several|different|many|two|three) colou?rs|irregular|jagged|uneven (edge|border)s?|blurry (edge|border)s?)\b", re.I), True),
]

# intake-rule flag text -> keyword category it already covers
_COVERED_BY_INTAKE = {
    "Rapid growth or change reported": "growth",
    "Bleeding or oozing reported": "bleeding",
    "New pain reported": "pain",
    "Multiple colours or irregular border described": "colour_border",
}


def _negated(text: str, start: int) -> bool:
    before = re.findall(r"[\w']+", text[:start])[-3:]
    return bool(_NEGATION.search(" ".join(before)))


def keyword_red_flags(texts: Iterable[str], already: Iterable[str] = ()) -> list[str]:
    """Flags from keywords in the user's own messages, skipping categories the intake rules already flagged."""
    covered = {_COVERED_BY_INTAKE[f] for f in already if f in _COVERED_BY_INTAKE}
    out = []
    for category, flag, pattern, negatable in KEYWORD_RULES:
        if category in covered:
            continue
        for text in texts:
            if any(not (negatable and _negated(text, m.start())) for m in pattern.finditer(text)):
                out.append(flag)
                break
    return out
