"""Compliance rules - same logic as the original Gemini system prompt, now in plain code."""
from config import CRITICAL_DISTANCE_M, CRITICAL_MIN_PEOPLE, SAFE_DISTANCE_M


def assess(person_count, mask_count, min_distance, safe=SAFE_DISTANCE_M,
           critical=CRITICAL_DISTANCE_M, density=CRITICAL_MIN_PEOPLE, strict=False):
    """Return 'Compliant' | 'Non-Compliant' | 'Critical'.

    Original rules:  Compliant = all masks on OR distance > safe
                     Non-Compliant = masks missing AND distance < safe
                     Critical = high density + nobody masked + very close contact
    strict=True also flags anyone without a mask even when they are far from others.
    """
    if person_count == 0:
        return "Compliant"
    missing = person_count - mask_count
    close = min_distance is not None and min_distance < safe
    violation = (missing > 0 or close) if strict else (missing > 0 and close)
    if not violation:
        return "Compliant"
    if (mask_count == 0 and min_distance is not None
            and min_distance < critical and person_count >= density):
        return "Critical"
    return "Non-Compliant"
