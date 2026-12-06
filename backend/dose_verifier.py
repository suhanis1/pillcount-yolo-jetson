"""
PillCount-Rx: dose scheduler and Rule 4 (dose match).

check_dose("Take 1 tablet BID after meals", "morning", detected_count=1)
"""
import math

try:                                    # works as `backend.dose_verifier` ...
    from .sig_parser import parse_sig
except ImportError:                     # ... and when run as a script from backend/
    from sig_parser import parse_sig

SLOTS = ["morning", "noon", "evening", "bedtime"]
MEAL_TEXT = {"before": "before meals", "with": "with meals/food", "after": "after meals"}


def expected_count(schedule, slot):
    """Pills (objects the detector should see) for a time slot; None if no dose then."""
    if slot not in schedule["slots"]:
        return None
    return math.ceil(schedule["dose_qty"])      # a half tablet appears as 1 object


def daily_schedule(schedule):
    """Rows for a table in the frontend."""
    return [{"slot": s, "pills": expected_count(schedule, s)} for s in schedule["slots"]]


def verify_dose(schedule, slot, detected_count):
    """Rule 4: does the counted number of pills match the dose for this slot?"""
    if not schedule["slots"]:
        return False, None, "Could not parse a dosing schedule from the instruction."
    exp = expected_count(schedule, slot)
    if exp is None:
        return (False, 0, f"No dose is scheduled for '{slot}'. "
                          f"Scheduled slots: {', '.join(schedule['slots'])}.")
    if detected_count == exp:
        return True, exp, f"PASS: {detected_count} pill(s) detected, {exp} expected for {slot}."
    diff = detected_count - exp
    word = "too many" if diff > 0 else "too few"
    return (False, exp,
            f"FAIL: {detected_count} pill(s) detected, {exp} expected for {slot} "
            f"({abs(diff)} {word}).")


def check_dose(sig_text, slot, detected_count, method="rule"):
    schedule = parse_sig(sig_text, method)
    passed, exp, msg = verify_dose(schedule, slot, detected_count)
    return {
        "rule4_pass": passed,
        "message": msg,
        "slot": slot,
        "expected_count": exp,
        "detected_count": detected_count,
        "meal_note": MEAL_TEXT.get(schedule["meal"]),
        "duration_days": schedule["duration_days"],
        "daily_schedule": daily_schedule(schedule),
        "schedule": schedule,
    }
