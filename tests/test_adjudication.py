"""An unread session or ambiguous decision must never default to acceptance."""
import pytest

from scripts.december.adjudicate import extract, FREEZE


def test_accepts_the_signed_group():
    text = (FREEZE/"adjudication-001-036.md").read_text(encoding="utf-8")
    decisions, groups = extract(text,1,36)
    assert len(decisions)==36 and decisions["pair003"]=="retain"
    assert groups["missing"]==["pair001","pair003","pair005"]
    assert groups["variants"]==["pair019"]


@pytest.mark.parametrize(("old","bad"),[
    ("| 002 |","| 001 |"), ("| 001 |","| 099 |"), ("| retain |","| pending |"),
    ("| None |","| 009 |"), ("| 006, 019 |","| 999 |"), ("| 006, 019 |","| 019, 019 |"),
])
def test_bad_ruling(old,bad):
    text = (FREEZE/"adjudication-001-036.md").read_text(encoding="utf-8")
    assert old in text
    with pytest.raises(ValueError):
        extract(text.replace(old,bad,1),1,36)
