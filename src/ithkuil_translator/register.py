"""Official New Ithkuil Register adjuncts (Grammar Chapter 8.3).

Register is a phrase-level category indicating the mode of personal
communication of a word or sentence (default = NRR narrative, unmarked).
A non-default register is shown by a specialized adjunct placed at the START
of the registered word/phrase, followed by a counterpart adjunct placed
immediately AFTER it to mark the end of the registered speech.

    Register          Initial adjunct   Final adjunct
    NRR narrative     (unmarked)        (unmarked)
    DSV discursive    ha                hai
    PNT parenthetical he                hei
    SPF specificative hi                hiu
    EXM exemplific.   ho                hoi
    CGT cogitant      hu                hui
    END carrier-end   (unmarked)        h

The final adjunct is optional: a non-narrative register clause may instead be
pronounced with low pitch on its last word (see Grammar Sec. 2 & 8.3). "END"
is the carrier-end marker closing a term/phrase governed by the carrier.
"""
from __future__ import annotations

# register code -> (initial adjunct, final adjunct); None means unmarked.
REGISTER_ADJUNCTS: dict[str, tuple[str | None, str | None]] = {
    "NRR": (None, None),
    "DSV": ("ha", "hai"),
    "PNT": ("he", "hei"),
    "SPF": ("hi", "hiu"),
    "EXM": ("ho", "hoi"),
    "CGT": ("hu", "hui"),
    "END": (None, "h"),
}


def _v(x) -> str:
    return x.value if hasattr(x, "value") else str(x)


def register_adjuncts(register) -> tuple[str | None, str | None]:
    """Return ``(initial_adjunct, final_adjunct)`` for an official Register value."""
    return REGISTER_ADJUNCTS[_v(register)]


def wrap_register(words, register) -> list[str]:
    """Surround a clause's words with the official Register adjuncts.

    NRR (the default register) adds nothing, so the output is byte-for-byte
    unchanged for the default case.
    """
    initial, final = register_adjuncts(register)
    out = [str(w) for w in words]
    if initial:
        out.insert(0, initial)
    if final:
        out.append(final)
    return out
