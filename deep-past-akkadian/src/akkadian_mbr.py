"""Standalone Akkadian preprocessing, Old Assyrian post-processing (FIX-1~7),
and a sentence-level MBR proxy with an explicit v6.3 compatibility mode.

Zero heavy runtime dependencies: uses ``sacrebleu`` when installed and falls
back cleanly to a pure-Python sentence BLEU + chrF++ scorer for offline CPU
unit tests.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from statistics import median

# ---------------------------------------------------------------------------
# 1. Preprocessing (Transliteration normalization)
# ---------------------------------------------------------------------------

_V2 = re.compile(r"([aAeEiIuU])(?:2|₂)")
_V3 = re.compile(r"([aAeEiIuU])(?:3|₃)")
_ACUTE = str.maketrans(
    {"a": "á", "e": "é", "i": "í", "u": "ú", "A": "Á", "E": "É", "I": "Í", "U": "Ú"}
)
_GRAVE = str.maketrans(
    {"a": "à", "e": "è", "i": "ì", "u": "ù", "A": "À", "E": "È", "I": "Ì", "U": "Ù"}
)

_ALLOWED_FRACS = [
    (1 / 6, "0.16666"),
    (1 / 4, "0.25"),
    (1 / 3, "0.33333"),
    (1 / 2, "0.5"),
    (2 / 3, "0.66666"),
    (3 / 4, "0.75"),
    (5 / 6, "0.83333"),
]
_FRAC_TOL = 2e-3
_FLOAT_RE = re.compile(r"(?<![\w/])(\d+\.\d{4,})(?![\w/])")
_WS_RE = re.compile(r"\s+")

_GAP_UNIFIED_RE = re.compile(
    r"<\s*big[\s_\-]*gap\s*>|<\s*gap\s*>|\bbig[\s_\-]*gap\b"
    r"|\bx(?:\s+x)+\b|\.{3,}|…+|\[\.+\]|\[\s*x\s*\]|\(\s*x\s*\)"
    r"|(?<!\w)x{2,}(?!\w)|(?<!\w)x(?!\w)"
    r"|\(\s*large\s+break\s*\)|\(\s*break\s*\)|\(\s*\d+\s+broken\s+lines?\s*\)",
    re.I,
)

_CHAR_TRANS = str.maketrans(
    {
        "ḫ": "h",
        "Ḫ": "H",
        "ʾ": "",
        "₀": "0",
        "₁": "1",
        "₂": "2",
        "₃": "3",
        "₄": "4",
        "₅": "5",
        "₆": "6",
        "₇": "7",
        "₈": "8",
        "₉": "9",
        "—": "-",
        "–": "-",
    }
)
_SUB_X = "ₓ"
_UNICODE_UPPER = r"A-ZŠṬṢḪ\u00C0-\u00D6\u00D8-\u00DE\u0160\u1E00-\u1EFF"
_UNICODE_LOWER = r"a-zšṭṣḫ\u00E0-\u00F6\u00F8-\u00FF\u0161\u1E01-\u1EFF"
_DET_UPPER_RE = re.compile(r"\(([" + _UNICODE_UPPER + r"0-9]{1,6})\)")
_DET_LOWER_RE = re.compile(r"\(([" + _UNICODE_LOWER + r"]{1,4})\)")
_PN_RE = re.compile(r"\bPN\b")
_KUBABBAR_RE = re.compile(r"KÙ\.B\.")
_EXACT_FRAC_RE = re.compile(
    r"(?<![\w/.])0\.(?:8333|6666|3333|1666|625|75|25|5)(?![\w/]|\.\d)"
)
_EXACT_FRAC_MAP = {
    "0.8333": "⅚",
    "0.6666": "⅔",
    "0.3333": "⅓",
    "0.1666": "⅙",
    "0.625": "⅝",
    "0.75": "¾",
    "0.25": "¼",
    "0.5": "½",
}


def _ascii_to_diacritics(s: str) -> str:
    s = s.replace("sz", "š").replace("SZ", "Š")
    s = s.replace("s,", "ṣ").replace("S,", "Ṣ")
    s = s.replace("t,", "ṭ").replace("T,", "Ṭ")
    s = _V2.sub(lambda m: m.group(1).translate(_ACUTE), s)
    s = _V3.sub(lambda m: m.group(1).translate(_GRAVE), s)
    return s


def _canon_decimal(x: float) -> str:
    ip = int(math.floor(x + 1e-12))
    frac = x - ip
    best = min(_ALLOWED_FRACS, key=lambda t: abs(frac - t[0]))
    if abs(frac - best[0]) <= _FRAC_TOL:
        dec = best[1]
        if ip == 0:
            return dec
        return f"{ip}{dec[1:]}" if dec.startswith("0.") else f"{ip}+{dec}"
    return f"{x:.5f}".rstrip("0").rstrip(".")


def _frac_repl(match: re.Match) -> str:
    return _EXACT_FRAC_MAP[match.group(0)]


def _normalize_decimals(text: str) -> str:
    # Normalize whole decimals first so substrings like 0.5 inside 10.5 or 0.555 are untouched.
    def normalize(match: re.Match) -> str:
        raw = match.group(1)
        return raw if raw in _EXACT_FRAC_MAP else _canon_decimal(float(raw))

    text = _FLOAT_RE.sub(normalize, text)
    return _EXACT_FRAC_RE.sub(_frac_repl, text)


class OptimizedPreprocessor:
    """Normalize Old Assyrian Akkadian transliterations for ByT5 input."""

    def preprocess_one(self, text: str | None) -> str:
        s = "" if text is None else str(text)
        s = _ascii_to_diacritics(s)
        s = _DET_UPPER_RE.sub(r"\1", s)
        s = _DET_LOWER_RE.sub(r"{\1}", s)
        s = _GAP_UNIFIED_RE.sub("<gap>", s)
        s = s.translate(_CHAR_TRANS)
        s = s.replace(_SUB_X, "")
        s = _KUBABBAR_RE.sub("KÙ.BABBAR", s)
        s = _normalize_decimals(s)
        s = _WS_RE.sub(" ", s).strip()
        return s

    def preprocess_batch(self, texts: Iterable[str | None]) -> list[str]:
        return [self.preprocess_one(t) for t in texts]


# ---------------------------------------------------------------------------
# 2. Old Assyrian Domain Post-Processing (FIX-1 ~ FIX-7)
# ---------------------------------------------------------------------------

_SOFT_GRAM_RE = re.compile(
    r"\(\s*(?:fem|plur|pl|sing|singular|plural|\?|\!)"
    r"(?:\.\s*(?:plur|plural|sing|singular))?\.?\s*[^)]*\)",
    re.I,
)
_BARE_GRAM_RE = re.compile(r"(?<!\w)(?:fem|sing|pl|plural)\.?(?!\w)\s*", re.I)
_UNCERTAIN_RE = re.compile(r"\(\?\)")
_CURLY_DQ_RE = re.compile("[\u201c\u201d]")
_CURLY_SQ_RE = re.compile("[\u2018\u2019]")
_MONTH_RE = re.compile(r"\bMonth\s+(XII|XI|X|IX|VIII|VII|VI|V|IV|III|II|I)\b", re.I)
_ROMAN2INT = {
    "I": 1,
    "II": 2,
    "III": 3,
    "IV": 4,
    "V": 5,
    "VI": 6,
    "VII": 7,
    "VIII": 8,
    "IX": 9,
    "X": 10,
    "XI": 11,
    "XII": 12,
}
_REPEAT_WORD_RE = re.compile(r"\b(\w+)(?:\s+\1\b)+")
_REPEAT_PUNCT_RE = re.compile(r"([.,])\1+")
_PUNCT_SPACE_RE = re.compile(r"\s+([.,:])")
_FORBIDDEN_TRANS = str.maketrans("", "", "——<>⌈⌉⌋⌊[]+ʾ;")

# FIX-1: lookbehind boundary prevents breaking normal hyphenated words
_COMMODITY_RE = re.compile(r"(?<=\s)-(gold|tax|textiles)\b")
_COMMODITY_REPL = {
    "gold": "pašallum gold",
    "tax": "šadduātum tax",
    "textiles": "kutānum textiles",
}

# FIX-2: 1 shekel = 180 grains => 1/12 = 15 grains, 5/12 = ⅓ + 15 grains, 7/12 = ½ + 15 grains
_SHEKEL_TWELFTHS_RE = re.compile(
    r"(?<![\w/.])(?:(?P<whole>\d+)\s+)?(?P<num>11|7|5|1)\s*/\s*12\s*"
    r"(?:(?P<paren>\(shekels?\))|\bshekels?\b)",
    re.I,
)

# FIX-4: remove lexical slash-alternatives while strictly preserving numeric fractions
_SLASH_ALT_RE = re.compile(r"(?<![0-9/])\s+/\s+(?![0-9])\S+")
_STRAY_MARKS_RE = re.compile(r"<<[^>]*>>|<(?!gap\b)[^>]*>")
_EXTRA_STRAY_RE = re.compile(r"(?<!\w)(?:\.\.+|xx+)(?!\w)")
_MULTI_GAP_RE = re.compile(r"<gap>(?:\s*<gap>)+")
_GAP_PRE_SPACE_RE = re.compile(r"(?<=[\w.,:;!?)])(?=<gap>)")
_GAP_POST_SPACE_RE = re.compile(r"(?<=<gap>)(?=[\w(])")
_HACEK_TRANS = str.maketrans({"ḫ": "h", "Ḫ": "H"})


def _commodity_repl(match: re.Match) -> str:
    return _COMMODITY_REPL[match.group(1)]


def _format_shekel_twelfths(match: re.Match) -> str:
    whole_raw = match.group("whole")
    whole = int(whole_raw) if whole_raw is not None else None
    frac = Fraction(int(match.group("num")), 12)
    paren = match.group("paren") is not None

    if whole == 0 or (paren and frac != Fraction(1, 12)):
        return match.group(0)

    if frac == Fraction(11, 12):
        # Known competition rule applies only to "5 11/12 shekels"; preserve other 11/12 forms.
        return "6 shekels less 15 grains" if whole == 5 else match.group(0)

    if frac == Fraction(1, 12):
        if whole is None:
            return "15 grains"
        unit = "shekel" if whole == 1 else "shekels"
        return f"{whole} {unit} 15 grains"

    if frac == Fraction(5, 12):
        if whole is None:
            return "⅓ shekel 15 grains"
        return f"{whole} ⅓ shekels 15 grains"

    if frac == Fraction(7, 12):
        if whole is None:
            return "½ shekel 15 grains"
        return f"{whole} ½ shekels 15 grains"

    return match.group(0)


def _month_repl(match: re.Match) -> str:
    return f"Month {_ROMAN2INT.get(match.group(1).upper(), match.group(1))}"


class OldAssyrianPostprocessor:
    """Apply all 7 Old Assyrian domain post-processing fixes (FIX-1~7)."""

    def __init__(self, ngram_dedup_max: int = 4) -> None:
        if type(ngram_dedup_max) is not int or ngram_dedup_max < 0:
            raise ValueError("ngram_dedup_max must be a non-negative integer")
        self.ngram_dedup_max = ngram_dedup_max
        self._ngram_patterns = [
            re.compile(r"\b((?:\w+\s+){" + str(n - 1) + r"}\w+)(?:\s+\1\b)+")
            for n in range(ngram_dedup_max, 1, -1)
        ]

    def postprocess_one(self, translation: str | None) -> str:
        s = "" if translation is None else str(translation)
        # Resolve Roman months before _GAP_UNIFIED_RE so "Month X" becomes "Month 10"
        # rather than "Month <gap>", while standalone "x" still normalizes to "<gap>".
        s = _MONTH_RE.sub(_month_repl, s)
        s = _GAP_UNIFIED_RE.sub("<gap>", s)
        s = _PN_RE.sub("<gap>", s)
        s = _COMMODITY_RE.sub(_commodity_repl, s)
        s = _SHEKEL_TWELFTHS_RE.sub(_format_shekel_twelfths, s)
        s = _normalize_decimals(s)
        s = _SOFT_GRAM_RE.sub(" ", s)
        s = _BARE_GRAM_RE.sub(" ", s)
        s = _UNCERTAIN_RE.sub("", s)
        s = _STRAY_MARKS_RE.sub("", s)
        s = _EXTRA_STRAY_RE.sub("", s)
        s = _SLASH_ALT_RE.sub("", s)
        # FIX-3: normalize curly quotes to ASCII instead of deleting them
        s = _CURLY_DQ_RE.sub('"', s)
        s = _CURLY_SQ_RE.sub("'", s)
        # FIX-5: protect <gap> via sentinel before stripping forbidden markup, then
        # separate <gap> only from adjacent word/bracket boundaries (never inside quotes).
        s = _MULTI_GAP_RE.sub("<gap>", s)
        s = s.replace("<gap>", "\x00GAP\x00")
        s = s.translate(_FORBIDDEN_TRANS)
        s = s.replace("\x00GAP\x00", "<gap>")
        s = _MULTI_GAP_RE.sub("<gap>", s)
        s = _GAP_PRE_SPACE_RE.sub(" ", s)
        s = _GAP_POST_SPACE_RE.sub(" ", s)
        # FIX-6: unify ḫ/Ḫ -> h/H
        s = s.translate(_HACEK_TRANS)
        # FIX-7: collapse 1..ngram_dedup_max consecutive repetitions
        if self.ngram_dedup_max:
            s = _REPEAT_WORD_RE.sub(r"\1", s)
        for pat in self._ngram_patterns:
            s = pat.sub(r"\1", s)
        s = _PUNCT_SPACE_RE.sub(r"\1", s)
        s = _REPEAT_PUNCT_RE.sub(r"\1", s)
        return _WS_RE.sub(" ", s).strip()

    def postprocess_batch(self, translations: Iterable[str | None]) -> list[str]:
        return [self.postprocess_one(t) for t in translations]


# ---------------------------------------------------------------------------
# 3. Metric-Aligned Geometric-Mean MBR Selector
# ---------------------------------------------------------------------------


def _pure_sentence_bleu(hyp: str, ref: str, max_n: int = 4) -> float:
    """Lightweight smoothed sentence BLEU (0..100) fallback when sacrebleu is absent."""
    h_toks = hyp.split()
    r_toks = ref.split()
    if not h_toks or not r_toks:
        return 0.0
    eff_n = min(max_n, len(h_toks), len(r_toks))
    log_prec = 0.0
    for n in range(1, eff_n + 1):
        h_ngrams = Counter(tuple(h_toks[i : i + n]) for i in range(len(h_toks) - n + 1))
        r_ngrams = Counter(tuple(r_toks[i : i + n]) for i in range(len(r_toks) - n + 1))
        overlap = sum((h_ngrams & r_ngrams).values())
        total = max(1, sum(h_ngrams.values()))
        prec = (overlap + 1.0) / (total + 1.0) if n > 1 else (overlap / total)
        if prec <= 0.0:
            return 0.0
        log_prec += math.log(prec) / eff_n
    bp = (
        1.0 if len(h_toks) >= len(r_toks) else math.exp(1.0 - len(r_toks) / len(h_toks))
    )
    return 100.0 * bp * math.exp(log_prec)


def _pure_sentence_chrfpp(
    hyp: str, ref: str, char_order: int = 6, word_order: int = 2, beta: float = 2.0
) -> float:
    """Lightweight chrF++ (0..100) fallback when sacrebleu is absent."""
    if not hyp or not ref:
        return 0.0
    h_chars = "".join(hyp.split())
    r_chars = "".join(ref.split())
    h_words = hyp.split()
    r_words = ref.split()

    def _avg_pr(seq_h, seq_r, max_ord: int):
        precs, recs = [], []
        for n in range(1, max_ord + 1):
            if len(seq_h) < n or len(seq_r) < n:
                continue
            ch = Counter(seq_h[i : i + n] for i in range(len(seq_h) - n + 1))
            cr = Counter(seq_r[i : i + n] for i in range(len(seq_r) - n + 1))
            ov = sum((ch & cr).values())
            precs.append(ov / max(1, sum(ch.values())))
            recs.append(ov / max(1, sum(cr.values())))
        return precs, recs

    c_p, c_r = _avg_pr(h_chars, r_chars, char_order)
    w_p, w_r = _avg_pr(tuple(h_words), tuple(r_words), word_order)
    all_p = c_p + w_p
    all_r = c_r + w_r
    if not all_p or not all_r:
        return 0.0
    avg_p = sum(all_p) / len(all_p)
    avg_r = sum(all_r) / len(all_r)
    if avg_p == 0.0 and avg_r == 0.0:
        return 0.0
    b2 = beta * beta
    return 100.0 * (1.0 + b2) * avg_p * avg_r / (b2 * avg_p + avg_r)


@dataclass(frozen=True)
class Selection:
    candidates: tuple[str, ...]
    scores: tuple[float, ...]
    winner: str
    zero_pairs: int
    pairs: int


class GeometricMBRSelector:
    """Sentence-level consensus proxy, not a corpus metric. Ties keep the first candidate.

    The default ``v6.3`` zero_policy gives ``0.5 * max(BLEU, chrF++)`` when one
    component is zero. Set ``zero_policy="strict"`` for an unmodified geometric mean.
    """

    def __init__(
        self,
        pool_cap: int = 32,
        length_ratio_filter: float = 3.0,
        chrf_tiebreaker_w: float = 0.0,
        bleu_fn: Callable[[str, str], float] | None = None,
        chrf_fn: Callable[[str, str], float] | None = None,
        *,
        zero_policy: str = "v6.3",
    ) -> None:
        if zero_policy not in {"v6.3", "strict"}:
            raise ValueError("zero_policy must be 'strict' or 'v6.3'")
        if type(pool_cap) is not int or pool_cap < 0:
            raise ValueError(
                "pool_cap must be a non-negative integer (0 disables the cap)"
            )
        if (
            isinstance(length_ratio_filter, bool)
            or not math.isfinite(length_ratio_filter)
            or length_ratio_filter < 1
        ):
            raise ValueError("length_ratio_filter must be finite and >= 1")
        if (
            isinstance(chrf_tiebreaker_w, bool)
            or not math.isfinite(chrf_tiebreaker_w)
            or not 0 <= chrf_tiebreaker_w <= 1
        ):
            raise ValueError("chrf_tiebreaker_w must be between 0 and 1")
        if (bleu_fn is None) != (chrf_fn is None):
            raise ValueError("provide both custom scorers or neither")
        self.zero_policy = zero_policy
        self.pool_cap = pool_cap
        self.length_ratio_filter = length_ratio_filter
        self.chrf_tiebreaker_w = chrf_tiebreaker_w

        if bleu_fn is not None and chrf_fn is not None:
            self._bleu_fn = bleu_fn
            self._chrf_fn = chrf_fn
            self.backend = "custom"
        else:
            try:
                import sacrebleu

                chrf_metric = sacrebleu.metrics.CHRF(word_order=2)
                bleu_metric = sacrebleu.metrics.BLEU(effective_order=True)
                self._chrf_fn = lambda a, b: float(
                    chrf_metric.sentence_score(a, [b]).score
                )
                self._bleu_fn = lambda a, b: float(
                    bleu_metric.sentence_score(a, [b]).score
                )
                self.backend = "sacrebleu"
            except ImportError:
                self._chrf_fn = _pure_sentence_chrfpp
                self._bleu_fn = _pure_sentence_bleu
                self.backend = "pure_python"

    def _pair(self, hyp: str, ref: str) -> tuple[float, bool]:
        if not hyp or not ref:
            return 0.0, True
        c = self._chrf_fn(hyp, ref)
        b = self._bleu_fn(hyp, ref)
        if not (0 <= b <= 100.000001 and 0 <= c <= 100.000001):
            raise ValueError("expected finite sentence scores in [0, 100]")
        zero = c == 0 or b == 0
        geom = (
            max(c, b) * 0.5 if zero and self.zero_policy == "v6.3" else math.sqrt(c * b)
        )
        w = self.chrf_tiebreaker_w
        return (1 - w) * geom + w * c, zero

    def pairwise_utility(self, hyp: str, ref: str) -> float:
        return self._pair(hyp, ref)[0]

    def length_filter(self, candidates: Sequence[str]) -> list[str]:
        if len(candidates) <= 2:
            return list(candidates)
        lengths = [len(c.split()) for c in candidates]
        med = float(median(lengths))
        if med < 1.0:
            return list(candidates)
        lo = med / self.length_ratio_filter
        hi = med * self.length_ratio_filter
        kept = [c for c, ln in zip(candidates, lengths) if lo <= ln <= hi]
        return kept if kept else list(candidates)

    @staticmethod
    def deduplicate(candidates: Iterable[str | None]) -> list[str]:
        seen, out = set(), []
        for item in candidates:
            if item is None:
                continue
            s = str(item).strip()
            if s and s not in seen:
                seen.add(s)
                out.append(s)
        return out

    def select(self, candidates: Iterable[str | None]) -> Selection:
        cands = self.deduplicate(candidates)
        if self.pool_cap:
            cands = cands[: self.pool_cap]
        cands = self.length_filter(cands)
        n = len(cands)
        scores = []
        zero_pairs = 0
        # Both BLEU and chrF++ can be asymmetric; evaluate all directed pairs.
        for i, hyp in enumerate(cands):
            total = 0.0
            for j, ref in enumerate(cands):
                if i != j:
                    utility, zero = self._pair(hyp, ref)
                    total += utility
                    zero_pairs += int(zero)
            scores.append(total / max(1, n - 1))
        winner = cands[scores.index(max(scores))] if scores else ""
        return Selection(tuple(cands), tuple(scores), winner, zero_pairs, n * (n - 1))

    def pick(self, candidates: Iterable[str | None]) -> str:
        return self.select(candidates).winner
