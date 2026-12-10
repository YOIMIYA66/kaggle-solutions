"""Standalone Akkadian preprocessing, Old Assyrian post-processing (FIX-1~7),
and metric-aligned Geometric-Mean MBR selector extracted from v6.3.

Zero heavy runtime dependencies: uses ``sacrebleu`` when installed and falls
back cleanly to a pure-Python sentence BLEU + chrF++ scorer for offline CPU
unit tests.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from statistics import median
from typing import Callable, Iterable, List, Optional, Sequence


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
    r"0\.8333|0\.6666|0\.3333|0\.1666|0\.625|0\.75|0\.25|0\.5"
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


class OptimizedPreprocessor:
    """Normalize Old Assyrian Akkadian transliterations for ByT5 input."""

    def preprocess_one(self, text: Optional[str]) -> str:
        s = "" if text is None else str(text)
        s = _ascii_to_diacritics(s)
        s = _DET_UPPER_RE.sub(r"\1", s)
        s = _DET_LOWER_RE.sub(r"{\1}", s)
        s = _GAP_UNIFIED_RE.sub("<gap>", s)
        s = s.translate(_CHAR_TRANS)
        s = s.replace(_SUB_X, "")
        s = _KUBABBAR_RE.sub("KÙ.BABBAR", s)
        s = _EXACT_FRAC_RE.sub(_frac_repl, s)
        s = _FLOAT_RE.sub(lambda m: _canon_decimal(float(m.group(1))), s)
        s = _WS_RE.sub(" ", s).strip()
        return s

    def preprocess_batch(self, texts: Iterable[Optional[str]]) -> List[str]:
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
_MONTH_RE = re.compile(
    r"\bMonth\s+(XII|XI|X|IX|VIII|VII|VI|V|IV|III|II|I)\b", re.I
)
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

# FIX-2: 1 shekel = 180 grains => 5/12 shekel = 4/12 + 1/12 = ⅓ shekel 15 grains
_SHEKEL_REPLS = [
    (re.compile(r"5\s+11\s*/\s*12\s+shekels?", re.I), "6 shekels less 15 grains"),
    (re.compile(r"5\s*/\s*12\s+shekels?", re.I), "⅓ shekel 15 grains"),
    (re.compile(r"7\s*/\s*12\s+shekels?", re.I), "½ shekel 15 grains"),
    (re.compile(r"1\s*/\s*12\s*(?:\(shekel\)|\bshekel)?", re.I), "15 grains"),
]

# FIX-4: remove lexical slash-alternatives while strictly preserving numeric fractions
_SLASH_ALT_RE = re.compile(r"(?<![0-9/])\s+/\s+(?![0-9])\S+")
_STRAY_MARKS_RE = re.compile(r"<<[^>]*>>|<(?!gap\b)[^>]*>")
_EXTRA_STRAY_RE = re.compile(r"(?<!\w)(?:\.\.+|xx+)(?!\w)")
_MULTI_GAP_RE = re.compile(r"(?:<gap>\s*){2,}")
_HACEK_TRANS = str.maketrans({"ḫ": "h", "Ḫ": "H"})


def _commodity_repl(match: re.Match) -> str:
    return _COMMODITY_REPL[match.group(1)]


def _month_repl(match: re.Match) -> str:
    return f"Month {_ROMAN2INT.get(match.group(1).upper(), match.group(1))}"


class OldAssyrianPostprocessor:
    """Apply all 7 Old Assyrian domain post-processing fixes (FIX-1~7)."""

    def __init__(self, ngram_dedup_max: int = 4) -> None:
        self.ngram_dedup_max = ngram_dedup_max
        self._ngram_patterns = [
            re.compile(r"\b((?:\w+\s+){" + str(n - 1) + r"}\w+)(?:\s+\1\b)+")
            for n in range(ngram_dedup_max, 1, -1)
        ]

    def postprocess_one(self, translation: Optional[str]) -> str:
        s = "" if translation is None else str(translation)
        s = _GAP_UNIFIED_RE.sub("<gap>", s)
        s = _PN_RE.sub("<gap>", s)
        s = _COMMODITY_RE.sub(_commodity_repl, s)
        for pat, repl in _SHEKEL_REPLS:
            s = pat.sub(repl, s)
        s = _EXACT_FRAC_RE.sub(_frac_repl, s)
        s = _FLOAT_RE.sub(lambda m: _canon_decimal(float(m.group(1))), s)
        s = _SOFT_GRAM_RE.sub(" ", s)
        s = _BARE_GRAM_RE.sub(" ", s)
        s = _UNCERTAIN_RE.sub("", s)
        s = _STRAY_MARKS_RE.sub("", s)
        s = _EXTRA_STRAY_RE.sub("", s)
        s = _SLASH_ALT_RE.sub("", s)
        # FIX-3: normalize curly quotes to ASCII instead of deleting them
        s = _CURLY_DQ_RE.sub('"', s)
        s = _CURLY_SQ_RE.sub("'", s)
        s = _MONTH_RE.sub(_month_repl, s)
        # FIX-5: protect <gap> via sentinel before stripping forbidden markup
        s = _MULTI_GAP_RE.sub("<gap>", s)
        s = s.replace("<gap>", "\x00GAP\x00")
        s = s.translate(_FORBIDDEN_TRANS)
        s = s.replace("\x00GAP\x00", " <gap> ")
        s = _MULTI_GAP_RE.sub("<gap>", s)
        # FIX-6: unify ḫ/Ḫ -> h/H
        s = s.translate(_HACEK_TRANS)
        # FIX-7: collapse 1..ngram_dedup_max consecutive repetitions
        s = _REPEAT_WORD_RE.sub(r"\1", s)
        for pat in self._ngram_patterns:
            s = pat.sub(r"\1", s)
        s = _PUNCT_SPACE_RE.sub(r"\1", s)
        s = _REPEAT_PUNCT_RE.sub(r"\1", s)
        s = _WS_RE.sub(" ", s).strip()
        return s

    def postprocess_batch(self, translations: Iterable[Optional[str]]) -> List[str]:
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
    bp = 1.0 if len(h_toks) >= len(r_toks) else math.exp(1.0 - len(r_toks) / len(h_toks))
    return 100.0 * bp * math.exp(log_prec)


def _pure_sentence_chrfpp(hyp: str, ref: str, char_order: int = 6, word_order: int = 2, beta: float = 2.0) -> float:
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


class GeometricMBRSelector:
    """Metric-aligned pairwise MBR selector using √(BLEU × chrF++)."""

    def __init__(
        self,
        pool_cap: int = 32,
        length_ratio_filter: float = 3.0,
        chrf_tiebreaker_w: float = 0.0,
        bleu_fn: Optional[Callable[[str, str], float]] = None,
        chrf_fn: Optional[Callable[[str, str], float]] = None,
    ) -> None:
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
                self._chrf_fn = lambda a, b: float(chrf_metric.sentence_score(a, [b]).score)
                self._bleu_fn = lambda a, b: float(bleu_metric.sentence_score(a, [b]).score)
                self.backend = "sacrebleu"
            except ImportError:
                self._chrf_fn = _pure_sentence_chrfpp
                self._bleu_fn = _pure_sentence_bleu
                self.backend = "pure_python"

    def pairwise_utility(self, hyp: str, ref: str) -> float:
        if not hyp or not ref:
            return 0.0
        c = self._chrf_fn(hyp, ref)
        b = self._bleu_fn(hyp, ref)
        geom = math.sqrt(c * b) if (c > 0.0 and b > 0.0) else max(c, b) * 0.5
        return (1.0 - self.chrf_tiebreaker_w) * geom + self.chrf_tiebreaker_w * c

    def length_filter(self, candidates: Sequence[str]) -> List[str]:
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
    def deduplicate(candidates: Iterable[Optional[str]]) -> List[str]:
        seen, out = set(), []
        for item in candidates:
            if item is None:
                continue
            s = str(item).strip()
            if s and s not in seen:
                seen.add(s)
                out.append(s)
        return out

    def pick(self, candidates: Iterable[Optional[str]]) -> str:
        cands = self.deduplicate(candidates)
        if self.pool_cap:
            cands = cands[: self.pool_cap]
        cands = self.length_filter(cands)
        n = len(cands)
        if n == 0:
            return ""
        if n == 1:
            return cands[0]
        best_idx = 0
        best_score = -1.0
        for i in range(n):
            avg_u = sum(
                self.pairwise_utility(cands[i], cands[j]) for j in range(n) if j != i
            ) / (n - 1)
            if avg_u > best_score:
                best_score = avg_u
                best_idx = i
        return cands[best_idx]
