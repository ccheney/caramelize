"""Adaptive clause splitter, inline tone tag parser, and spoken-English normalizer."""

from __future__ import annotations

import re
from dataclasses import dataclass

import regex

from caramel_live.tts.tokenizer import STYLES

_TONE_TAG_RE = re.compile(
    r"\[\s*(?:tone\s*:\s*)?(normal|thinking|happy|excited|serious|shout)\s*\]\s*",
    re.IGNORECASE,
)
_PAUSE_TAG_RE = re.compile(r"<p:(?:200|500|900)>", re.IGNORECASE)
# Preserve comparisons like "5 < 10", "x < y" and "x <= 5". Keep a bare
# opening angle pending while it could still be part of a streamed cue.
_CONTROL_RE = re.compile(r"(?:\[|<(?!\s*(?:=|[+-]?\d)|\s+(?!p\b)[a-z]\b))[^\[\]<>]*[\]>]?", re.IGNORECASE)
_PARTIAL_ENTITY_RE = re.compile(r"&(?:l|lt|g|gt)?\Z", re.IGNORECASE)
_URL_RE = re.compile(r"\b(?:https?://|www\.)[^\s<>()]+", re.IGNORECASE)
_URL_TRAIL_PUNCT = ".,!?;:'\")"
_SHARP_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])([CF])#(?![A-Za-z0-9_#])")
_PLUSPLUS_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])([CcGg])\+\+(?![A-Za-z0-9_+])")
_SEMVER_RE = re.compile(r"\b(v)?(\d+(?:\.\d+){2,})\b", re.IGNORECASE)
_V_MINOR_RE = re.compile(r"\bv(\d+)\.(\d+)\b", re.IGNORECASE)
_V_MAJOR_RE = re.compile(r"\bv(\d+)\b")
_DICE_RE = re.compile(r"\b(\d{1,2})?[dD]([1-9]\d{0,3})(?:\s*([+-])\s*(\d{1,3}))?\b")
_CURRENCY_RE = re.compile(r"\$(\d[\d,]*)(?:\.(\d{1,2}))?([KkMmBb])?\b")
_TEMP_RE = re.compile(r"(?:(?<=^)|(?<=[\s(]))(-)?(\d[\d,]*(?:\.\d+)?)\s*°\s*([FCfc])?(?!\w)")
_PERCENT_RE = re.compile(r"\b(\d[\d,]*)(?:\.(\d+))?%")
_TIME_RE = re.compile(r"\b(\d{1,2}):(\d{2})(?:\s*(a\.?m\.?|p\.?m\.?))?(?!\w)", re.IGNORECASE)
_MIXED_FRAC_RE = re.compile(r"(?<![\w/])(\d+)\s+(\d{1,2})/(\d{1,2})(?![\w/])")
_FRAC_RE = re.compile(r"(?<![\w/])(\d{1,2})/(\d{1,2})(?![\w/])")
_TECH_UNIT_RE = re.compile(r"\b(\d[\d,]*(?:\.\d+)?)\s*(kHz|MHz|GHz|Hz|ms|KB|MB|GB|TB|fps)\b")
_ORDINAL_RE = re.compile(r"\b(\d+)(st|nd|rd|th)\b", re.IGNORECASE)
_NEG_DECIMAL_RE = re.compile(r"(?:(?<=^)|(?<=[\s(]))-(\d[\d,]*)\.(\d+)\b")
_NEG_INT_RE = re.compile(r"(?:(?<=^)|(?<=[\s(]))-(\d[\d,]*)\b")
_DECIMAL_RE = re.compile(r"\b(\d[\d,]*)\.(\d+)\b")
_INT_RE = re.compile(r"\b(\d[\d,]*)\b")
_BOUNDARY_RE = re.compile(r"""([.!?]+|[,;:…]|(?<=\s)[–—-])["”’'*_~`)]*(?:\s+|$)|\n\s*\n""")
# Initials and dotted abbreviations can arrive one period at a time. Titles
# without a second period need the same protection before a person's name.
_ABBREVIATION_RE = re.compile(
    r"\b(?:(?:[^\W\d_]\.)+|(?:mr|mrs|ms|dr|prof|sr|jr|st|mt|rev|capt|sgt|lt|gen|gov|vs|fig|no)\.)$",
    re.IGNORECASE,
)
_FORMAT_RE = re.compile(r'["“”*_~`#]+')
_SEPARATOR_RE = re.compile(r"[—–|•]+")
_SINGLE_QUOTE_RE = re.compile(r"(?P<open>(?<!\w)['‘](?=\S))|(?<=\S)['’](?!\w)")
# The Unicode Emoji property includes ordinary digits. Match keycaps explicitly
# and consume joiners, modifiers and invisible tag characters in flag sequences.
_EMOJI_RE = regex.compile(
    r"(?:[0-9#*]\uFE0F?\u20E3|[\p{Extended_Pictographic}\p{Regional_Indicator}\p{Emoji_Modifier}"
    r"\u200D\uFE0E\uFE0F\u20E3\U000E0020-\U000E007F])+"
)
# Keep the label or image description. Destinations can contain escaped or
# balanced parentheses, and can arrive separately from the closing bracket.
_LINK_RE = regex.compile(r"!?\[(?P<label>[^\[\]\r\n]*)\](?P<url>\((?:[^()\\]++|\\.|(?&url))*\))")
_BLOCK_RE = re.compile(
    r"""^[ \t]*(?:>[ \t]*)*        # indentation and quoted lines
    (?:
        (?:`{3,}|~{3,})[^`~\r\n]*(?=\r?$)  # code fence and optional language
      | [|:=*_\t -]{3,}(?=\r?$)            # horizontal rule or table divider
      | (?:\#{1,6}|[-+*]|\d{1,3}[.)])[ \t]+  # heading or list prefix
      | [-+*](?=\r?$)                        # bullet at a clause boundary
    )?""",
    re.MULTILINE | re.VERBOSE,
)
# Word limits alone do not bound long strings without spaces (URLs, pasted data).
_MAX_CLAUSE_CHARS = 256

_ONES = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
]
_TENS = [
    "",
    "",
    "twenty",
    "thirty",
    "forty",
    "fifty",
    "sixty",
    "seventy",
    "eighty",
    "ninety",
]
_ORDINAL_ONES = {
    "one": "first",
    "two": "second",
    "three": "third",
    "five": "fifth",
    "eight": "eighth",
    "nine": "ninth",
    "twelve": "twelfth",
}
_MAGNITUDE_SUFFIX = {"k": "thousand", "m": "million", "b": "billion"}
_PROPER_FRAC_DENOMS = frozenset({2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 20, 100})
_TECH_UNITS = {
    "Hz": ("hertz", "hertz"),
    "kHz": ("kilohertz", "kilohertz"),
    "MHz": ("megahertz", "megahertz"),
    "GHz": ("gigahertz", "gigahertz"),
    "ms": ("millisecond", "milliseconds"),
    "KB": ("kilobyte", "kilobytes"),
    "MB": ("megabyte", "megabytes"),
    "GB": ("gigabyte", "gigabytes"),
    "TB": ("terabyte", "terabytes"),
    "fps": ("frame per second", "frames per second"),
}


def _stash_urls(text: str) -> tuple[str, list[str]]:
    urls: list[str] = []

    def _repl(m: re.Match[str]) -> str:
        raw = m.group(0)
        core = raw.rstrip(_URL_TRAIL_PUNCT)
        trail = raw[len(core) :]
        if not core:
            return raw
        urls.append(core)
        return f"\x00U{len(urls) - 1}\x00{trail}"

    return _URL_RE.sub(_repl, text), urls


def _restore_tokens(text: str, prefix: str, items: list[str]) -> str:
    for idx, val in enumerate(items):
        text = text.replace(f"\x00{prefix}{idx}\x00", val)
    return text


def _spoken_number(num_str: str) -> str:
    clean = num_str.replace(",", "")
    if "." in clean:
        whole, frac = clean.split(".", 1)
        return f"{_int_to_words(int(whole))} point {_digits_spoken(frac)}"
    return _int_to_words(int(clean))


def _spoken_fraction(num: int, den: int) -> str | None:
    if den == 0:
        return None
    if num == 24 and den == 7:
        return "twenty four seven"
    if 1 <= num < den and den in _PROPER_FRAC_DENOMS:
        if den == 2:
            denom = "half" if num == 1 else "halves"
        elif den == 4:
            denom = "quarter" if num == 1 else "quarters"
        else:
            denom = _int_to_ordinal(den) + ("" if num == 1 else "s")
        return f"{_int_to_words(num)} {denom}"
    if num >= 1 and den >= 2:
        return f"{_int_to_words(num)} over {_int_to_words(den)}"
    return None


def _int_to_words(n: int) -> str:
    if n < 0:
        return "minus " + _int_to_words(-n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        t, r = divmod(n, 10)
        return _TENS[t] if r == 0 else f"{_TENS[t]} {_ONES[r]}"
    if n < 1000:
        h, r = divmod(n, 100)
        return f"{_ONES[h]} hundred" if r == 0 else f"{_ONES[h]} hundred {_int_to_words(r)}"
    parts: list[str] = []
    for scale, label in ((1_000_000_000, "billion"), (1_000_000, "million"), (1_000, "thousand")):
        if n >= scale:
            q, n = divmod(n, scale)
            parts.append(f"{_int_to_words(q)} {label}")
    if n > 0:
        parts.append(_int_to_words(n))
    return " ".join(parts)


def _int_to_ordinal(n: int) -> str:
    words = _int_to_words(n).split()
    last = words[-1]
    if last in _ORDINAL_ONES:
        words[-1] = _ORDINAL_ONES[last]
    elif last.endswith("y"):
        words[-1] = last[:-1] + "ieth"
    else:
        words[-1] = last + "th"
    return " ".join(words)


def _digits_spoken(digits: str) -> str:
    return " ".join(_ONES[int(ch)] for ch in digits)


_LT_RE = re.compile(r"&lt;", re.IGNORECASE)
_GT_RE = re.compile(r"&gt;", re.IGNORECASE)
_WORD_SPAN_RE = re.compile(r"\S+")
_HSPACE_RE = re.compile(r"[ \t]+")


def _decode_angles(text: str) -> str:
    if "&" not in text:
        return text
    return _GT_RE.sub(">", _LT_RE.sub("<", text))


def strip_control_tags(text: str) -> str:
    """Remove tone, pause, and stray bracket/angle markup from caption text."""
    return " ".join(_CONTROL_RE.sub(" ", _decode_angles(text)).split())


def _for_speech(text: str, in_quote: bool = False) -> tuple[str, bool]:
    """Remove markup only from the voice prompt. Keep captions and model output intact."""

    def single_quote(m: re.Match[str]) -> str:
        nonlocal in_quote
        if m["open"]:
            in_quote = True
            return " "
        # An apostrophe in "the dogs’ den" can also occur inside dialogue.
        if text[m.start() - 1] in "Ss":
            following = _SINGLE_QUOTE_RE.search(text, m.end())
            if not in_quote or (following and not following["open"]):
                return m[0]
        in_quote = False
        return " "

    text = _LINK_RE.sub(r"\g<label>", text)
    # Preserve valid Caramel-2 pause hints (<p:200>, <p:500>, <p:900>) and bare URLs while stripping other markup.
    pauses: list[str] = []

    def _stash_pause(m: re.Match[str]) -> str:
        pauses.append(m.group(0).lower())
        return f" \x00P{len(pauses) - 1}\x00 "

    text = _PAUSE_TAG_RE.sub(_stash_pause, _decode_angles(text))
    text, urls = _stash_urls(text)
    text = _SHARP_TOKEN_RE.sub(r"\1 sharp", text)
    text = _PLUSPLUS_TOKEN_RE.sub(r"\1 plus plus", text)
    text = _CONTROL_RE.sub(" ", text)
    text = _EMOJI_RE.sub(" ", text)
    text = _BLOCK_RE.sub("", text)
    text = _SINGLE_QUOTE_RE.sub(single_quote, text)
    # Markup can separate words. Join punctuation back to its preceding word.
    text = _SEPARATOR_RE.sub(" -- ", _FORMAT_RE.sub(" ", text)).replace("…", "...")
    result = ""
    separator = False
    for word in text.split():
        # Only standalone slashes are separators. Keep URLs and fractions intact.
        if word in ("--", "---", "/"):
            separator = True
            continue
        if result and word[0] not in ".,!?:;":
            result += ", " if separator and result[-1] not in ".,!?:;" else " "
        result += word
        separator = False
    result = _restore_tokens(result, "U", urls)
    result = _restore_tokens(result, "P", pauses)
    return result, in_quote


def normalize_spoken_text(text: str) -> str:
    """Clean formatting and turn numbers, times, and symbols into spoken English."""
    spoken, _ = _for_speech(text)
    return _normalize_numbers(spoken)


def _normalize_numbers(s: str) -> str:
    def _repl_semver(m: re.Match[str]) -> str:
        prefix = "version " if m.group(1) else ""
        parts = " point ".join(_int_to_words(int(part)) for part in m.group(2).split("."))
        return f"{prefix}{parts}"

    def _repl_v_minor(m: re.Match[str]) -> str:
        return f"version {_int_to_words(int(m.group(1)))} point {_int_to_words(int(m.group(2)))}"

    def _repl_v_major(m: re.Match[str]) -> str:
        return f"version {_int_to_words(int(m.group(1)))}"

    def _repl_dice(m: re.Match[str]) -> str:
        count = m.group(1)
        sides = int(m.group(2))
        sign = m.group(3)
        mod = m.group(4)
        base = f"{_int_to_words(int(count))} dee {_int_to_words(sides)}" if count else f"dee {_int_to_words(sides)}"
        if sign and mod:
            op = "plus" if sign == "+" else "minus"
            return f"{base} {op} {_int_to_words(int(mod))}"
        return base

    def _repl_currency(m: re.Match[str]) -> str:
        whole = int(m.group(1).replace(",", ""))
        cents_str = m.group(2)
        suffix = m.group(3)
        if suffix:
            mag = _MAGNITUDE_SUFFIX[suffix.lower()]
            if cents_str:
                return f"{_int_to_words(whole)} point {_digits_spoken(cents_str)} {mag} dollars"
            return f"{_int_to_words(whole)} {mag} dollars"
        unit = "dollar" if whole == 1 else "dollars"
        if cents_str:
            cents = int(cents_str.ljust(2, "0"))
            if cents == 0:
                return f"{_int_to_words(whole)} {unit}"
            c_unit = "cent" if cents == 1 else "cents"
            return f"{_int_to_words(whole)} {unit} and {_int_to_words(cents)} {c_unit}"
        return f"{_int_to_words(whole)} {unit}"

    def _repl_temp(m: re.Match[str]) -> str:
        neg = "minus " if m.group(1) else ""
        num_str = m.group(2)
        scale = m.group(3)
        deg = "degree" if (not neg and num_str == "1") else "degrees"
        spoken = f"{neg}{_spoken_number(num_str)} {deg}"
        if scale:
            unit = "Fahrenheit" if scale.lower() == "f" else "Celsius"
            return f"{spoken} {unit}"
        return spoken

    def _repl_percent(m: re.Match[str]) -> str:
        whole = int(m.group(1).replace(",", ""))
        frac = m.group(2)
        if frac:
            return f"{_int_to_words(whole)} point {_digits_spoken(frac)} percent"
        return f"{_int_to_words(whole)} percent"

    def _repl_time(m: re.Match[str]) -> str:
        hh = int(m.group(1))
        mm = int(m.group(2))
        ampm = m.group(3)
        if not ampm and m.group(1) == "00" and mm == 0:
            return "midnight"
        if mm == 0:
            base = f"{_int_to_words(hh)} o'clock" if not ampm else _int_to_words(hh)
        elif mm < 10:
            base = f"{_int_to_words(hh)} oh {_int_to_words(mm)}"
        else:
            base = f"{_int_to_words(hh)} {_int_to_words(mm)}"
        if ampm:
            spoken_ampm = "A M" if ampm[0].lower() == "a" else "P M"
            return f"{base} {spoken_ampm}"
        return base

    def _repl_mixed_frac(m: re.Match[str]) -> str:
        whole = int(m.group(1))
        num = int(m.group(2))
        den = int(m.group(3))
        if not (1 <= num < den and den in _PROPER_FRAC_DENOMS):
            return m.group(0)
        frac = _spoken_fraction(num, den)
        return f"{_int_to_words(whole)} and {frac}" if frac else m.group(0)

    def _repl_frac(m: re.Match[str]) -> str:
        frac = _spoken_fraction(int(m.group(1)), int(m.group(2)))
        return frac if frac is not None else m.group(0)

    def _repl_tech_unit(m: re.Match[str]) -> str:
        num_str = m.group(1)
        unit = m.group(2)
        singular, plural = _TECH_UNITS[unit]
        label = singular if num_str == "1" else plural
        return f"{_spoken_number(num_str)} {label}"

    def _repl_ordinal(m: re.Match[str]) -> str:
        return _int_to_ordinal(int(m.group(1)))

    def _repl_neg_decimal(m: re.Match[str]) -> str:
        whole = int(m.group(1).replace(",", ""))
        return f"minus {_int_to_words(whole)} point {_digits_spoken(m.group(2))}"

    def _repl_neg_int(m: re.Match[str]) -> str:
        val_str = m.group(1).replace(",", "")
        if len(val_str) > 9:
            return f"minus {_digits_spoken(val_str)}"
        return f"minus {_int_to_words(int(val_str))}"

    def _repl_decimal(m: re.Match[str]) -> str:
        whole = int(m.group(1).replace(",", ""))
        return f"{_int_to_words(whole)} point {_digits_spoken(m.group(2))}"

    def _repl_int(m: re.Match[str]) -> str:
        val_str = m.group(1).replace(",", "")
        if len(val_str) > 9:
            return _digits_spoken(val_str)
        val = int(val_str)
        # Pronounce years 1900..2099 naturally when 4 digits without commas.
        if "," not in m.group(1) and 1900 <= val <= 2099:
            hi, lo = divmod(val, 100)
            if lo == 0:
                return f"{_int_to_words(hi)} hundred"
            if lo < 10:
                return f"{_int_to_words(hi)} oh {_int_to_words(lo)}"
            return f"{_int_to_words(hi)} {_int_to_words(lo)}"
        return _int_to_words(val)

    pauses: list[str] = []

    def _stash_pause(m: re.Match[str]) -> str:
        pauses.append(m.group(0).lower())
        return f" \x00P{len(pauses) - 1}\x00 "

    s = _PAUSE_TAG_RE.sub(_stash_pause, s)
    s, urls = _stash_urls(s)
    s = _SHARP_TOKEN_RE.sub(r"\1 sharp", s)
    s = _PLUSPLUS_TOKEN_RE.sub(r"\1 plus plus", s)
    s = _SEMVER_RE.sub(_repl_semver, s)
    s = _V_MINOR_RE.sub(_repl_v_minor, s)
    s = _V_MAJOR_RE.sub(_repl_v_major, s)
    s = _DICE_RE.sub(_repl_dice, s)
    s = _CURRENCY_RE.sub(_repl_currency, s)
    s = _TEMP_RE.sub(_repl_temp, s)
    s = _PERCENT_RE.sub(_repl_percent, s)
    s = _TIME_RE.sub(_repl_time, s)
    s = _MIXED_FRAC_RE.sub(_repl_mixed_frac, s)
    s = _FRAC_RE.sub(_repl_frac, s)
    s = _TECH_UNIT_RE.sub(_repl_tech_unit, s)
    s = _ORDINAL_RE.sub(_repl_ordinal, s)
    s = _NEG_DECIMAL_RE.sub(_repl_neg_decimal, s)
    s = _NEG_INT_RE.sub(_repl_neg_int, s)
    s = _DECIMAL_RE.sub(_repl_decimal, s)
    s = _INT_RE.sub(_repl_int, s)
    s = s.replace("&", " and ")
    s = _restore_tokens(s, "U", urls)
    s = _restore_tokens(s, "P", pauses)
    return " ".join(s.split())


@dataclass(frozen=True)
class SpokenClause:
    clause_index: int
    display_text: str
    spoken_text: str
    style: str


class ClauseSplitter:
    """Splits streamed LLM text into low-latency Caramel-2 clauses.

    Prefer complete sentences, grouping short ones to avoid staccato narration.
    Tone changes always start a new clause. Only when a sentence outgrows the
    model budget do we backtrack to a phrase boundary near the target length.
    """

    def __init__(
        self,
        *,
        default_style: str = "normal",
        first_min_words: int = 4,
        first_max_words: int = 22,
        steady_min_words: int = 8,
        steady_max_words: int = 22,
        hard_max_words: int = 28,
        normalize_numbers: bool = True,
    ):
        self.default_style = default_style if default_style in STYLES else "normal"
        self.current_style = self.default_style
        self.first_min_words = first_min_words
        self.first_max_words = first_max_words
        self.steady_min_words = steady_min_words
        self.steady_max_words = steady_max_words
        self.hard_max_words = hard_max_words
        self.normalize_numbers = normalize_numbers

        self._buffer = ""
        self._partial_tag = ""
        self._in_single_quote = False
        self._clause_count = 0

    def reset(self, *, style: str | None = None) -> None:
        self._buffer = ""
        self._partial_tag = ""
        self._in_single_quote = False
        self._clause_count = 0
        self.current_style = style if (style and style in STYLES) else self.default_style

    def split_direct(self, text: str) -> list[SpokenClause]:
        """Keep a complete direct prompt together up to the normal model limit."""
        original_limits = self.first_min_words, self.first_max_words
        self.first_min_words = self.first_max_words = self.hard_max_words
        try:
            return self.feed(text) + self.flush()
        finally:
            self.first_min_words, self.first_max_words = original_limits

    def _emit(self, raw_chunk: str) -> SpokenClause | None:
        # Retain Markdown line boundaries for display and block-level parsing,
        # while hiding Caramel-2 pause markup from captions.
        display = _HSPACE_RE.sub(" ", _PAUSE_TAG_RE.sub(" ", raw_chunk)).strip()
        spoken, self._in_single_quote = _for_speech(raw_chunk, self._in_single_quote)
        if not any(c.isalnum() for c in _PAUSE_TAG_RE.sub("", spoken)):
            return None
        if self.normalize_numbers:
            spoken = _normalize_numbers(spoken)
        clause = SpokenClause(
            clause_index=self._clause_count,
            display_text=display,
            spoken_text=spoken,
            style=self.current_style,
        )
        self._clause_count += 1
        return clause

    def feed(self, delta: str) -> list[SpokenClause]:
        if not self._partial_tag and "[" not in delta and "<" not in delta and "&" not in delta:
            return self._feed_text(delta)

        # Parse controls before punctuation so a streamed tag never reaches
        # the caption or becomes a sequence of spoken words.
        text = _decode_angles(self._partial_tag + delta)
        self._partial_tag = ""
        emitted: list[SpokenClause] = []
        cursor = 0
        for match in _CONTROL_RE.finditer(text):
            if match.start() < cursor:  # Already consumed inside a link destination.
                continue
            emitted.extend(self._feed_text(text[cursor : match.start()]))
            cursor = match.end()
            tag = match.group()
            if tag[-1] not in "]>":
                if cursor == len(text):
                    self._partial_tag = tag
                continue
            tone = _TONE_TAG_RE.fullmatch(tag)
            if tag.startswith("[") and tag.endswith("]") and not (tone and ":" in tag):
                link = _LINK_RE.match(text, match.start(), partial=True)
                if link is not None:
                    if link.partial:
                        self._partial_tag = text[match.start() :]
                        return emitted
                    cursor = link.end()
                    emitted.extend(self._feed_text(link.group()))
                    continue
            if tone and tone.group(1).lower() != self.current_style:
                emitted.extend(self._flush_text())
                self.current_style = tone.group(1).lower()
            elif _PAUSE_TAG_RE.fullmatch(tag):
                self._buffer += f" {tag.lower()} "
            else:
                # Discard stray markup and stage directions without joining words.
                self._buffer += " "
        tail = text[cursor:]
        # An encoded opening bracket can arrive as "&", "lt", ";". Inside an
        # incomplete tag the entire suffix has already been buffered above.
        if partial := _PARTIAL_ENTITY_RE.search(tail):
            self._partial_tag = partial.group()
            tail = tail[: partial.start()]
        emitted.extend(self._feed_text(tail))
        return emitted

    def _feed_text(self, delta: str) -> list[SpokenClause]:
        if not delta:
            return []
        self._buffer += delta
        # A standalone punctuation token often has a continuation ("...", "?!",
        # or a closing quote). Wait one delta in that case. A complete sentence
        # arriving together can start synthesis immediately.
        if len(delta) == 1 and delta in ".?!" and len(self._buffer) <= _MAX_CLAUSE_CHARS:
            return []
        emitted: list[SpokenClause] = []

        while True:
            is_first = self._clause_count == 0
            min_w = self.first_min_words if is_first else self.steady_min_words
            max_w = self.first_max_words if is_first else self.steady_max_words
            split_idx = self._find_split_index(self._buffer, min_w, max_w)
            if split_idx is None:
                break

            head = self._buffer[:split_idx]
            self._buffer = self._buffer[split_idx:].lstrip()
            clause = self._emit(head)
            if clause is not None:
                emitted.append(clause)

        return emitted

    def flush(self) -> list[SpokenClause]:
        if self._partial_tag.startswith("&"):
            self._buffer += self._partial_tag
        self._partial_tag = ""
        emitted = self._flush_text()
        self._in_single_quote = False
        return emitted

    def _flush_text(self) -> list[SpokenClause]:
        # _feed_text already applied the hard limits.
        clause = self._emit(self._buffer)
        self._buffer = ""
        return [clause] if clause else []

    def _find_split_index(self, buf: str, min_w: int, max_w: int) -> int | None:
        limit = min(len(buf), _MAX_CLAUSE_CHARS)
        # Mask non-spoken prefixes without moving offsets in the original
        # caption. Otherwise a list bullet can become the last word of a clause.
        if "\n" in buf:
            buf = _BLOCK_RE.sub(lambda m: " " * len(m[0]), buf)
        if "](" in buf:
            # A destination can exceed the speech length limit on its own.
            # Keep it attached to its label so it never becomes a spoken URL.
            for link in _LINK_RE.finditer(buf):
                start, end = link.span()
                if start < limit < end:
                    limit = start or end
                buf = buf[:start] + "x" * (end - start) + buf[end:]
        if len(buf) > limit:
            space = buf.rfind(" ", 1, limit + 1)
            if space >= 0:
                limit = space

        cap = self.hard_max_words
        words = list(_WORD_SPAN_RE.finditer(buf[:limit]))
        if len(words) > cap:
            limit = words[cap - 1].end()

        # A comma is a useful fallback for an overlong sentence, not a reason
        # to break up every item in a list or separate dialogue from narration.
        sentence = None
        pauses: list[tuple[int, int]] = []
        for m in _BOUNDARY_RE.finditer(buf, 0, limit):
            end = m.end()
            punctuation = m[1]
            if punctuation is None:  # paragraph break
                return end
            if punctuation == "." and _ABBREVIATION_RE.search(buf, 0, m.end(1)):
                continue
            if end == len(buf) and not buf[-1].isspace():
                if punctuation == "!" and m.start() and buf[m.start() - 1].isspace():
                    continue  # Could introduce an image description.
                # A streamed 5:30, 3.14 or 1,000 can still be incomplete. Keep
                # dialogue punctuation together with a following closing quote.
                if punctuation in (".", ":", ",") and m.start() and buf[m.start() - 1].isdigit():
                    continue
                token = buf.rsplit(maxsplit=1)[-1]
                if punctuation == ":" or "/" in token or "@" in token:
                    continue
                # Start speaking a plain first sentence immediately. Later
                # clauses can close a quote or emphasis from an earlier clause.
                if self._clause_count or _FORMAT_RE.search(buf) or _SINGLE_QUOTE_RE.search(buf):
                    continue
            count = len(buf[:end].split())
            if punctuation not in (",", "…", "..", "...", "-", "–", "—"):
                if count >= min_w:
                    return end
                sentence = end
            elif count >= min(4, min_w):
                pauses.append((count, end))

        if limit == len(buf):
            return None
        if sentence is not None:
            return sentence
        if pauses:
            return min(pauses, key=lambda p: abs(p[0] - max_w))[1]
        # Leave several words for the next phrase instead of orphaning the
        # final word of a sentence just over the model's hard limit.
        if len(words) > cap:
            return words[min(max_w, cap) - 1].end()
        return limit
