"""Case-preserving Cyrillic -> Latin transliteration (ISO-9-like; official Latin for srp/mkd).

    >>> transliterate("Москва и Щёлково", "rus")
    'Moskva i Ščjolkovo'
    >>> transliterate("Ђорђе Његош", "srp")
    'Đorđe Njegoš'
"""
from __future__ import annotations

BASE = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "jo", "ж": "ž",
    "з": "z", "и": "i", "й": "j", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o",
    "п": "p", "р": "r", "с": "s", "т": "t", "у": "u", "ф": "f", "х": "h", "ц": "c",
    "ч": "č", "ш": "š", "щ": "šč", "ъ": "", "ы": "y", "ь": "", "э": "è", "ю": "ju",
    "я": "ja",
    # other Cyrillic languages, to cover stray characters
    "і": "i", "ї": "ji", "є": "je", "ґ": "g", "ў": "ŭ",
    "ђ": "đ", "ћ": "ć", "џ": "dž", "љ": "lj", "њ": "nj", "ј": "j",
    "ѓ": "ǵ", "ќ": "ḱ", "ѕ": "dz",
}

OVERRIDES = {
    "rus": {},
    "ukr": {"г": "h", "и": "y", "е": "e", "є": "je", "щ": "šč", "ь": ""},
    "bel": {"г": "h", "е": "je", "ё": "jo", "э": "e", "ў": "ŭ", "ь": ""},
    "bul": {"ъ": "ă", "щ": "št", "ь": "j", "ю": "ju", "я": "ja"},
    "srp": {"ђ": "đ", "ћ": "ć", "џ": "dž", "љ": "lj", "њ": "nj", "ј": "j", "х": "h", "ц": "c"},
    "mkd": {"ѓ": "ǵ", "ќ": "ḱ", "ѕ": "dz", "џ": "dž", "љ": "lj", "њ": "nj", "ј": "j", "ш": "š", "ж": "ž"},
}

CYRILLIC_LANGS = set(OVERRIDES)


def _table(lang: str) -> dict:
    table = dict(BASE)
    table.update(OVERRIDES.get(lang, {}))
    return table


_TABLES = {lang: _table(lang) for lang in list(OVERRIDES) + [None]}


def transliterate(text: str, lang: str | None = None) -> str:
    """All-caps words stay all-caps ("ЩИ" -> "ŠČI")."""
    table = _TABLES.get(lang, _TABLES[None])
    out = []
    n = len(text)
    for i, ch in enumerate(text):
        low = ch.lower()
        if low not in table:
            out.append(ch)
            continue
        lat = table[low]
        if ch != low and lat:   # upper case
            nxt = text[i + 1] if i + 1 < n else ""
            prv = text[i - 1] if i > 0 else ""
            all_caps = (nxt.isalpha() and nxt.isupper()) or (prv.isalpha() and prv.isupper() and not nxt.isalpha())
            lat = lat.upper() if all_caps else lat[0].upper() + lat[1:]
        out.append(lat)
    return "".join(out)


if __name__ == "__main__":
    import doctest
    doctest.testmod(verbose=False)
    for lang, s in [("rus", "Москва и Щёлково, СССР"), ("ukr", "Київ і Харків"), ("bel", "Беларусь, Гомель"),
                    ("bul", "България, щастие"), ("srp", "Ђорђе Његош, Београд"), ("mkd", "Скопје, Ѓорче Петров")]:
        print(f"{lang}: {s}  ->  {transliterate(s, lang)}")
