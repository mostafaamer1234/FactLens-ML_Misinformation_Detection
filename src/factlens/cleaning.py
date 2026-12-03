"""Remove cues that identify the *publisher* rather than the *content*.

In the ISOT / Kaggle data every REAL article is a Reuters wire story and every FAKE
article comes from a handful of partisan sites. Anything that fingerprints the source
(datelines, credit lines, embed markup, even quote characters) lets a classifier
score ~99% without reading the story. This module strips or normalises those cues,
and the *same* function runs in training and in serving.

Version 2 differs from the legacy ``text_cleaning.strip_artifacts`` in three ways:

1. Title and body are cleaned separately. The legacy pattern ``^.{0,120}?\\(reuters\\)``
   ran over ``title + " " + body`` and so deleted the *headline* of ~94% of REAL
   articles (the title sits before the dateline) while leaving FAKE headlines intact,
   a new class asymmetry introduced by the fix itself.
2. Typography is normalised: curly quotes (50% of REAL, 0% of FAKE), non-breaking
   spaces (REAL only), apostrophes (FAKE text has them stripped by its scraper:
   ``don t``) and sentences glued by the scraper (``enough.Photo``, 84% of FAKE).
3. More outlet markup: generic capital-letter datelines, tweet-embed signatures,
   title tags such as ``(VIDEO)`` / ``WATCH:`` / ``Factbox:``, attribution words
   (``via``, ``h/t``) and Reuters' Trump-tweet boilerplate.

It is still a blocklist: it removes the cues we measured (see ``factlens.leakage``),
not writing style in general.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

CLEANING_VERSION = "2.2"

_TYPOGRAPHY = str.maketrans(
    {
        "‘": "'", "’": "'", "‛": "'", "′": "'", "`": "'",
        "“": '"', "”": '"', "‟": '"', "″": '"',
        "–": "-", "—": "-", "−": "-",
        " ": " ", " ": " ", " ": " ", "​": " ", "﻿": " ",
    }
)

# Patterns applied to article bodies (and to pasted text at serving time).
_BODY_PATTERNS = [
    # "WASHINGTON (Reuters) - ", "SEATTLE/WASHINGTON (Reuters) - " at the start of a line
    r"^[^\n]{0,120}?\((?:reuters|ap|afp|associated press|bloomberg)\)\s*-\s*",
    # generic capital-letter dateline without an agency: "NEW YORK - ", "LONDON, ENGLAND - "
    # (case-sensitive: only ALL-CAPS place names count as a dateline)
    r"(?-i:^\s*[A-Z][A-Z.'&/]+(?:[ ,]+[A-Z][A-Z.'&/]*){0,4}\s+-\s+)",
    # Reuters boilerplate on its Trump-tweet factboxes
    r"the following statements\s+were posted to the verified twitter accounts of u\.s\. president"
    r"\s+donald trump,?\s*@realdonaldtrump\s+and\s+@potus\.?",
    r"the opinions expressed are his own\.?",
    r"reuters has not edited the statements or confirmed their accuracy\.?",
    r"\(bullet points are converted from[^)]*\)",
    # tweet embeds: "- Donald J. Trump (@realDonaldTrump) June 5, 2017"
    # (the leading dash is often missing in FAKE embeds: "... Donald J. Trump (@realDonaldTrump) December 31, 2017")
    r"(?-i:(?:-\s*)?[A-Z][\w.]*(?:\s+[A-Z][\w.]*){0,3}\s*\(@\w+\)\s*[A-Z][a-z]+\s+\d{1,2},\s*\d{4})",
    # image / photo credits and outlet signatures
    r"featured image[^.\n]*",
    r"(?:photo|image|screenshot|screen capture|video screenshot)s?\s+(?:by|via|credit|courtesy of)[^.\n]*",
    r"getty images",
    r"21st century wire",
    r"\bsource link\s*:?",
    r"\b(?:read more|continue reading|h/t|hat tip)\s*:?[^.\n]{0,80}",
    r"pic\.twitter\.com/\S+",
    r"https?://\S+",
    r"\bwww\.\S+",
    # bare links without a scheme: "bit.ly/2xyz", "breitbart.com/big-government/..."
    r"\b(?:[a-z0-9-]+\.)+(?:ly|com|org|net|gov|co|us|info|io|me)/\S*",
    r"@\w+",
    r"\breuters\b",
    r"\bvia\b",
    # bracketed media tags anywhere: "(VIDEO)", "[IMAGES]", "(GRAPHIC IMAGES)", "(TWEETS)"
    r"[\(\[]\s*(?:video|videos|image|images|photo|photos|graphic[^)\]]{0,20}|tweet|tweets|screenshots?|watch|audio|details|breaking)\s*[\)\]]",
]
_BODY = re.compile("|".join(f"(?:{p})" for p in _BODY_PATTERNS), re.IGNORECASE | re.MULTILINE)

# Title-only markup: leading tags that outlets use as house style.
_TITLE_TAGS = re.compile(
    r"^\s*(?:breaking|watch|just in|exclusive|factbox|update|wow|boom|must see|video)\s*[:!\-|]+\s*",
    re.IGNORECASE,
)

_GLUED_SENTENCE = re.compile(r"([a-z0-9\)\"])([.!?])([A-Z])")
# "December 31, 2017Trump said": a year glued to the next sentence (20% of FAKE, ~0% of REAL)
_GLUED_YEAR = re.compile(r"(\b(?:19|20)\d{2})([A-Z][a-z])")
_APOSTROPHE = re.compile(r"'")
_WHITESPACE = re.compile(r"\s+")
# leftovers such as ". ." or ": -" after a cue was cut out of a sentence
_STRAY_PUNCT = re.compile(r"(?:\s*[.:;,\-|]){2,}\s*")


def _normalise_typography(text: str) -> str:
    text = text.translate(_TYPOGRAPHY)
    # FAKE text lost its apostrophes upstream ("don t", "Trump s"); remove them everywhere
    # so both classes tokenise the same way.
    text = _APOSTROPHE.sub(" ", text)
    # The FAKE scraper glued sentences together ("enough.Photo by"); split them.
    text = _GLUED_YEAR.sub(r"\1 \2", text)
    return _GLUED_SENTENCE.sub(r"\1\2 \3", text)


def clean_text(text: object) -> str:
    """Clean one free-text string (an article body or a pasted article)."""
    if text is None:
        return ""
    text = _normalise_typography(str(text))
    # apply twice: removing one cue can expose a dateline at the new line start
    text = _BODY.sub(" ", text)
    text = _BODY.sub(" ", text)
    text = _STRAY_PUNCT.sub(lambda m: ". " if "." in m.group(0) else " ", text)
    return _WHITESPACE.sub(" ", text).strip(" .:;,-|")


def clean_title(title: object) -> str:
    if title is None:
        return ""
    title = _normalise_typography(str(title)).strip()
    title = _TITLE_TAGS.sub("", title)
    return clean_text(title)


def build_document(title: object, text: object) -> str:
    """The exact string the model sees: cleaned title, a separator, cleaned body."""
    t, b = clean_title(title), clean_text(text)
    if t and b:
        return f"{t}. {b}"
    return t or b


def build_documents(titles: Iterable[object], texts: Iterable[object]) -> list[str]:
    return [build_document(t, b) for t, b in zip(titles, texts, strict=True)]


def raw_document(title: object, text: object) -> str:
    """The uncleaned baseline used by the 'before' experiments (original setup)."""
    return f"{'' if title is None else title} {'' if text is None else text}".strip()
