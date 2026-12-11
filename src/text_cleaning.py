"""Text cleaning for HumAID tweets.

Single source of truth for preprocessing. The same functions are used for
training (all models) and for the demo, so raw user input is cleaned exactly
like the training data.

Rules come from the EDA (Step 1.6):
- all models: unescape HTML entities, Unicode NFKC + straight quotes,
  strip leading retweet markers, mask user mentions, normalise URLs and
  whitespace; keep numbers and hashtag words;
- BiLSTM: GloVe-Twitter-style tokens (lowercase, <user>, <url>, <hashtag>,
  <number>), emojis converted to words, punctuation split into tokens;
- DistilBERT: light cleaning + emojis converted to words;
- BERTweet: light cleaning only (its tokenizer normalises users, URLs, emojis).
"""

import html
import re
import unicodedata

try:
    import emoji
except ImportError:  # emoji is only needed for demojize; installed in Colab via pip
    emoji = None

# ---------------------------------------------------------------- patterns
RT_PREFIX_RE = re.compile(r"^\s*RT\s+@\w+\s*:?\s*", flags=re.IGNORECASE)
MENTION_RE = re.compile(r"@\w+")
URL_RE = re.compile(r"(?:https?://|www\.)\S+", flags=re.IGNORECASE)
HASHTAG_RE = re.compile(r"#(\w+)")
NUMBER_RE = re.compile(r"(?<![\w<])\d+(?:[.,:]\d+)*(?![\w>])")
EMOJI_NAME_RE = re.compile(r":([a-z0-9_&\-]+):")
# Control chars, zero-width chars and emoji variation selectors (left over after NFKC, e.g. "‼️" -> "!!" + U+FE0F).
CONTROL_RE = re.compile(r"[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f​-‏︎️﻿]")
SPACE_RE = re.compile(r"\s+")

# Tokens for the BiLSTM: special tokens, words (with simple contractions), numbers, single symbols.
BILSTM_TOKEN_RE = re.compile(r"<\w+>|[a-z]+(?:'[a-z]+)?|\d+|[^\sa-z\d]")

QUOTE_MAP = str.maketrans({
    "‘": "'", "’": "'", "‚": "'", "‛": "'", "′": "'",
    "“": '"', "”": '"', "„": '"', "‟": '"', "″": '"',
    "–": "-", "—": "-", "…": "...",
})

USER_PLACEHOLDER = "@user"
URL_PLACEHOLDER = "http"


# ------------------------------------------------------------ shared steps
def _demojize(text: str) -> str:
    """Turn emojis into words: '😢' -> ' crying face '."""
    if emoji is None:
        raise ImportError("Install the 'emoji' package: pip install emoji")
    text = emoji.demojize(text, delimiters=(" :", ": "))
    return EMOJI_NAME_RE.sub(lambda m: " " + m.group(1).replace("_", " ").replace("-", " ") + " ", text)


def _squash_spaces(text: str) -> str:
    return SPACE_RE.sub(" ", text).strip()


def base_clean(text: str, demojize: bool = False) -> str:
    """Light cleaning shared by all models (keeps case, hashtags, numbers).

    With demojize=True, emojis are turned into words *before* Unicode
    normalisation, so emoji sequences are still intact when they are matched.
    """
    t = "" if text is None else str(text)
    t = html.unescape(html.unescape(t))          # twice: handles double-escaped '&amp;amp;'
    if demojize:
        t = _demojize(t)
    t = unicodedata.normalize("NFKC", t)
    t = t.translate(QUOTE_MAP)
    t = CONTROL_RE.sub(" ", t)
    while RT_PREFIX_RE.match(t):                 # 'RT @a: RT @b: text' -> 'text'
        t = RT_PREFIX_RE.sub("", t, count=1)
    t = URL_RE.sub(URL_PLACEHOLDER, t)
    t = MENTION_RE.sub(USER_PLACEHOLDER, t)
    return _squash_spaces(t)


# ------------------------------------------------------- model-specific API
def clean_for_bertweet(text: str) -> str:
    """BERTweet: light cleaning only; use the tokenizer with normalization=True."""
    return base_clean(text)


def clean_for_distilbert(text: str) -> str:
    """DistilBERT (uncased): light cleaning + emojis as words."""
    return base_clean(text, demojize=True)


def clean_for_bilstm(text: str) -> str:
    """BiLSTM: GloVe-Twitter-style normalisation; returns space-separated tokens."""
    t = base_clean(text, demojize=True).lower()
    t = t.replace(USER_PLACEHOLDER, " <user> ")
    t = re.sub(r"\bhttp\b", " <url> ", t)
    t = HASHTAG_RE.sub(lambda m: " <hashtag> " + m.group(1).replace("_", " ") + " ", t)
    t = NUMBER_RE.sub(" <number> ", t)
    return " ".join(BILSTM_TOKEN_RE.findall(t))


def tokenize_bilstm(text: str) -> list:
    """Tokens of an already cleaned BiLSTM string."""
    return text.split()


CLEANERS = {
    "bilstm": clean_for_bilstm,
    "distilbert": clean_for_distilbert,
    "bertweet": clean_for_bertweet,
}
