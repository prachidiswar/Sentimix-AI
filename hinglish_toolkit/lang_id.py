"""
Word-Level Language Identification for Hinglish (Code-Mixed Hindi-English).
Tags each word token as 'HI' (Romanized Hindi), 'EN' (English), or 'UNIV' (Universal/Punctuation/Numbers/Emojis).
"""

import re
from typing import List, Tuple, Dict, Any
from hinglish_toolkit.resources.hinglish_lexicon import HINDI_ROMAN_WORDS, ENGLISH_COMMON_WORDS
from hinglish_toolkit.resources.slang_dict import SPELLING_VARIANTS, EMOJI_SENTIMENT


class LanguageIdentifier:
    """
    Identifies language tag for each token in code-mixed Hinglish text.
    Uses hybrid approach:
    1. Universal Pattern Classifier (numbers, URLs, punctuation, emojis)
    2. High-precision Lexicon Lookup
    3. Character N-gram Morphology Classifier
    4. Contextual Transition Smoothing
    """

    # Phonotactic & morphological n-grams characteristic of Romanized Hindi
    HI_AFFIXES = {
        "prefixes": ("bepar", "anpad", "be", "gair", "ap"),
        "suffixes": (
            "iya", "iye", "iyon", "ega", "egi", "enge", "aaye", "aayi", "aaya",
            "wala", "wali", "wale", "daar", "baaz", "giri", "pan", "panti",
            "kar", "karo", "unga", "ungi", "oge", "aoge", "ta", "ti", "te",
            "ne", "na", "raha", "rahi", "rahe"
        ),
        "char_ngrams": (
            "kh", "gh", "ch", "jh", "th", "dh", "bh", "sh", "ph",
            "aa", "ee", "oo", "gya", "gyi", "bye", "kya", "kyu", "nhi"
        )
    }

    # English characteristic suffixes and n-grams
    EN_AFFIXES = {
        "suffixes": (
            "tion", "sion", "ing", "ment", "able", "ible", "ness", "ful", "ous",
            "ity", "ally", "ed", "est", "ist", "ize", "ise", "less", "ship"
        ),
        "char_ngrams": (
            "ck", "wh", "ea", "oa", "ou", "ie", "tion", "ight", "augh"
        )
    }

    def __init__(self):
        self.hi_words = HINDI_ROMAN_WORDS
        self.en_words = ENGLISH_COMMON_WORDS
        self.spelling_variants = SPELLING_VARIANTS

    def _is_universal(self, token: str) -> bool:
        """Check if token is a universal entity (number, punctuation, emoji, URL, mention)."""
        # URLs & mentions
        if re.match(r"^(https?://|www\.|@|#)", token):
            return True
        # Numbers / currency / percentages
        if re.match(r"^[\$€£₹]?\d+([.,]\d+)?%?$", token):
            return True
        # Emojis or symbols
        if any(char in EMOJI_SENTIMENT for char in token):
            return True
        # Pure punctuation
        if re.match(r"^[^\w\s]+$", token):
            return True
        return False

    def _score_morphology(self, token: str) -> Tuple[float, float]:
        """Compute morphological affinity scores for Hindi vs English."""
        t = token.lower()
        hi_score = 0.0
        en_score = 0.0

        # Check suffixes
        for sfx in self.HI_AFFIXES["suffixes"]:
            if t.endswith(sfx) and len(t) > len(sfx) + 1:
                hi_score += 1.5
                break

        for sfx in self.EN_AFFIXES["suffixes"]:
            if t.endswith(sfx) and len(t) > len(sfx) + 1:
                en_score += 1.5
                break

        # Check characteristic character n-grams
        for ng in self.HI_AFFIXES["char_ngrams"]:
            if ng in t:
                hi_score += 0.8

        for ng in self.EN_AFFIXES["char_ngrams"]:
            if ng in t:
                en_score += 0.8

        # Vowel length & consonant clusters heuristics
        # Hindi romanized frequently has double vowels for long matras: aa, ee, oo
        if "aa" in t or "ee" in t or "oo" in t:
            hi_score += 0.6
        if re.search(r"[bcdfghjklmnpqrstvwxyz]{4,}", t):
            # Long English consonant clusters rarely match Hinglish phonetics
            en_score += 0.7

        return hi_score, en_score

    def predict_token(self, token: str) -> Dict[str, Any]:
        """Predict language tag for a single token."""
        if self._is_universal(token):
            return {"token": token, "tag": "UNIV", "confidence": 0.99}

        clean_token = re.sub(r"[^\w]", "", token).lower()
        if not clean_token:
            return {"token": token, "tag": "UNIV", "confidence": 0.99}

        # Check normalized spelling variants first
        if clean_token in self.spelling_variants:
            canonical = self.spelling_variants[clean_token]
            if canonical in self.hi_words:
                return {"token": token, "tag": "HI", "confidence": 0.95}

        # Exact lexicon check
        in_hi = clean_token in self.hi_words
        in_en = clean_token in self.en_words

        if in_hi and not in_en:
            return {"token": token, "tag": "HI", "confidence": 0.95}
        if in_en and not in_hi:
            return {"token": token, "tag": "EN", "confidence": 0.95}
        if in_hi and in_en:
            # Overlapping token (e.g., 'to', 'me', 'in', 'us') - default to context or English
            return {"token": token, "tag": "EN", "confidence": 0.60}

        # Morphology and n-gram scoring
        hi_score, en_score = self._score_morphology(clean_token)

        if hi_score > en_score:
            conf = min(0.92, 0.55 + (hi_score - en_score) * 0.15)
            return {"token": token, "tag": "HI", "confidence": round(conf, 2)}
        elif en_score > hi_score:
            conf = min(0.92, 0.55 + (en_score - hi_score) * 0.15)
            return {"token": token, "tag": "EN", "confidence": round(conf, 2)}

        # Default fallback: short vowels / ending in vowel typically Hindi in colloquial text
        if re.search(r"[aeiou]$", clean_token) and len(clean_token) <= 4:
            return {"token": token, "tag": "HI", "confidence": 0.58}

        return {"token": token, "tag": "EN", "confidence": 0.55}

    def predict(self, text: str) -> List[Dict[str, Any]]:
        """
        Tokenizes text and returns word-level language identification tags.
        Applies contextual smoothing for code-mixed boundary consistency.
        """
        # Split keeping punctuation attached or separated
        tokens = re.findall(r"\w+|[^\w\s]", text, re.UNICODE)
        results = [self.predict_token(tok) for tok in tokens]

        # Context smoothing pass: if a low-confidence token is flanked by two matching tags
        for i in range(1, len(results) - 1):
            curr = results[i]
            prev_tag = results[i - 1]["tag"]
            next_tag = results[i + 1]["tag"]

            if curr["tag"] != "UNIV" and curr["confidence"] < 0.70:
                if prev_tag == next_tag and prev_tag in ("HI", "EN"):
                    results[i]["tag"] = prev_tag
                    results[i]["confidence"] = 0.75

        return results

    def get_summary(self, text: str) -> Dict[str, Any]:
        """Provides token breakdown, percentages, and overall code-mix ratio."""
        tokens = self.predict(text)
        total_words = [t for t in tokens if t["tag"] in ("HI", "EN")]
        hi_count = sum(1 for t in tokens if t["tag"] == "HI")
        en_count = sum(1 for t in tokens if t["tag"] == "EN")
        univ_count = sum(1 for t in tokens if t["tag"] == "UNIV")

        total = len(tokens) or 1
        word_total = len(total_words) or 1

        hi_ratio = round((hi_count / word_total) * 100, 1)
        en_ratio = round((en_count / word_total) * 100, 1)

        if hi_ratio > 75:
            mix_type = "predominantly_hindi"
        elif en_ratio > 75:
            mix_type = "predominantly_english"
        else:
            mix_type = "balanced_code_mixed"

        return {
            "tokens": tokens,
            "counts": {"HI": hi_count, "EN": en_count, "UNIV": univ_count, "total": total},
            "percentages": {"HI": hi_ratio, "EN": en_ratio},
            "classification": mix_type
        }
