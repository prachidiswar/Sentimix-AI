"""
Bidirectional Transliteration Engine: Roman Hindi (Hinglish) <-> Devanagari Script.
Converts phonetic Roman Hindi to Devanagari and Devanagari to Roman Hindi.
"""

import re
from typing import Dict, Any


class Transliterater:
    """
    Phonetic rule-based transliterator between Romanized Hindi and Devanagari.
    Handles independent vowels, dependent matras, consonants, conjuncts, and halant logic.
    """

    # Multi-character mappings checked first (greedy match)
    CONSONANT_MAP = [
        ("chh", "छ"), ("ch", "च"), ("kh", "ख"), ("gh", "घ"), ("jh", "झ"),
        ("th", "थ"), ("dh", "ध"), ("bh", "भ"), ("sh", "श"), ("ph", "फ"),
        ("wh", "व"), ("gy", "ज्ञ"), ("tr", "त्र"), ("k", "क"), ("g", "ग"),
        ("j", "ज"), ("t", "त"), ("d", "द"), ("n", "न"), ("p", "प"),
        ("b", "ब"), ("m", "म"), ("y", "य"), ("r", "र"), ("l", "ल"),
        ("v", "व"), ("w", "व"), ("s", "स"), ("h", "ह"), ("z", "ज़"),
        ("f", "फ़"), ("q", "क़"), ("x", "क्स")
    ]

    INDEPENDENT_VOWELS = [
        ("aaa", "आ"), ("aa", "आ"), ("ai", "ऐ"), ("au", "औ"), ("ee", "ई"),
        ("oo", "ऊ"), ("a", "अ"), ("i", "इ"), ("u", "उ"), ("e", "ए"),
        ("o", "ओ"), ("an", "अं"), ("am", "अं")
    ]

    MATRAS = [
        ("aaa", "ा"), ("aa", "ा"), ("ai", "ै"), ("au", "ौ"), ("ee", "ी"),
        ("oo", "ू"), ("a", ""), ("i", "ि"), ("u", "ु"), ("e", "े"),
        ("o", "ो"), ("an", "ं"), ("am", "ं")
    ]

    # Devanagari to Roman mapping
    DEV_TO_ROMAN_VOWELS = {
        "अ": "a", "आ": "aa", "इ": "i", "ई": "ee", "उ": "u", "ऊ": "oo",
        "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au", "अं": "an", "अः": "ah"
    }

    DEV_TO_ROMAN_MATRAS = {
        "ा": "aa", "ि": "i", "ी": "ee", "ु": "u", "ू": "oo",
        "े": "e", "ै": "ai", "ो": "o", "ौ": "au", "ं": "n", "ः": "h", "्": ""
    }

    DEV_TO_ROMAN_CONSONANTS = {
        "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "ng",
        "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "ny",
        "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
        "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
        "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
        "य": "y", "र": "r", "ल": "l", "व": "v",
        "श": "sh", "ष": "sh", "स": "s", "ह": "h",
        "क़": "q", "ख़": "kh", "ग़": "gh", "ज़": "z", "ड़": "d", "ढ़": "dh", "फ़": "f"
    }

    def roman_to_devanagari_word(self, word: str) -> str:
        """Converts a single Roman Hindi word to Devanagari."""
        w = word.lower()
        res = []
        i = 0
        n = len(w)
        prev_was_consonant = False

        while i < n:
            # Check for vowel
            vowel_matched = False
            for v_str, v_char in (self.MATRAS if prev_was_consonant else self.INDEPENDENT_VOWELS):
                if w.startswith(v_str, i):
                    res.append(v_char)
                    i += len(v_str)
                    prev_was_consonant = False
                    vowel_matched = True
                    break

            if vowel_matched:
                continue

            # Check for consonant
            consonant_matched = False
            for c_str, c_char in self.CONSONANT_MAP:
                if w.startswith(c_str, i):
                    # If preceded by consonant with no vowel, insert virama (halant)
                    if prev_was_consonant:
                        res.append("्")
                    res.append(c_char)
                    i += len(c_str)
                    prev_was_consonant = True
                    consonant_matched = True
                    break

            if consonant_matched:
                continue

            # Non-alphabetic or untransliterated char
            if prev_was_consonant:
                prev_was_consonant = False
            res.append(w[i])
            i += 1

        return "".join(res)

    def devanagari_to_roman_word(self, word: str) -> str:
        """Converts a single Devanagari word to Roman Hindi."""
        res = []
        i = 0
        n = len(word)

        while i < n:
            char = word[i]

            # Independent vowel
            if char in self.DEV_TO_ROMAN_VOWELS:
                res.append(self.DEV_TO_ROMAN_VOWELS[char])
                i += 1
                continue

            # Consonant
            if char in self.DEV_TO_ROMAN_CONSONANTS:
                roman_c = self.DEV_TO_ROMAN_CONSONANTS[char]
                res.append(roman_c)

                # Check following character for matra or virama or inherent 'a'
                if i + 1 < n:
                    next_char = word[i + 1]
                    if next_char in self.DEV_TO_ROMAN_MATRAS:
                        matra_str = self.DEV_TO_ROMAN_MATRAS[next_char]
                        res.append(matra_str)
                        i += 2
                        continue
                    elif next_char in self.DEV_TO_ROMAN_CONSONANTS:
                        # Inherent vowel 'a' between consonants unless halant
                        res.append("a")
                        i += 1
                        continue
                else:
                    # End of word consonant in Hindi usually drops inherent 'a'
                    pass

                i += 1
                continue

            # Matra standalone (uncommon)
            if char in self.DEV_TO_ROMAN_MATRAS:
                res.append(self.DEV_TO_ROMAN_MATRAS[char])
                i += 1
                continue

            res.append(char)
            i += 1

        return "".join(res)

    def roman_to_devanagari(self, text: str) -> str:
        """Transliterates complete Roman Hindi text into Devanagari."""
        tokens = re.split(r"(\s+|[^\w\s])", text)
        result = []
        for tok in tokens:
            if re.match(r"^[A-Za-z]+$", tok):
                result.append(self.roman_to_devanagari_word(tok))
            else:
                result.append(tok)
        return "".join(result)

    def devanagari_to_roman(self, text: str) -> str:
        """Transliterates complete Devanagari text into Roman Hindi."""
        tokens = re.split(r"(\s+|[^\u0900-\u097F]+)", text)
        result = []
        for tok in tokens:
            if re.match(r"^[\u0900-\u097F]+$", tok):
                result.append(self.devanagari_to_roman_word(tok))
            else:
                result.append(tok)
        return "".join(result)

    def transliterate(self, text: str) -> Dict[str, Any]:
        """Auto-detects source script and provides bidirectional transliteration."""
        has_devanagari = bool(re.search(r"[\u0900-\u097F]", text))

        if has_devanagari:
            converted = self.devanagari_to_roman(text)
            source = "Devanagari"
            target = "Roman"
        else:
            converted = self.roman_to_devanagari(text)
            source = "Roman"
            target = "Devanagari"

        return {
            "source_script": source,
            "target_script": target,
            "input_text": text,
            "transliterated_text": converted
        }
