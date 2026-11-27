"""
Hinglish Text Normalization Engine.
Handles spelling variations, slang/SMS expansion, repeated letter collapse, and emoji normalization.
"""

import re
from typing import Dict, List, Tuple, Any
from hinglish_toolkit.resources.slang_dict import SPELLING_VARIANTS, SLANG_TRANSLATIONS, EMOJI_SENTIMENT


class Normalizer:
    """
    Normalizes informal and noisy Hinglish text to canonical representations.
    Provides detailed transformation tracking for UI explainability.
    """

    def __init__(self):
        self.spelling_variants = SPELLING_VARIANTS
        self.slang_dict = SLANG_TRANSLATIONS
        self.emoji_dict = EMOJI_SENTIMENT

    def collapse_repeated_characters(self, word: str) -> Tuple[str, bool]:
        """
        Collapses runs of 3 or more repeated characters into 1 or 2 characters.
        Example: 'soooo' -> 'so', 'achhhha' -> 'achha', 'bahhhut' -> 'bahut'.
        """
        # First test 2 characters reduction
        reduced_2 = re.sub(r"(.)\1{2,}", r"\1\1", word)
        # Also test 1 character reduction
        reduced_1 = re.sub(r"(.)\1{2,}", r"\1", word)

        changed = reduced_2 != word or reduced_1 != word
        if not changed:
            return word, False

        # If reduced_1 is a known word or spelling variant, prefer it
        lower_1 = reduced_1.lower()
        if lower_1 in self.spelling_variants or lower_1 in ("so", "too", "good", "all", "see"):
            return reduced_1, True

        lower_2 = reduced_2.lower()
        if lower_2 in self.spelling_variants or lower_2 in ("good", "soon", "feel", "look", "meet"):
            return reduced_2, True

        # Default: if vowels repeated, collapse to single or double based on English/Hindi norms
        return reduced_2, True

    def normalize_emojis(self, text: str, replace_with_sentiment_tag: bool = False) -> Tuple[str, List[Dict[str, Any]]]:
        """Identifies and optionally converts emojis to sentiment or textual descriptions."""
        emojis_found = []
        new_chars = []

        for char in text:
            if char in self.emoji_dict:
                desc, score = self.emoji_dict[char]
                emojis_found.append({
                    "emoji": char,
                    "description": desc,
                    "sentiment_score": score
                })
                if replace_with_sentiment_tag:
                    new_chars.append(f" :{desc}: ")
                else:
                    new_chars.append(char)
            else:
                new_chars.append(char)

        return "".join(new_chars), emojis_found

    def clean_noise(self, text: str) -> str:
        """Removes excessive whitespaces, broken control characters, and unifies punctuation."""
        # Replace non-breaking spaces and tabs
        text = re.sub(r"[\r\t\f\v]+", " ", text)
        # Collapse multiple punctuation like '?????' or '!!!!!' to max 2
        text = re.sub(r"([!?.,])\1{2,}", r"\1\1", text)
        # Multiple spaces to single space
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def normalize(self, text: str, replace_emojis: bool = False) -> Dict[str, Any]:
        """
        Full pipeline normalization on input text.
        Returns canonical normalized string and transformation audit trail.
        """
        cleaned_text = self.clean_noise(text)
        text_emojis, emojis_info = self.normalize_emojis(cleaned_text, replace_with_sentiment_tag=replace_emojis)

        # Tokenize by whitespace while preserving punctuation
        tokens = text_emojis.split(" ")
        normalized_tokens = []
        transformations = []

        for orig_token in tokens:
            if not orig_token:
                continue

            # Strip boundary punctuation for lookup
            match = re.match(r"^([^\w]*)([\w'-]+)([^\w]*)$", orig_token, re.UNICODE)
            if not match:
                normalized_tokens.append(orig_token)
                continue

            prefix, core, suffix = match.groups()
            curr_core = core
            token_trans = []

            # 1. Repeated character collapse
            collapsed, was_collapsed = self.collapse_repeated_characters(curr_core)
            if was_collapsed:
                token_trans.append({
                    "stage": "repeated_characters",
                    "original": curr_core,
                    "result": collapsed
                })
                curr_core = collapsed

            core_lower = curr_core.lower()

            # 2. Slang / SMS expansion
            if core_lower in self.slang_dict:
                expanded = self.slang_dict[core_lower]
                token_trans.append({
                    "stage": "slang_expansion",
                    "original": curr_core,
                    "result": expanded
                })
                curr_core = expanded
                core_lower = curr_core.lower()

            # 3. Spelling variant to canonical form
            if core_lower in self.spelling_variants:
                canonical = self.spelling_variants[core_lower]
                if canonical != core_lower:
                    token_trans.append({
                        "stage": "spelling_variant",
                        "original": curr_core,
                        "result": canonical
                    })
                    curr_core = canonical

            reconstructed = f"{prefix}{curr_core}{suffix}"
            normalized_tokens.append(reconstructed)

            if token_trans:
                transformations.append({
                    "original_token": orig_token,
                    "normalized_token": reconstructed,
                    "steps": token_trans
                })

        normalized_str = " ".join(normalized_tokens)

        return {
            "original_text": text,
            "normalized_text": normalized_str,
            "transformations_count": len(transformations),
            "transformations": transformations,
            "emojis_detected": emojis_info
        }
