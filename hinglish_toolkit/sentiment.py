"""
Explainable Sentiment Analysis for Hinglish Text.
Provides positive/negative/neutral classification with token-level attribution scores (SHAP / Integrated Gradients proxy)
and contextual negation handling.
"""

import re
from typing import Dict, List, Any
from hinglish_toolkit.resources.hinglish_lexicon import (
    SENTIMENT_LEXICON, NEGATION_TOKENS, INTENSIFIERS
)
from hinglish_toolkit.resources.slang_dict import SPELLING_VARIANTS, EMOJI_SENTIMENT


class SentimentAnalyzer:
    """
    Explainable sentiment classifier tailored for code-mixed Hinglish.
    Evaluates lexical polarity, emoji sentiment, negation scopes, and intensifiers,
    producing word-level attribution maps suitable for UI heatmaps and SHAP visualization.
    """

    def __init__(self):
        self.lexicon = SENTIMENT_LEXICON
        self.negation_tokens = NEGATION_TOKENS
        self.intensifiers = INTENSIFIERS
        self.spelling_variants = SPELLING_VARIANTS
        self.emoji_dict = EMOJI_SENTIMENT

    def _canonical_word(self, word: str) -> str:
        """Returns normalized canonical word for dictionary matching."""
        w = re.sub(r"[^\w]", "", word).lower()
        if w in self.spelling_variants:
            return self.spelling_variants[w]
        return w

    def analyze(self, text: str) -> Dict[str, Any]:
        """
        Analyzes sentiment of text and calculates token-level attribution weights.
        Returns label, confidence, aggregate score, and word highlights.
        """
        if not text or not text.strip():
            return {
                "label": "Neutral",
                "score": 0.0,
                "confidence": 0.5,
                "token_attributions": [],
                "highlights": [],
                "explanation_summary": "Empty text provided."
            }

        tokens = re.findall(r"\S+", text)
        token_attributions = []

        active_negation_steps = 0
        current_multiplier = 1.0

        for idx, token in enumerate(tokens):
            clean = self._canonical_word(token)
            base_score = 0.0
            is_negated = False
            attribution_role = "neutral"

            # Check emoji sentiment directly
            for char in token:
                if char in self.emoji_dict:
                    _, emo_score = self.emoji_dict[char]
                    base_score += emo_score

            # Check if this token is a negation trigger
            if clean in self.negation_tokens:
                active_negation_steps = 3  # negate next 2-3 tokens
                attribution_role = "negation_trigger"

                # Hindi SOV syntax: flip preceding predicate adjective if present (e.g. "accha nahi")
                for prev in reversed(token_attributions[-2:]):
                    if prev.get("role") == "sentiment_carrier" and not prev.get("is_negated"):
                        prev["attribution"] = round(-prev["attribution"] * 0.9, 3)
                        prev["is_negated"] = True
                        prev["intensity"] = "neg-strong" if prev["attribution"] <= -0.5 else "neg-mild"
                        break

                token_attributions.append({
                    "token": token,
                    "clean_token": clean,
                    "attribution": -0.1,  # slight intrinsic negative bias
                    "role": attribution_role,
                    "intensity": "negation",
                    "is_negated": False
                })
                continue

            # Check if this token is an intensifier
            if clean in self.intensifiers:
                current_multiplier = self.intensifiers[clean]
                attribution_role = "intensifier"
                token_attributions.append({
                    "token": token,
                    "clean_token": clean,
                    "attribution": 0.05,
                    "role": attribution_role,
                    "intensity": "booster"
                })
                continue

            # Check sentiment lexicon
            if clean in self.lexicon:
                base_score += self.lexicon[clean]
            else:
                # Check raw lowercase without normalization
                raw_lower = token.lower()
                if raw_lower in self.lexicon:
                    base_score += self.lexicon[raw_lower]

            # Apply negation flip if active
            final_token_score = base_score * current_multiplier
            if active_negation_steps > 0 and base_score != 0.0:
                final_token_score = -final_token_score * 0.9
                is_negated = True
                active_negation_steps -= 1
            elif active_negation_steps > 0:
                active_negation_steps -= 1

            # Reset intensifier after applying to a polarized word
            if base_score != 0.0:
                current_multiplier = 1.0

            # Determine attribution visual intensity class
            if final_token_score >= 0.5:
                intensity_class = "pos-strong"
            elif final_token_score > 0.05:
                intensity_class = "pos-mild"
            elif final_token_score <= -0.5:
                intensity_class = "neg-strong"
            elif final_token_score < -0.05:
                intensity_class = "neg-mild"
            else:
                intensity_class = "neutral"

            token_attributions.append({
                "token": token,
                "clean_token": clean,
                "attribution": round(final_token_score, 3),
                "is_negated": is_negated,
                "role": "sentiment_carrier" if base_score != 0 else "neutral",
                "intensity": intensity_class
            })

        # Calculate overall sentiment aggregate
        total_attrib = sum(item["attribution"] for item in token_attributions)
        polarized_count = sum(1 for item in token_attributions if item["attribution"] != 0)

        # Normalize score into range [-1.0, 1.0]
        if polarized_count > 0:
            avg_score = total_attrib / (polarized_count ** 0.5)
            clamped_score = max(-1.0, min(1.0, avg_score))
        else:
            clamped_score = 0.0

        # Classify label and confidence
        if clamped_score > 0.15:
            label = "Positive"
            confidence = min(0.98, 0.60 + abs(clamped_score) * 0.38)
        elif clamped_score < -0.15:
            label = "Negative"
            confidence = min(0.98, 0.60 + abs(clamped_score) * 0.38)
        else:
            label = "Neutral"
            confidence = max(0.55, 0.85 - abs(clamped_score) * 2.0)

        # Top positive and negative driving tokens
        driving_pos = [t["token"] for t in token_attributions if t["attribution"] > 0.2]
        driving_neg = [t["token"] for t in token_attributions if t["attribution"] < -0.2]

        explanation_parts = []
        if driving_pos:
            explanation_parts.append(f"Positive signals driven by: {', '.join(driving_pos)}")
        if driving_neg:
            explanation_parts.append(f"Negative signals driven by: {', '.join(driving_neg)}")
        if not explanation_parts:
            explanation_parts.append("Balanced or neutral phrasing across code-mixed tokens.")

        return {
            "label": label,
            "score": round(clamped_score, 3),
            "confidence": round(confidence, 2),
            "token_attributions": token_attributions,
            "highlights": token_attributions,
            "driving_positive_words": driving_pos,
            "driving_negative_words": driving_neg,
            "explanation_summary": " | ".join(explanation_parts),
            # SHAP format representation
            "shap_representation": {
                "base_value": 0.0,
                "feature_names": [t["token"] for t in token_attributions],
                "values": [t["attribution"] for t in token_attributions]
            }
        }
