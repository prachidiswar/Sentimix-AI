"""
Customer Support and Chatbot Intent Classifier for Hinglish Text.
Classifies code-mixed messages into conversational commerce categories:
- delivery_complaint
- refund_request
- payment_issue
- cancellation
- general_inquiry
- praise_feedback
"""

import re
from typing import Dict, Any, List
from hinglish_toolkit.resources.hinglish_lexicon import INTENT_KEYWORDS
from hinglish_toolkit.resources.slang_dict import SPELLING_VARIANTS


class IntentClassifier:
    """
    Classifies intent of Hinglish customer service messages.
    Supports intent scoring, secondary intent ranking, and key evidence phrase extraction.
    """

    INTENT_LABELS = [
        "delivery_complaint",
        "refund_request",
        "payment_issue",
        "cancellation",
        "general_inquiry",
        "praise_feedback"
    ]

    INTENT_DESCRIPTIONS = {
        "delivery_complaint": "Delivery delay, courier issue, or shipment tracking query",
        "refund_request": "Return of product, refund of amount, or replacement request",
        "payment_issue": "Money deducted, transaction failure, or payment discrepancy",
        "cancellation": "Order or subscription cancellation request",
        "general_inquiry": "Product inquiry, price query, offers, or warranty question",
        "praise_feedback": "Customer compliment, positive feedback, or appreciation",
        "other": "General or unrecognized conversational message"
    }

    def __init__(self):
        self.keywords = INTENT_KEYWORDS
        self.spelling_variants = SPELLING_VARIANTS

    def _normalize_tokens(self, text: str) -> str:
        """Pre-normalizes words for robust keyword phrase matching."""
        tokens = text.lower().split()
        norm = [self.spelling_variants.get(t, t) for t in tokens]
        return " ".join(norm)

    def classify(self, text: str) -> Dict[str, Any]:
        """
        Classifies intent and extracts matching evidence keywords.
        Returns top intent, confidence, secondary intents ranking, and human-readable explanation.
        """
        if not text or not text.strip():
            return {
                "top_intent": "other",
                "description": self.INTENT_DESCRIPTIONS["other"],
                "confidence": 0.5,
                "evidence_keywords": [],
                "all_scores": {k: 0.0 for k in self.INTENT_LABELS}
            }

        norm_text = self._normalize_tokens(text)
        scores = {}
        matched_evidence = {}

        for intent, phrases in self.keywords.items():
            intent_score = 0.0
            evidence = []

            for phrase in phrases:
                # Check for substring match in original or normalized string
                if phrase in norm_text or phrase in text.lower():
                    # Multi-word phrase has higher weight than single word
                    weight = 2.0 if " " in phrase else 1.0
                    intent_score += weight
                    evidence.append(phrase)

            scores[intent] = intent_score
            matched_evidence[intent] = evidence

        # Find intent with maximum score
        max_intent = max(scores, key=scores.get)
        max_score = scores[max_intent]

        if max_score > 0:
            # Softmax-like normalized confidence
            total_score = sum(scores.values())
            confidence = min(0.97, 0.65 + (max_score / (total_score + 1e-5)) * 0.30)
            top_intent = max_intent
            top_evidence = matched_evidence[max_intent]
        else:
            top_intent = "other"
            confidence = 0.50
            top_evidence = []

        # Sort all intent probabilities
        ranked_intents = [
            {"intent": k, "score": round(v, 2), "description": self.INTENT_DESCRIPTIONS.get(k, "")}
            for k, v in sorted(scores.items(), key=lambda item: item[1], reverse=True)
        ]

        return {
            "top_intent": top_intent,
            "description": self.INTENT_DESCRIPTIONS.get(top_intent, ""),
            "confidence": round(confidence, 2),
            "evidence_keywords": top_evidence,
            "ranked_intents": ranked_intents,
            "is_actionable": top_intent in ("delivery_complaint", "refund_request", "payment_issue", "cancellation")
        }
