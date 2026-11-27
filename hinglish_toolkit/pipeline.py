"""
Unified Pipeline for Hinglish NLP Toolkit.
Combines Language Identification, Normalization, Transliteration, Sentiment, Toxicity, Intent, and Translation.
"""

import time
import re
from typing import Dict, Any, Optional

from hinglish_toolkit.lang_id import LanguageIdentifier
from hinglish_toolkit.normalizer import Normalizer
from hinglish_toolkit.transliterate import Transliterater
from hinglish_toolkit.sentiment import SentimentAnalyzer
from hinglish_toolkit.toxicity import ToxicityDetector
from hinglish_toolkit.intent import IntentClassifier


# English phrase translation map for common Hinglish constructions
HINGLISH_TO_ENGLISH_MAP = {
    "mera order abhi tak nahi aaya": "My order has not arrived yet",
    "delivery late ho gayi": "Delivery was delayed",
    "paise kat gaye": "Money got deducted",
    "paise wapas karo": "Please refund my money",
    "order cancel kardo": "Please cancel my order",
    "yaar ye movie awesome thi": "Buddy this movie was awesome",
    "bahut achha laga": "Really liked it",
    "bahut bekaar service hai": "Very pathetic service",
    "kya price hai": "What is the price?",
    "product damaged mila": "Received damaged product",
    "refund kab milega": "When will I get the refund?",
    "mujhe help chahiye": "I need help",
    "kuch samajh nahi aa raha": "I am not able to understand anything",
    "ekdum mast product hai": "Absolutely fantastic product",
}

WORD_TRANSLATION_MAP = {
    "yaar": "friend", "bhai": "brother", "ye": "this", "yeh": "this", "wo": "that",
    "woh": "that", "mera": "my", "meri": "my", "mere": "my", "tera": "your",
    "teri": "your", "tere": "your", "nahi": "not", "nahin": "not", "nhi": "not",
    "bahut": "very", "bht": "very", "bohot": "very", "accha": "good", "achha": "good",
    "achhi": "good", "bura": "bad", "puri": "whole", "poora": "complete",
    "kaise": "how", "kya": "what", "kyun": "why", "kab": "when", "kahan": "where",
    "abhi": "now", "aaj": "today", "kal": "tomorrow", "hai": "is", "hain": "are",
    "tha": "was", "thi": "was", "the": "were", "hoga": "will be", "hogi": "will be",
    "aur": "and", "lekin": "but", "bhi": "also", "toh": "then", "sahi": "correct",
    "galat": "wrong", "theek": "fine", "paise": "money", "aaya": "arrived", "gaya": "gone"
}


class HinglishToolkit:
    """
    Central Hinglish NLP pipeline providing comprehensive analysis of code-mixed text.
    """

    def __init__(self):
        self.lang_id = LanguageIdentifier()
        self.normalizer = Normalizer()
        self.transliterater = Transliterater()
        self.sentiment_analyzer = SentimentAnalyzer()
        self.toxicity_detector = ToxicityDetector()
        self.intent_classifier = IntentClassifier()

    def translate_to_english(self, text: str) -> str:
        """
        Translates Hinglish text to English using phrase matching and token replacement.
        Can be backed by seq2seq / LLM in advanced environments.
        """
        clean = text.strip().lower()
        # Direct phrase match
        for phrase, translation in HINGLISH_TO_ENGLISH_MAP.items():
            if phrase in clean:
                return text.lower().replace(phrase, translation).capitalize()

        # Word-by-word token substitution for English output
        tokens = re.split(r"(\s+|[^\w\s])", text)
        translated_tokens = []
        for tok in tokens:
            lower_tok = tok.lower()
            if lower_tok in WORD_TRANSLATION_MAP:
                translated_tokens.append(WORD_TRANSLATION_MAP[lower_tok])
            else:
                translated_tokens.append(tok)

        res = "".join(translated_tokens)
        return res[0].upper() + res[1:] if res else ""

    def analyze(self, text: str) -> Dict[str, Any]:
        """
        Executes end-to-end Hinglish analysis across all NLP modules.
        Returns unified metadata, token-level annotations, explainability highlights, and inference metrics.
        """
        start_time = time.perf_counter()

        # 1. Normalization
        norm_result = self.normalizer.normalize(text)
        normalized_text = norm_result["normalized_text"]

        # 2. Word-Level Language ID (performed on original tokens)
        lang_summary = self.lang_id.get_summary(text)

        # 3. Transliteration (Devanagari representation)
        translit_result = self.transliterater.transliterate(normalized_text)

        # 4. Sentiment Analysis with word-level explainability
        sentiment_result = self.sentiment_analyzer.analyze(normalized_text)

        # 5. Toxicity & Hate Detection with obfuscation defense
        toxicity_result = self.toxicity_detector.detect(text)

        # 6. Intent Classification
        intent_result = self.intent_classifier.classify(normalized_text)

        # 7. Translation to English
        english_translation = self.translate_to_english(normalized_text)

        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)

        return {
            "input_text": text,
            "normalized_text": normalized_text,
            "latency_ms": elapsed_ms,
            "language_identification": lang_summary,
            "transliteration": translit_result,
            "sentiment": sentiment_result,
            "toxicity": toxicity_result,
            "intent": intent_result,
            "english_translation": english_translation,
            "normalization_details": norm_result
        }
