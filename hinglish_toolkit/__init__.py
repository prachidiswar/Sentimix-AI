"""
Hinglish NLP Toolkit: Code-Mixed Natural Language Processing Library.
Provides Language ID, Normalization, Transliteration, Sentiment, Toxicity, and Intent classification.
"""

from hinglish_toolkit.pipeline import HinglishToolkit
from hinglish_toolkit.lang_id import LanguageIdentifier
from hinglish_toolkit.normalizer import Normalizer
from hinglish_toolkit.transliterate import Transliterater
from hinglish_toolkit.sentiment import SentimentAnalyzer
from hinglish_toolkit.toxicity import ToxicityDetector
from hinglish_toolkit.intent import IntentClassifier

__version__ = "1.0.0"
__author__ = "Hinglish NLP Toolkit Team"
__all__ = [
    "HinglishToolkit",
    "LanguageIdentifier",
    "Normalizer",
    "Transliterater",
    "SentimentAnalyzer",
    "ToxicityDetector",
    "IntentClassifier",
]
