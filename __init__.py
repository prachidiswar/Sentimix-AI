"""
Hinglish NLP Toolkit root package redirect.
"""

from hinglish_toolkit.pipeline import HinglishToolkit
from hinglish_toolkit.lang_id import LanguageIdentifier
from hinglish_toolkit.normalizer import Normalizer
from hinglish_toolkit.transliterate import Transliterater
from hinglish_toolkit.sentiment import SentimentAnalyzer
from hinglish_toolkit.toxicity import ToxicityDetector
from hinglish_toolkit.intent import IntentClassifier

__version__ = "1.0.0"
__all__ = [
    "HinglishToolkit",
    "LanguageIdentifier",
    "Normalizer",
    "Transliterater",
    "SentimentAnalyzer",
    "ToxicityDetector",
    "IntentClassifier",
]
