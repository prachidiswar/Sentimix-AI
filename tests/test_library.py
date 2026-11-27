"""
Comprehensive Unit Tests for Hinglish NLP Toolkit.
"""

import pytest
from hinglish_toolkit import (
    HinglishToolkit,
    LanguageIdentifier,
    Normalizer,
    Transliterater,
    SentimentAnalyzer,
    ToxicityDetector,
    IntentClassifier
)


@pytest.fixture
def toolkit():
    return HinglishToolkit()


class TestLanguageIdentifier:
    def test_word_level_tagging(self):
        lang_id = LanguageIdentifier()
        text = "yaar ye movie awesome thi"
        tokens = lang_id.predict(text)
        tags = [t["tag"] for t in tokens if t["token"].strip()]

        # "yaar": HI, "ye": HI, "movie": EN, "awesome": EN, "thi": HI
        assert tags[0] == "HI"
        assert tags[1] == "HI"
        assert tags[2] == "EN"
        assert tags[3] == "EN"
        assert tags[4] == "HI"

    def test_universal_tokens(self):
        lang_id = LanguageIdentifier()
        res = lang_id.predict("order #1234 cost ₹500 🔥")
        tags = {t["token"]: t["tag"] for t in res}
        assert tags["1234"] == "UNIV"
        assert tags["500"] == "UNIV"
        assert tags["🔥"] == "UNIV"


class TestNormalizer:
    def test_spelling_variants(self):
        norm = Normalizer()
        assert norm.normalize("nhi")["normalized_text"] == "nahi"
        assert norm.normalize("nai")["normalized_text"] == "nahi"
        assert norm.normalize("nahin")["normalized_text"] == "nahi"

    def test_repeated_letters_collapse(self):
        norm = Normalizer()
        res = norm.normalize("soooo good")
        assert res["normalized_text"] in ("so good", "soo good")
        assert res["transformations_count"] >= 1

    def test_slang_expansion(self):
        norm = Normalizer()
        res = norm.normalize("plz refund asap")
        assert "please" in res["normalized_text"]
        assert "as soon as possible" in res["normalized_text"]


class TestTransliterater:
    def test_roman_to_devanagari(self):
        trans = Transliterater()
        res = trans.roman_to_devanagari("namaste")
        assert "नम" in res  # Phonetic Devanagari prefix

    def test_devanagari_to_roman(self):
        trans = Transliterater()
        res = trans.devanagari_to_roman("नमस्ते")
        assert "namaste" in res.lower()


class TestSentimentAnalyzer:
    def test_positive_sentiment(self):
        sa = SentimentAnalyzer()
        res = sa.analyze("bahut badiya awesome movie thi")
        assert res["label"] == "Positive"
        assert res["score"] > 0.3
        assert len(res["highlights"]) > 0

    def test_negative_sentiment(self):
        sa = SentimentAnalyzer()
        res = sa.analyze("bekaar ghatiya worst experience")
        assert res["label"] == "Negative"
        assert res["score"] < -0.3

    def test_negation_flipping(self):
        sa = SentimentAnalyzer()
        # "accha" is positive, but "nahi accha" flips polarity
        res = sa.analyze("ye bilkul accha nahi hai")
        assert res["label"] in ("Negative", "Neutral")
        assert res["score"] <= 0.0


class TestToxicityDetector:
    def test_clean_text(self):
        tox = ToxicityDetector()
        res = tox.detect("shandar delivery time par mil gaya")
        assert res["is_toxic"] is False
        assert res["category"] == "clean"

    def test_obfuscated_toxicity(self):
        tox = ToxicityDetector()
        # Test disguised swear word with dots/asterisks
        res = tox.detect("b.s.d.k chor company")
        assert res["is_toxic"] is True
        assert res["toxicity_score"] > 0.5
        assert len(res["flagged_words"]) > 0


class TestIntentClassifier:
    def test_delivery_complaint(self):
        intent = IntentClassifier()
        res = intent.classify("mera order abhi tak nahi aaya delivery late ho gayi")
        assert res["top_intent"] == "delivery_complaint"
        assert "delivery" in res["evidence_keywords"] or "nahi aaya" in res["evidence_keywords"]

    def test_refund_request(self):
        intent = IntentClassifier()
        res = intent.classify("paise wapas karo return pickup kab hoga")
        assert res["top_intent"] == "refund_request"


class TestUnifiedPipeline:
    def test_full_analysis(self, toolkit):
        sample = "yaar ye movie sooooo awesome thi but delivery late ho gayi"
        res = toolkit.analyze(sample)

        assert "language_identification" in res
        assert "normalized_text" in res
        assert "transliteration" in res
        assert "sentiment" in res
        assert "toxicity" in res
        assert "intent" in res
        assert "english_translation" in res
        assert res["latency_ms"] < 25.0  # Ultra-fast CPU latency
