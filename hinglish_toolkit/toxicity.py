"""
Obfuscation-Resistant Toxicity and Hate Speech Detector for Hinglish Code-Mixed Content.
Detects abusive terminology, transliterated Hindi profanity, leetspeak variations,
and masked/spaced evasions that standard English-only filters fail to catch.
"""

import re
from typing import Dict, List, Any
from hinglish_toolkit.resources.hinglish_lexicon import TOXIC_ROOTS, LEET_SUBSTITUTIONS


class ToxicityDetector:
    """
    Detects code-mixed toxicity with deep obfuscation resistance.
    Normalizes leetspeak, punctuation separators, and character-doubling to uncover disguised abuse.
    """

    def __init__(self):
        self.toxic_roots = sorted(TOXIC_ROOTS, key=len, reverse=True)
        self.leet_map = LEET_SUBSTITUTIONS

    def deobfuscate_text(self, text: str) -> str:
        """
        Translates leetspeak characters, removes evasion dots/asterisks,
        and collapses character stretches.
        """
        t = text.lower()

        # Step 1: Replace leet numbers & symbols
        for char, repl in self.leet_map.items():
            t = t.replace(char, repl)

        # Step 2: Remove spaces or punctuation between individual letters (e.g., 'b . s . d . k' -> 'bsdk')
        t = re.sub(r"(?<=\b[a-z])[\s._*-]+(?=[a-z]\b)", "", t)

        # Step 3: Collapse repeated characters (e.g., 'chuuuuutiya' -> 'chutiya')
        t = re.sub(r"(.)\1{2,}", r"\1", t)

        return t

    def detect(self, text: str) -> Dict[str, Any]:
        """
        Scans input text for toxic content, evaluates severity score,
        and pinpoints obfuscated and raw profane tokens.
        """
        if not text or not text.strip():
            return {
                "is_toxic": False,
                "toxicity_score": 0.0,
                "category": "clean",
                "flagged_words": [],
                "masked_text": text,
                "confidence": 0.99
            }

        deobf = self.deobfuscate_text(text)
        flagged_words = []
        highest_severity = 0.0
        primary_category = "clean"

        # Check for toxic roots in original words and deobfuscated text
        masked = text
        for root in self.toxic_roots:
            # Pattern matching with boundary or partial boundary
            pattern = re.compile(re.escape(root), re.IGNORECASE)

            # Match in deobfuscated string
            if pattern.search(deobf):
                # Severity weights based on root word type
                if any(h in root for h in ("madarchod", "behenchod", "randi", "bhenchod", "chutiya", "motherfucker", "kill yourself")):
                    severity = 0.95
                    cat = "hate_speech"
                elif any(o in root for o in ("fuck", "bitch", "gaand", "bhosdike", "lauda", "loda", "lund", "asshole")):
                    severity = 0.85
                    cat = "obscene"
                else:
                    severity = 0.65
                    cat = "toxic"

                flagged_words.append({
                    "root": root,
                    "matched_pattern": root,
                    "severity": severity,
                    "category": cat
                })

                if severity > highest_severity:
                    highest_severity = severity
                    primary_category = cat

                # Attempt mask replacement in original text
                # Simple replacement for matched substrings or roots
                mask_repl = root[0] + "*" * (len(root) - 2) + root[-1] if len(root) > 2 else "**"
                masked = re.sub(re.escape(root), mask_repl, masked, flags=re.IGNORECASE)

        # Additional regex heuristic for English/Hindi hybrid slang abbreviations (e.g., 'bc', 'mc', 'bsdk')
        acronyms = {"bc": 0.8, "mc": 0.85, "bsdk": 0.85}
        tokens = re.findall(r"\b[A-Za-z]+\b", text.lower())
        for tok in tokens:
            if tok in acronyms:
                sev = acronyms[tok]
                flagged_words.append({
                    "root": tok,
                    "matched_pattern": tok,
                    "severity": sev,
                    "category": "obscene"
                })
                if sev > highest_severity:
                    highest_severity = sev
                    primary_category = "obscene"

        # Remove duplicate flagged roots
        unique_flagged = []
        seen = set()
        for fw in flagged_words:
            if fw["root"] not in seen:
                seen.add(fw["root"])
                unique_flagged.append(fw)

        is_toxic = highest_severity >= 0.40
        confidence = min(0.99, 0.60 + highest_severity * 0.38) if is_toxic else 0.92

        return {
            "is_toxic": is_toxic,
            "toxicity_score": round(highest_severity, 2),
            "category": primary_category if is_toxic else "clean",
            "flagged_words": unique_flagged,
            "masked_text": masked,
            "confidence": round(confidence, 2),
            "explanation": (
                f"Detected {len(unique_flagged)} toxic/obscene signal(s) in code-mixed text."
                if is_toxic else "No code-mixed profanity or toxic patterns detected."
            )
        }
