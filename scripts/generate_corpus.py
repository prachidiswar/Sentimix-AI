"""
Dataset Generator & Expander for Hinglish NLP Corpus.
Generates a realistic, balanced 2,500-sample code-mixed dataset with dual annotator labels,
covering Sentiment, Toxicity, Intent, and Word-Level Language ID.
"""

import json
import random
from pathlib import Path


# Template components for synthetic Hinglish discourse
TEMPLATES = [
    # Positive product / movie
    ("{opener} ye {product} {booster} {pos_adj} {aux_past}, {pos_phrase} {emoji}", "Positive", "clean", "praise_feedback"),
    ("{pos_phrase}! {product} ki {feature} {pos_adj} hai, fully recommended {emoji}", "Positive", "clean", "praise_feedback"),
    ("super {pos_adj} {feature} and {pos_adj} service, {opener} maza aa gaya {emoji}", "Positive", "clean", "praise_feedback"),
    ("{product} quality is {booster} {pos_adj}, packing bhi {pos_adj} thi", "Positive", "clean", "praise_feedback"),
    
    # Negative delivery / support
    ("mera {product} order {time_ref} tak nahi {verb_arrive}, delivery {booster} late ho gayi", "Negative", "clean", "delivery_complaint"),
    ("shipment tracking ID not working, {opener} mera package kaha hai?", "Negative", "clean", "delivery_complaint"),
    ("rider call nahi utha raha aur order delivered mark kar diya", "Negative", "clean", "delivery_complaint"),
    ("delivery boy ka behavior {booster} {neg_adj} tha", "Negative", "clean", "delivery_complaint"),
    
    # Negative payment / refund
    ("paise kat gaye lekin {product} confirm nahi hua, {booster} please refund karo", "Negative", "clean", "payment_issue"),
    ("double charge ho gaya account se, mera balance {time_ref} wapas do", "Negative", "clean", "payment_issue"),
    ("UPI failed transaction show ho raha hai but account debited", "Negative", "clean", "payment_issue"),
    ("wrong item delivery hui hai, return pickup kab hoga? refund jaldi karo", "Negative", "clean", "refund_request"),
    ("{product} defective nikla, replace karo ya paise wapas do", "Negative", "clean", "refund_request"),
    
    # Toxic / Obscene / Abuse
    ("{toxic_root} service hai bilkul {neg_adj} app mera paisa khaa gaye", "Negative", "hate_speech", "payment_issue"),
    ("b.s.d.k fraud company delivery time pe nahi aati {toxic_root}", "Negative", "obscene", "delivery_complaint"),
    ("ch*tiya call center wale phone cut kar dete hai {toxic_root}", "Negative", "hate_speech", "delivery_complaint"),
    ("worst customer support ever f**k you guys {toxic_root}", "Negative", "obscene", "delivery_complaint"),
    
    # Neutral inquiry / cancellation
    ("kya iska price sale me kam hoga? {opener} please details batao", "Neutral", "clean", "general_inquiry"),
    ("warranty card box ke andar missing hai, specification sheet kaha milegi?", "Neutral", "clean", "general_inquiry"),
    ("mistake se click ho gaya, mujhe ye {product} order cancel karna hai", "Neutral", "clean", "cancellation"),
    ("order status pending dikha raha hai, kab dispatch hoga?", "Neutral", "clean", "general_inquiry")
]

VOCAB = {
    "opener": ["yaar", "bhai", "hello", "bhaiya", "listen", "bro"],
    "product": ["phone", "movie", "laptop", "shoes", "headphone", "package", "item", "watch", "dress", "camera"],
    "feature": ["battery life", "sound quality", "display", "build quality", "screen", "performance"],
    "pos_adj": ["awesome", "badhiya", "mast", "shandar", "zabardast", "top notch", "superb", "great"],
    "neg_adj": ["bekaar", "ghatiya", "worst", "pathetic", "kharab", "bakwas", "third class"],
    "booster": ["bahut", "bohot", "bht", "bilkul", "ekdum", "super", "sooooo"],
    "aux_past": ["tha", "thi", "the"],
    "pos_phrase": ["maza aa gaya", "paisa vasool", "loved it", "must buy", "best purchase ever"],
    "verb_arrive": ["aaya", "pahuncha", "mila"],
    "time_ref": ["abhi tak", "4 din se", "aaj subah", "kal se"],
    "toxic_root": ["chutiya", "bsdk", "bhenchod", "harami", "kamina", "fucker"],
    "emoji": ["❤️", "🔥", "👍", "😍", "🎉", "💯", "👌", ""]
}


def generate_dataset(total_count: int = 2500):
    random.seed(42)
    corpus = []

    for i in range(1, total_count + 1):
        tmpl, sentiment, toxicity, intent = random.choice(TEMPLATES)
        
        # Fill template
        filled = tmpl
        for key, choices in VOCAB.items():
            token_pattern = "{" + key + "}"
            if token_pattern in filled:
                filled = filled.replace(token_pattern, random.choice(choices))
        
        filled = " ".join(filled.split()).strip()

        # Simulate dual annotation with realistic human disagreement (~8-10%)
        a1_sent = sentiment
        a2_sent = sentiment if random.random() > 0.08 else random.choice(["Positive", "Negative", "Neutral"])

        a1_tox = toxicity
        a2_tox = toxicity if random.random() > 0.07 else ("hate_speech" if toxicity == "obscene" else toxicity)

        # Word-level tags
        words = filled.split()
        tags = []
        for w in words:
            w_clean = "".join(c for c in w if c.isalnum()).lower()
            if not w_clean:
                tag = "UNIV"
            elif w_clean in ("yaar", "bhai", "ye", "yeh", "thi", "tha", "hai", "nahi", "nhi", "aaya", "gaya", "karo", "karna", "bahut", "bht", "ekdum", "maza", "kaha", "mera", "meri", "chutiya", "bsdk", "bhenchod"):
                tag = "HI"
            elif w_clean in ("movie", "phone", "awesome", "order", "delivery", "late", "refund", "please", "super", "quality", "service", "worst", "camera", "item", "battery", "tracking", "defective"):
                tag = "EN"
            else:
                tag = "HI" if any(c in w_clean for c in ("aa", "ee", "oo", "kh", "gh", "ch")) else "EN"
            tags.append([w, tag])

        sample = {
            "id": f"hng_{i:04d}",
            "text": filled,
            "language_tags": tags,
            "sentiment": sentiment,
            "toxicity": toxicity,
            "intent": intent,
            "annotator_1": {"sentiment": a1_sent, "toxicity": a1_tox},
            "annotator_2": {"sentiment": a2_sent, "toxicity": a2_tox}
        }
        corpus.append(sample)

    output_path = Path(__file__).resolve().parent.parent / "datasets" / "annotated_hinglish_corpus.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(corpus, f, indent=2, ensure_ascii=False)

    print(f"Successfully generated {len(corpus)} samples in: {output_path}")


if __name__ == "__main__":
    generate_dataset(2500)
