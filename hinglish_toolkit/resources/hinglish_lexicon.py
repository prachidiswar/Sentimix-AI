"""
Comprehensive Hinglish, English, and Hindi lexicons, sentiment words, and toxicity patterns.
"""

# Common Romanized Hindi words for fast lexicon-based language identification
HINDI_ROMAN_WORDS = {
    # Pronouns & family
    "yaar", "bhai", "dost", "mera", "meri", "mere", "tera", "teri", "tere",
    "uska", "uski", "uske", "unka", "unki", "unke", "hum", "humara", "humari",
    "apna", "apni", "apne", "aap", "tum", "tu", "log", "bache", "ladka", "ladki",
    "baap", "maa", "behen", "didi", "bhaiya", "chacha", "mama", "aunty", "uncle",
    "kisi", "kisko", "kisne", "kisko", "kuch", "sab", "koi", "sabko",

    # Auxiliaries, verbs & modals
    "hai", "hain", "ho", "hoon", "hun", "tha", "thi", "the", "kar", "karna", "karo",
    "kiya", "karega", "karegi", "karenge", "karta", "karti", "karte",
    "aaya", "aayi", "aaye", "aana", "aao", "ja", "jao", "jana", "gaya", "gayi", "gaye",
    "raha", "rahi", "rahe", "de", "do", "dena", "diya", "dijiye", "le", "lo", "lena", "liya",
    "bol", "bolo", "bolna", "bola", "boli", "bole", "dekh", "dekho", "dekhna", "dekha",
    "sun", "suno", "sunna", "suna", "samajh", "samjho", "samjha", "soch", "socho", "sochna",
    "chahiye", "padega", "sakta", "sakti", "sakte", "batao", "batana", "lag", "laga", "lagi",
    "mil", "mila", "mili", "mile", "ruk", "ruko", "chal", "chalo", "chalta", "chalega",

    # Conjunctions, prepositions, particles
    "aur", "ya", "lekin", "magar", "par", "pe", "se", "ko", "ke", "ki", "ka",
    "me", "mein", "bhi", "toh", "to", "hi", "he", "na", "mat", "nahi", "nahin",
    "kyun", "kyu", "kya", "kaise", "kaisa", "kaisi", "kaise", "kab", "kahan", "jahan",
    "jab", "tab", "ab", "abhi", "kabhi", "sabse", "pehle", "baad", "andar", "bahar",
    "upar", "neeche", "aage", "peeche", "paas", "door", "saath", "bina", "liye",

    # Adjectives & adverbs
    "bahut", "bada", "badi", "bade", "chota", "choti", "chote", "accha", "achhi", "achhe",
    "bura", "buri", "bure", "sahi", "galat", "theek", "thik", "sundar", "kharab", "mehnga",
    "sasta", "naya", "nayi", "naye", "purana", "purani", "purane", "asli", "nakli", "poora",
    "aadha", "thoda", "zyada", "kam", "jaldi", "dheere", "aaram", "mushkil", "aasan", "pata",
}

# English common words commonly used in Hinglish discourse
ENGLISH_COMMON_WORDS = {
    "the", "be", "to", "of", "and", "a", "in", "that", "have", "i", "it", "for", "not", "on",
    "with", "he", "as", "you", "do", "at", "this", "but", "his", "by", "from", "they", "we",
    "say", "her", "she", "or", "an", "will", "my", "one", "all", "would", "there", "their",
    "what", "so", "up", "out", "if", "about", "who", "get", "which", "go", "me", "when",
    "make", "can", "like", "time", "no", "just", "him", "know", "take", "people", "into",
    "year", "your", "good", "some", "could", "them", "see", "other", "than", "then", "now",
    "look", "only", "come", "its", "over", "think", "also", "back", "after", "use", "two",
    "how", "our", "work", "first", "well", "way", "even", "new", "want", "because", "any",
    "these", "give", "day", "most", "us", "is", "are", "was", "were", "been", "has", "had",
    "movie", "film", "actor", "scene", "song", "order", "delivery", "product", "quality",
    "app", "update", "service", "customer", "support", "refund", "price", "money", "item",
    "phone", "screen", "camera", "battery", "box", "package", "super", "awesome", "great",
    "best", "worst", "bad", "slow", "fast", "love", "hate", "recommend", "waste", "cheat",
    "fraud", "scam", "issue", "problem", "broken", "delay", "agent", "call", "chat", "email"
}

# Polarity lexicon with weights (-1.0 to 1.0) for both English & Romanized Hindi
SENTIMENT_LEXICON = {
    # Positive Hindi
    "accha": 0.7, "achha": 0.7, "achhi": 0.7, "achhe": 0.7, "acha": 0.7,
    "badhiya": 0.85, "badiya": 0.85, "zabardast": 0.9, "jhakaas": 0.85,
    "mast": 0.8, "shandar": 0.85, "sundar": 0.7, "pyara": 0.75, "pyari": 0.75,
    "khoobsurat": 0.8, "lajawaab": 0.9, "dumdaar": 0.8, "sahi": 0.6,
    "mazaa": 0.75, "maza": 0.75, "khushi": 0.8, "sukoon": 0.8, "tareef": 0.7,
    "shukriya": 0.65, "dhanyawad": 0.65, "pasand": 0.7, "aabhar": 0.6,

    # Positive English
    "good": 0.6, "great": 0.8, "awesome": 0.9, "amazing": 0.9, "super": 0.75,
    "excellent": 0.9, "love": 0.85, "loved": 0.85, "best": 0.9, "fantastic": 0.9,
    "wonderful": 0.85, "perfect": 0.9, "nice": 0.5, "smooth": 0.6, "fast": 0.5,
    "helpful": 0.7, "happy": 0.75, "satisfied": 0.7, "gem": 0.8, "brilliant": 0.85,

    # Negative Hindi
    "bura": -0.7, "buri": -0.7, "bure": -0.7, "kharab": -0.8, "khrab": -0.8,
    "bekaar": -0.85, "bekar": -0.85, "ghatiya": -0.9, "bakwas": -0.85,
    "fuddu": -0.8, "chutiya": -0.95, "chori": -0.8, "dhokha": -0.9, "loot": -0.8,
    "pareshan": -0.7, "musibat": -0.7, "dikkad": -0.6, "dikkat": -0.65, "dard": -0.6,
    "gussa": -0.75, "sharam": -0.7, "faltu": -0.75, "nuksan": -0.7, "nakli": -0.75,
    "ganda": -0.75, "gandi": -0.75, "thanda": -0.4, "barbaad": -0.9, "barbad": -0.9,

    # Negative English
    "bad": -0.6, "worst": -0.95, "terrible": -0.9, "horrible": -0.9, "poor": -0.65,
    "pathetic": -0.9, "slow": -0.5, "broken": -0.75, "damage": -0.75, "damaged": -0.8,
    "fake": -0.8, "scam": -0.9, "fraud": -0.95, "cheater": -0.9, "cheat": -0.85,
    "hate": -0.85, "hated": -0.85, "waste": -0.8, "useless": -0.85, "regret": -0.7,
    "complaint": -0.6, "disappointed": -0.8, "disappointing": -0.8, "annoying": -0.7,
    "delayed": -0.55, "delay": -0.55, "fail": -0.75, "failed": -0.75
}

# Negation terms that flip the valence of following 1-3 words
NEGATION_TOKENS = {
    "nahi", "nahin", "nhi", "nai", "nhn", "mat", "na", "never", "not", "no", "neither", "nor", "bina"
}

# Intensifier multipliers
INTENSIFIERS = {
    "bahut": 1.5, "bht": 1.5, "bohot": 1.5, "extremely": 1.8, "very": 1.5,
    "super": 1.4, "bilkul": 1.6, "too": 1.3, "so": 1.3, "ekdum": 1.6, "zyada": 1.3
}

# Obfuscated character and leetspeak substitution mappings
LEET_SUBSTITUTIONS = {
    "@": "a", "4": "a", "*": "", "0": "o", "1": "i", "!": "i", "3": "e", "$": "s",
    "5": "s", "7": "t", "8": "b", "+": "t", "v": "u"
}

# Hinglish Abusive / Toxic Root words and Obfuscated patterns
TOXIC_ROOTS = [
    # Hindi/Hinglish profanity roots
    "chutiya", "chootiya", "chutya", "chuty", "chutiye", "bhenchod", "behenchod",
    "bc", "b*c", "b.c", "bhen ch**", "madarchod", "madar chod", "mc", "m*c",
    "gaand", "gand", "g@@nd", "bhosdike", "bhosdi", "bsdk", "b.s.d.k", "b*sdk",
    "harami", "haraami", "kutta", "kutti", "kamina", "kamine", "randi", "raand",
    "saala", "saale", "sala", "sale", "lauda", "loda", "lund", "jhaatu", "jhatu",
    "tatte", "tatti", "gadha", "suar", "hijra", "terimaaki",

    # English abusive roots common in code-mixed hate
    "asshole", "bitch", "bastard", "fuck", "fucking", "fcker", "f*ck", "f**k",
    "dick", "pussy", "cunt", "motherfucker", "retard", "moron", "idiot", "bloody",
    "whore", "slut", "scumbag", "kill yourself", "die idiot"
]

# Intent classification rules & keywords
INTENT_KEYWORDS = {
    "delivery_complaint": [
        "delivery", "deliver", "late", "aaya", "aayi", "pahucha", "pahuncha",
        "nahi mila", "not arrived", "delay", "order abhi tak", "kaha hai mera",
        "kab aayega", "shipment", "courier", "rider", "tracking", "status", "dispatch"
    ],
    "refund_request": [
        "refund", "wapas", "paise", "money back", "return", "replace", "exchange",
        "reimburse", "paise wapas", "refund karo", "return pickup", "wrong item"
    ],
    "payment_issue": [
        "payment", "money debited", "paise kat gaye", "failed transaction",
        "upi", "card charge", "double payment", "amount deducted", "deducted", "otp"
    ],
    "cancellation": [
        "cancel", "radd", "band karo", "cancel kardo", "stop order", "cancellation",
        "galti se order", "dont want anymore"
    ],
    "general_inquiry": [
        "kya price", "price kya", "details", "info", "specification", "warranty",
        "discount", "offer", "coupon", "code", "available", "kab tak milega"
    ],
    "praise_feedback": [
        "love this", "great job", "shandar", "zabardast", "best service",
        "thank you", "thanks", "dhanyawad", "happy with service", "awesome product"
    ]
}
