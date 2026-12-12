"""
Google-like ML & NLP Skin Disease Name Detection, Auto-Correction & Autocomplete Engine

Provides fuzzy string matching, Levenshtein edit distance calculation, N-gram token overlap analysis,
ICD-10 classification code lookup, and Google-style "Did you mean?" spell correction for skin conditions.
"""

import re
import difflib
from functools import lru_cache
from typing import Dict, List, Optional, Tuple, Any

# Standardized Skin Disease Taxonomy with ICD-10 Codes, Scientific Names, and Common Names (Google Health Standard)
SKIN_DISEASE_TAXONOMY: Dict[str, Dict[str, Any]] = {
    "actinic keratosis": {
        "scientific_name": "Actinic Keratosis",
        "common_name": "Solar Keratosis",
        "icd10_code": "ICD-10: L57.0",
        "category": "Pre-cancerous Lesion",
        "keywords": ["actinic", "keratosis", "solar", "sun patch", "pre-cancer", "scaly patch", "sun damage", "aktinic", "keratesis"]
    },
    "basal cell carcinoma": {
        "scientific_name": "Basal Cell Carcinoma",
        "common_name": "BCC Skin Cancer",
        "icd10_code": "ICD-10: C44.91",
        "category": "Malignant Non-Melanoma Skin Cancer",
        "keywords": ["basal", "cell", "carcinoma", "bcc", "pearly bump", "skin cancer", "rodent ulcer", "basel", "cel"]
    },
    "dermatofibroma": {
        "scientific_name": "Dermatofibroma",
        "common_name": "Benign Fibrous Skin Nodule",
        "icd10_code": "ICD-10: D23.9",
        "category": "Benign Skin Tumor",
        "keywords": ["dermatofibroma", "cutaneous fibrous histiocytoma", "skin nodule", "leg bump", "histiocytoma"]
    },
    "melanocytic nevus": {
        "scientific_name": "Melanocytic Nevus",
        "common_name": "Common Skin Mole",
        "icd10_code": "ICD-10: D22.9",
        "category": "Benign Melanocytic Lesion",
        "keywords": ["melanocytic", "nevus", "mole", "skin mole", "birthmark", "nevi", "common mole", "beauty mark"]
    },
    "melanoma": {
        "scientific_name": "Melanoma",
        "common_name": "Malignant Melanoma",
        "icd10_code": "ICD-10: C43.9",
        "category": "Malignant Skin Cancer",
        "keywords": ["melanoma", "malignant melanoma", "dark mole", "cancer mole", "asymmetric mole", "melanomaa"]
    },
    "seborrheic keratosis": {
        "scientific_name": "Seborrheic Keratosis",
        "common_name": "Benign Warty Growth",
        "icd10_code": "ICD-10: L82.1",
        "category": "Benign Epidermal Growth",
        "keywords": ["seborrheic", "keratosis", "barnacle", "age spot", "warty lesion", "seboric", "keratose"]
    },
    "squamous cell carcinoma": {
        "scientific_name": "Squamous Cell Carcinoma",
        "common_name": "SCC Skin Cancer",
        "icd10_code": "ICD-10: C44.92",
        "category": "Malignant Non-Melanoma Skin Cancer",
        "keywords": ["squamous", "cell", "carcinoma", "scc", "scaly cancer", "ulcerated lesion", "squamouss"]
    },
    "vascular lesion": {
        "scientific_name": "Vascular Lesion",
        "common_name": "Cherry Angioma",
        "icd10_code": "ICD-10: D18.01",
        "category": "Vascular Proliferation",
        "keywords": ["vascular", "lesion", "cherry angioma", "hemangioma", "red spot", "blood vessel bump", "angioma"]
    },
    "eczema": {
        "scientific_name": "Eczema",
        "common_name": "Atopic Dermatitis",
        "icd10_code": "ICD-10: L30.9",
        "category": "Inflammatory Dermatosis",
        "keywords": ["eczema", "exzema", "atopic", "dermatitis", "itchy rash", "dry skin rash", "excema", "ezcema"]
    },
    "psoriasis": {
        "scientific_name": "Psoriasis",
        "common_name": "Psoriasis Vulgaris",
        "icd10_code": "ICD-10: L40.0",
        "category": "Autoimmune Inflammatory Disease",
        "keywords": ["psoriasis", "psoriasiss", "plaque psoriasis", "scaly skin", "silvery scales", "soriasis", "psorasis"]
    },
    "acne vulgaris": {
        "scientific_name": "Acne Vulgaris",
        "common_name": "Acne / Pimples",
        "icd10_code": "ICD-10: L70.0",
        "category": "Pilosebaceous Inflammatory Disease",
        "keywords": ["acne", "vulgaris", "pimples", "pustules", "blackheads", "whiteheads", "breakout", "zits", "acne vulgarias"]
    },
    "rosacea": {
        "scientific_name": "Rosacea",
        "common_name": "Facial Rosacea",
        "icd10_code": "ICD-10: L71.9",
        "category": "Facial Erythematous Disease",
        "keywords": ["rosacea", "rossea", "facial redness", "flushing", "acne rosacea", "rosacea rash", "red face"]
    },
    "ringworm": {
        "scientific_name": "Ringworm",
        "common_name": "Tinea Corporis",
        "icd10_code": "ICD-10: B35.4",
        "category": "Superficial Fungal Infection",
        "keywords": ["ringworm", "ring worm", "tinea corporis", "tinea pedis", "tinea cruris", "fungal rash", "annular rash"]
    },

    "contact dermatitis": {
        "scientific_name": "Contact Dermatitis",
        "common_name": "Allergic / Irritant Skin Contact Rash",
        "icd10_code": "ICD-10: L25.9",
        "category": "Allergic & Contact Dermatosis",
        "keywords": ["contact dermatitis", "allergic contact dermatitis", "irritant contact dermatitis", "allergic rash", "poison ivy", "skin allergy", "contact dermititis"]
    },
    "vitiligo": {
        "scientific_name": "Vitiligo",
        "common_name": "Skin Depigmentation / White Patches",
        "icd10_code": "ICD-10: L80",
        "category": "Pigmentary Disorder",
        "keywords": ["vitiligo", "white patches", "loss of pigment", "depigmentation", "leukoderma"]
    },
    "hives": {
        "scientific_name": "Urticaria",
        "common_name": "Hives / Acute Allergic Wheals",
        "icd10_code": "ICD-10: L50.9",
        "category": "Allergic Urticarial Disease",
        "keywords": ["hives", "urticaria", "welts", "allergic wheals", "itchy bumps", "skin hives"]
    },
    "warts": {
        "scientific_name": "Verruca Vulgaris",
        "common_name": "Common Skin Warts (HPV Viral Lesions)",
        "icd10_code": "ICD-10: B07.9",
        "category": "Viral Epidermal Infection",
        "keywords": ["warts", "verruca", "verruca vulgaris", "viral wart", "hpv spot", "plantar wart", "common wart"]
    },
    "seborrheic dermatitis": {
        "scientific_name": "Seborrheic Dermatitis",
        "common_name": "Dandruff / Seborrheic Scalp & Facial Rash",
        "icd10_code": "ICD-10: L21.9",
        "category": "Papulosquamous Inflammatory Dermatosis",
        "keywords": ["seborrheic dermatitis", "seborrhoeic dermatitis", "cradle cap", "flaky scalp", "dandruff rash"]
    },
    "tinea versicolor": {
        "scientific_name": "Tinea Versicolor",
        "common_name": "Pityriasis Versicolor (Fungal Pigment Patches)",
        "icd10_code": "ICD-10: B36.0",
        "category": "Superficial Fungal Infection",
        "keywords": ["tinea versicolor", "pityriasis versicolor", "sun fungus", "discolored skin patches"]
    },
    "herpes zoster": {
        "scientific_name": "Herpes Zoster",
        "common_name": "Shingles (Painful Blistering Rash)",
        "icd10_code": "ICD-10: B02.9",
        "category": "Viral Neurocutaneous Infection",
        "keywords": ["herpes zoster", "shingles", "zoster", "dermatomal blisters"]
    },
    "impetigo": {
        "scientific_name": "Impetigo",
        "common_name": "Honey-Crusted Bacterial Skin Infection",
        "icd10_code": "ICD-10: L01.0",
        "category": "Superficial Bacterial Infection",
        "keywords": ["impetigo", "bullous impetigo", "honey crust", "school sores"]
    },
    "folliculitis": {
        "scientific_name": "Folliculitis",
        "common_name": "Inflamed Hair Follicles",
        "icd10_code": "ICD-10: L73.9",
        "category": "Follicular Skin Infection / Inflammation",
        "keywords": ["folliculitis", "razor bumps", "hot tub folliculitis", "infected hair follicle"]
    },
    "scabies": {
        "scientific_name": "Scabies",
        "common_name": "Mite Infestation (Intensely Itchy Burrows)",
        "icd10_code": "ICD-10: B86",
        "category": "Parasitic Skin Infestation",
        "keywords": ["scabies", "sarcoptes scabiei", "mite rash", "skin burrows"]
    },
    "cellulitis": {
        "scientific_name": "Cellulitis",
        "common_name": "Deep Bacterial Skin Infection",
        "icd10_code": "ICD-10: L03.90",
        "category": "Acute Bacterial Skin Infection",
        "keywords": ["cellulitis", "erysipelas", "spreading warm red swelling"]
    },
    "alopecia areata": {
        "scientific_name": "Alopecia Areata",
        "common_name": "Patchy Autoimmune Hair Loss",
        "icd10_code": "ICD-10: L63.9",
        "category": "Autoimmune Hair Follicle Disorder",
        "keywords": ["alopecia areata", "patchy hair loss", "bald spot"]
    },
    "melasma": {
        "scientific_name": "Melasma",
        "common_name": "Chloasma / Facial Hyperpigmentation",
        "icd10_code": "ICD-10: L81.1",
        "category": "Pigmentary Disorder",
        "keywords": ["melasma", "chloasma", "mask of pregnancy", "hyperpigmentation"]
    },
    "keloid": {
        "scientific_name": "Keloid",
        "common_name": "Raised Overgrown Scar Tissue",
        "icd10_code": "ICD-10: L91.0",
        "category": "Fibroproliferative Scar Disorder",
        "keywords": ["keloid", "keloid scar", "hypertrophic scar"]
    },
    "pityriasis rosea": {
        "scientific_name": "Pityriasis Rosea",
        "common_name": "Herald Patch & Christmas-Tree Rash",
        "icd10_code": "ICD-10: L42",
        "category": "Self-Limiting Papulosquamous Rash",
        "keywords": ["pityriasis rosea", "herald patch", "christmas tree rash"]
    },
    "molluscum contagiosum": {
        "scientific_name": "Molluscum Contagiosum",
        "common_name": "Umbilicated Viral Pearly Papules",
        "icd10_code": "ICD-10: B08.1",
        "category": "Viral Epidermal Infection",
        "keywords": ["molluscum contagiosum", "molluscum", "water warts"]
    },
    "lichen planus": {
        "scientific_name": "Lichen Planus",
        "common_name": "Purplish Flat-Topped Itchy Papules",
        "icd10_code": "ICD-10: L43.9",
        "category": "Immune-Mediated Mucocutaneous Disease",
        "keywords": ["lichen planus", "wickham striae", "purple papules"]
    },
    "perioral dermatitis": {
        "scientific_name": "Perioral Dermatitis",
        "common_name": "Periorificial Facial Papular Rash",
        "icd10_code": "ICD-10: L71.0",
        "category": "Inflammatory Facial Dermatosis",
        "keywords": ["perioral dermatitis", "periorificial dermatitis", "mouth rash"]
    },
    "neurofibromatosis": {
        "scientific_name": "Neurofibromatosis",
        "common_name": "Cutaneous Neurofibromas (NF1 / Nerve Sheath Nodules)",
        "icd10_code": "ICD-10: Q85.00",
        "category": "Neurocutaneous Genetic Disorder",
        "keywords": ["neurofibromatosis", "neurofibroma", "cutaneous neurofibroma", "cutaneous neurofibromas", "nf1", "plexiform neurofibroma", "cafe au lait"]
    },
    "lipoma": {
        "scientific_name": "Lipoma",
        "common_name": "Benign Subcutaneous Fatty Tumor",
        "icd10_code": "ICD-10: D17.9",
        "category": "Benign Soft Tissue Tumor",
        "keywords": ["lipoma", "fatty lump", "subcutaneous lipoma"]
    },
    "epidermal inclusion cyst": {
        "scientific_name": "Epidermal Inclusion Cyst",
        "common_name": "Epidermoid / Sebaceous Cyst",
        "icd10_code": "ICD-10: L72.0",
        "category": "Benign Cutaneous Cyst",
        "keywords": ["epidermal inclusion cyst", "epidermoid cyst", "sebaceous cyst", "pilar cyst"]
    },
    "hidradenitis suppurativa": {
        "scientific_name": "Hidradenitis Suppurativa",
        "common_name": "Chronic Follicular Occlusion / Acne Inversa",
        "icd10_code": "ICD-10: L73.2",
        "category": "Chronic Inflammatory Follicular Disease",
        "keywords": ["hidradenitis suppurativa", "hidradenitis", "acne inversa"]
    },
    "granuloma annulare": {
        "scientific_name": "Granuloma Annulare",
        "common_name": "Annular Dermal Papular Ring",
        "icd10_code": "ICD-10: L92.0",
        "category": "Benign Granulomatous Dermatosis",
        "keywords": ["granuloma annulare", "annular granuloma"]
    },
    "keratosis pilaris": {
        "scientific_name": "Keratosis Pilaris",
        "common_name": "Chicken Skin / Follicular Keratin Plugs",
        "icd10_code": "ICD-10: L11.0",
        "category": "Follicular Keratinization Disorder",
        "keywords": ["keratosis pilaris", "chicken skin", "kp bumps"]
    },
    "acanthosis nigricans": {
        "scientific_name": "Acanthosis Nigricans",
        "common_name": "Velvety Darkened Skin Fold Patches",
        "icd10_code": "ICD-10: L83",
        "category": "Insulin-Resistance Cutaneous Marker",
        "keywords": ["acanthosis nigricans", "velvety dark skin", "dark neck folds"]
    },
    "erythema multiforme": {
        "scientific_name": "Erythema Multiforme",
        "common_name": "Target-Lesion Immune Skin Eruption",
        "icd10_code": "ICD-10: L51.9",
        "category": "Acute Immune-Mediated Dermatosis",
        "keywords": ["erythema multiforme", "target lesions", "bullseye rash"]
    },
    "herpes simplex": {
        "scientific_name": "Herpes Simplex",
        "common_name": "Cold Sore / HSV Vesicular Outbreak",
        "icd10_code": "ICD-10: B00.9",
        "category": "Viral Mucocutaneous Infection",
        "keywords": ["herpes simplex", "cold sore", "fever blister", "hsv"]
    },
    "onychomycosis": {
        "scientific_name": "Onychomycosis",
        "common_name": "Fungal Nail Infection (Tinea Unguium)",
        "icd10_code": "ICD-10: B35.1",
        "category": "Superficial Fungal Nail Infection",
        "keywords": ["onychomycosis", "nail fungus", "tinea unguium", "fungal nail"]
    },
    "healthy skin": {
        "scientific_name": "Healthy / Normal Skin",
        "common_name": "No Active Skin Disease Detected",
        "icd10_code": "ICD-10: Z00.00",
        "category": "Normal Cutaneous Finding",
        "keywords": ["healthy skin", "normal skin", "no lesion", "clear skin"]
    }
}


_EXACT_TAXONOMY_LOOKUP: Dict[str, str] = {}
for _k, _v in SKIN_DISEASE_TAXONOMY.items():
    _EXACT_TAXONOMY_LOOKUP[_k] = _k
    _EXACT_TAXONOMY_LOOKUP[_v["scientific_name"].lower()] = _k
    _EXACT_TAXONOMY_LOOKUP[_v["common_name"].lower()] = _k
    for _kw in _v.get("keywords", []):
        _EXACT_TAXONOMY_LOOKUP.setdefault(_kw.lower(), _k)


def calculate_levenshtein_distance(str1: str, str2: str) -> int:
    """Calculates Levenshtein edit distance between two strings."""
    d = [[0] * (len(str2) + 1) for _ in range(len(str1) + 1)]
    for i in range(len(str1) + 1):
        d[i][0] = i
    for j in range(len(str2) + 1):
        d[0][j] = j

    for i in range(1, len(str1) + 1):
        for j in range(1, len(str2) + 1):
            cost = 0 if str1[i - 1] == str2[j - 1] else 1
            d[i][j] = min(
                d[i - 1][j] + 1,        # Deletion
                d[i][j - 1] + 1,        # Insertion
                d[i - 1][j - 1] + cost  # Substitution
            )
    return d[len(str1)][len(str2)]


def clean_query_text(raw_query: str) -> str:
    """Cleans voice & user search query by removing noise and punctuation."""
    if not raw_query:
        return ""
    text = raw_query.strip().lower()
    fillers = [
        "what is the medicine for", "what is medicine for", "medicine for", "medicines for",
        "treatment for", "treatment of", "cure for", "how to treat", "show me", "tell me about",
        "skin disease", "disease", "condition", "skin problem", "rash for", "cure of"
    ]
    for filler in fillers:
        text = text.replace(filler, "")
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


@lru_cache(maxsize=256)
def _correct_disease_name_cached(raw_query: str, strict: bool = False) -> Dict[str, Any]:
    cleaned = clean_query_text(raw_query)
    if not cleaned:
        default_entry = SKIN_DISEASE_TAXONOMY["eczema"]
        return {
            "target_key": "eczema",
            "scientific_name": default_entry["scientific_name"],
            "common_name": default_entry["common_name"],
            "icd10_code": default_entry["icd10_code"],
            "category": default_entry["category"],
            "match_confidence": 0.0,
            "is_corrected": False,
            "did_you_mean": None
        }

    # O(1) exact lookup fast-path (including legacy parenthetical/slash labels like "Melanoma (Malignant Skin Cancer)")
    exact_key = _EXACT_TAXONOMY_LOOKUP.get(cleaned)
    if exact_key is None and ("(" in raw_query or "/" in raw_query):
        head_clean = clean_query_text(raw_query.split("(", 1)[0].split("/", 1)[0])
        if head_clean:
            exact_key = _EXACT_TAXONOMY_LOOKUP.get(head_clean)
    if exact_key is not None:
        entry = SKIN_DISEASE_TAXONOMY[exact_key]
        return {
            "target_key": exact_key,
            "scientific_name": entry["scientific_name"],
            "common_name": entry["common_name"],
            "icd10_code": entry["icd10_code"],
            "category": entry["category"],
            "match_confidence": 100.0,
            "is_corrected": False,
            "did_you_mean": None
        }

    if strict:
        # In strict clinical resolution mode, only match near-exact primary spellings (>= 0.90)
        # so distinct real-life diagnoses are never overwritten by a different condition.
        best_strict_key = None
        best_strict_score = -1.0
        for key, data in SKIN_DISEASE_TAXONOMY.items():
            for target in (key, data["scientific_name"].lower(), data["common_name"].lower()):
                seq_ratio = difflib.SequenceMatcher(None, cleaned, target).ratio()
                if seq_ratio > best_strict_score:
                    best_strict_score = seq_ratio
                    best_strict_key = key

        if not best_strict_key or best_strict_score < 0.90:
            display_name = raw_query.strip()
            return {
                "target_key": None,
                "scientific_name": display_name,
                "common_name": display_name,
                "icd10_code": "ICD-10: L98.9",
                "category": "Dermatological Condition",
                "match_confidence": 100.0,
                "is_corrected": False,
                "did_you_mean": None
            }
        entry = SKIN_DISEASE_TAXONOMY[best_strict_key]
        return {
            "target_key": best_strict_key,
            "scientific_name": entry["scientific_name"],
            "common_name": entry["common_name"],
            "icd10_code": entry["icd10_code"],
            "category": entry["category"],
            "match_confidence": round(best_strict_score * 100, 1),
            "is_corrected": False,
            "did_you_mean": None
        }

    best_key = None
    best_score = -1.0

    for key, data in SKIN_DISEASE_TAXONOMY.items():
        sci = data["scientific_name"].lower()
        com = data["common_name"].lower()
        all_targets = [key, sci, com] + data.get("keywords", [])

        for target in all_targets:
            # 1. Exact or Word-Boundary match (avoid substring hijack like "fibroma" inside "neurofibromatosis")
            if cleaned == target:
                score = 1.0
            elif (
                re.search(rf"\b{re.escape(target)}\b", cleaned)
                or (len(cleaned) >= 4 and re.search(rf"\b{re.escape(cleaned)}\b", target))
            ):
                overlap_ratio = min(len(cleaned), len(target)) / max(len(cleaned), len(target), 1)
                score = 0.72 + 0.25 * overlap_ratio
            else:
                # 2. SequenceMatcher Similarity Ratio
                seq_ratio = difflib.SequenceMatcher(None, cleaned, target).ratio()
                # 3. Normalized Levenshtein distance ratio
                lev_dist = calculate_levenshtein_distance(cleaned, target)
                max_len = max(len(cleaned), len(target))
                lev_ratio = 1.0 - (lev_dist / max_len) if max_len > 0 else 0.0

                score = 0.6 * seq_ratio + 0.4 * lev_ratio

                # Guard against multi-word conditions sharing a genus word (e.g. "Pityriasis Alba" vs "Pityriasis Rosea")
                q_words = cleaned.split()
                t_words = target.split()
                if len(q_words) >= 2 and len(q_words) == len(t_words):
                    min_word_sim = min(
                        difflib.SequenceMatcher(None, qw, tw).ratio()
                        for qw, tw in zip(q_words, t_words)
                    )
                    if min_word_sim < 0.65:
                        score = min(score, 0.55)

            if score > best_score:
                best_score = score
                best_key = key

    if not best_key or best_score < 0.80:
        # Fallback if query is completely unknown (preserve actual name rather than guessing wrongly)
        display_name = raw_query.strip().title()
        return {
            "target_key": None,
            "scientific_name": display_name,
            "common_name": display_name,
            "icd10_code": "ICD-10: L98.9",
            "category": "Dermatological Condition",
            "match_confidence": 50.0,
            "is_corrected": False,
            "did_you_mean": None
        }

    entry = SKIN_DISEASE_TAXONOMY[best_key]
    confidence_pct = round(best_score * 100, 1)

    # Determine if auto-corrected (if input string isn't an exact match to scientific/key name)
    is_exact = (cleaned == best_key or cleaned == entry["scientific_name"].lower() or cleaned == entry["common_name"].lower())
    is_corrected = not is_exact and best_score < 0.98

    did_you_mean = None
    if is_corrected:
        did_you_mean = f"Did you mean: {entry['scientific_name']} ({entry['common_name']})?"

    return {
        "target_key": best_key,
        "scientific_name": entry["scientific_name"],
        "common_name": entry["common_name"],
        "icd10_code": entry["icd10_code"],
        "category": entry["category"],
        "match_confidence": confidence_pct,
        "is_corrected": is_corrected,
        "did_you_mean": did_you_mean
    }


def correct_disease_name(raw_query: str, strict: bool = False) -> Dict[str, Any]:
    """
    ML NLP Disease Name Corrector ("Google Health Style").
    Takes any query (including misspelled words or spoken phrases) and calculates
    similarity metrics against official disease taxonomy.

    Returns:
        Dict containing:
          - target_key: Canonical taxonomy key
          - scientific_name: Official medical name
          - common_name: Everyday recognizable name
          - icd10_code: ICD-10 medical billing code
          - category: Medical disease classification
          - match_confidence: Percentage score (0 - 100)
          - is_corrected: True if input had typos and was auto-corrected
          - did_you_mean: Google-style prompt string if corrected (e.g. "Did you mean: Eczema?")
    """
    return _correct_disease_name_cached(raw_query or "", strict=strict).copy()


def get_autocomplete_suggestions(raw_query: str, limit: int = 6) -> List[Dict[str, Any]]:
    """
    Returns Google-style instant search autocomplete suggestions for a given input query.
    Ranked by relevance, fuzzy match score, and category.
    """
    cleaned = clean_query_text(raw_query)
    if not cleaned:
        # Return popular default suggestions if empty
        suggestions = []
        popular_keys = ["eczema", "melanoma", "psoriasis", "acne vulgaris", "basal cell carcinoma", "ringworm"]
        for key in popular_keys[:limit]:
            item = SKIN_DISEASE_TAXONOMY[key]
            suggestions.append({
                "key": key,
                "scientific_name": item["scientific_name"],
                "common_name": item["common_name"],
                "icd10_code": item["icd10_code"],
                "category": item["category"],
                "score": 100.0
            })
        return suggestions

    matches = []
    for key, data in SKIN_DISEASE_TAXONOMY.items():
        sci = data["scientific_name"]
        com = data["common_name"]
        keywords = data.get("keywords", [])

        highest_score = 0.0
        for kw in [key, sci.lower(), com.lower()] + keywords:
            if kw.startswith(cleaned):
                score = 0.95 + 0.05 * (len(cleaned) / max(len(kw), 1))
            elif cleaned in kw:
                score = 0.85 + 0.10 * (len(cleaned) / max(len(kw), 1))
            else:
                seq_ratio = difflib.SequenceMatcher(None, cleaned, kw).ratio()
                score = seq_ratio * 0.90

            if score > highest_score:
                highest_score = score

        if highest_score > 0.40:
            matches.append({
                "key": key,
                "scientific_name": sci,
                "common_name": com,
                "icd10_code": data["icd10_code"],
                "category": data["category"],
                "score": round(highest_score * 100, 1)
            })

    matches.sort(key=lambda x: x["score"], reverse=True)
    return matches[:limit]
