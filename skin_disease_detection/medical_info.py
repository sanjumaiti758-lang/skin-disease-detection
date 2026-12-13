"""
Medical Information System for Skin Disease Classification
Provides clinical context, suggested medicines, recommended medical specialists,
diagnostic tests, ICD-10 medical coding, and urgency levels for classified skin conditions.

NOTE: All information provided is for educational and guidance purposes only.
Patients must consult a qualified medical professional or dermatologist for official diagnosis and prescriptions.
"""

import os
import json
import threading
import tempfile

try:
    from .disease_nlp import correct_disease_name
except (ImportError, ValueError):
    try:
        from disease_nlp import correct_disease_name
    except ImportError:
        from skin_disease_detection.disease_nlp import correct_disease_name


MEDICAL_DATABASE = {
    "actinic keratosis": {
        "disease_name": "Actinic Keratosis",
        "scientific_name": "Actinic Keratosis",
        "common_name": "Solar Keratosis (Pre-cancerous Skin Patch)",
        "icd10_code": "ICD-10: L57.0",
        "category": "Pre-cancerous Lesion",
        "urgency": "High Priority",
        "urgency_level": "high",
        "department": "Dermatology / Surgical Dermatology",
        "specialist": "Dermatologist",
        "medicines": [
            "Topical 5-Fluorouracil (Efudex, Carac)",
            "Imiquimod Cream (Aldara)",
            "Tirbanibulin Ointment (Klisyri)",
            "Diclofenac Sodium Gel (Solaraze)",
            "Broad-Spectrum SPF 50+ Sunscreen"
        ],
        "diagnostic_tests": [
            "Dermoscopy Examination",
            "Skin Punch Biopsy (to rule out Squamous Cell Carcinoma)",
            "Clinical Visual Examination"
        ],
        "care_tips": [
            "Avoid direct sunlight exposure between 10 AM and 4 PM.",
            "Wear protective clothing, broad-brimmed hats, and UV-blocking sunglasses.",
            "Do not pick, scratch, or try to peel off rough lesions."
        ],
        "description": "Pre-cancerous rough, scaly patches caused by long-term ultraviolet (UV) exposure. Requires prompt evaluation by a dermatologist to prevent progression to skin cancer."
    },

    "basal cell carcinoma": {
        "disease_name": "Basal Cell Carcinoma",
        "scientific_name": "Basal Cell Carcinoma",
        "common_name": "BCC Skin Cancer (Pearly Nodule)",
        "icd10_code": "ICD-10: C44.91",
        "category": "Malignant Non-Melanoma Skin Cancer",
        "urgency": "Immediate Evaluation Required",
        "urgency_level": "immediate",
        "department": "Dermatology / Surgical Oncology",
        "specialist": "Dermatologist / Mohs Surgeon",
        "medicines": [
            "Topical Imiquimod 5% Cream (for superficial BCC)",
            "Topical 5-Fluorouracil (5-FU)",
            "Targeted Oral Inhibitors (Vismodegib / Sonidegib - for advanced cases)",
            "Post-surgical Antiseptic Ointment (Mupirocin)"
        ],
        "diagnostic_tests": [
            "Skin Biopsy (Shave or Punch Biopsy)",
            "Dermoscopy",
            "Histopathological Examination"
        ],
        "care_tips": [
            "Schedule an urgent dermatological appointment for Mohs surgery or excision evaluation.",
            "Keep the affected area clean, dry, and protected from sun exposure.",
            "Monitor for bleeding, ulceration, or changes in lesion size."
        ],
        "description": "The most common form of skin cancer, usually presenting as a pearly or waxy bump. Early medical intervention leads to high cure rates with minimal scarring."
    },

    "dermatofibroma": {
        "disease_name": "Dermatofibroma",
        "scientific_name": "Dermatofibroma",
        "common_name": "Benign Fibrous Skin Nodule",
        "icd10_code": "ICD-10: D23.9",
        "category": "Benign Skin Tumor",
        "urgency": "Routine Consultation",
        "urgency_level": "routine",
        "department": "General Dermatology",
        "specialist": "Dermatologist / General Practitioner",
        "medicines": [
            "Topical Hydrocortisone (if mildly itchy)",
            "Soothing Emollient Creams",
            "Over-the-counter Pain Relievers (Acetaminophen - if tender)"
        ],
        "diagnostic_tests": [
            "Clinical Dermoscopy ('Pinch Sign' test)",
            "Excisional Biopsy (only if diagnostic uncertainty exists)"
        ],
        "care_tips": [
            "Usually harmless and benign; no aggressive treatment needed unless symptomatic.",
            "Avoid rubbing or traumatizing the nodule.",
            "Consult a doctor if it changes rapidly in color, size, or bleeds."
        ],
        "description": "A common, harmless, firm nodule often appearing on the lower legs following minor trauma or insect bites."
    },

    "melanocytic nevus": {
        "disease_name": "Melanocytic Nevus",
        "scientific_name": "Melanocytic Nevus",
        "common_name": "Common Skin Mole / Pigmented Lesion",
        "icd10_code": "ICD-10: D22.9",
        "category": "Benign Melanocytic Lesion",
        "urgency": "Routine Consultation / Monitoring",
        "urgency_level": "routine",
        "department": "Dermatology",
        "specialist": "Dermatologist",
        "medicines": [
            "Broad-Spectrum SPF 50+ Sunscreen",
            "Moisturizing Cream",
            "No routine prescription medication required for benign nevi"
        ],
        "diagnostic_tests": [
            "Dermoscopic Mole Mapping",
            "Skin Biopsy (if ABCDE criteria show atypical signs)"
        ],
        "care_tips": [
            "Monitor regularly using the ABCDE rule (Asymmetry, Border, Color, Diameter, Evolving).",
            "Apply daily sunscreen to prevent UV-induced atypical changes.",
            "Seek immediate checkup if the mole bleeds, oozes, or darkens rapidly."
        ],
        "description": "A benign, dark skin growth formed by clusters of pigment-producing cells (melanocytes)."
    },

    "melanoma": {
        "disease_name": "Melanoma",
        "scientific_name": "Melanoma",
        "common_name": "Malignant Melanoma (Pigmented Skin Cancer)",
        "icd10_code": "ICD-10: C43.9",
        "category": "Malignant Skin Cancer",
        "urgency": "CRITICAL - Immediate Urgent Oncology Referral",
        "urgency_level": "immediate",
        "department": "Dermatology / Surgical Oncology",
        "specialist": "Dermatologist / Surgical Oncologist",
        "medicines": [
            "Immunotherapy (Pembrolizumab, Nivolumab, Ipilimumab)",
            "Targeted Therapy (Dabrafenib, Trametinib - for BRAF mutation positive)",
            "Chemotherapy Agents (Dacarbazine - advanced stages)",
            "Post-biopsy Antibiotic Care"
        ],
        "diagnostic_tests": [
            "Excisional Skin Biopsy",
            "Full-Body Dermoscopy & Sentinel Lymph Node Biopsy",
            "PET-CT / MRI Scans (Staging Evaluation)"
        ],
        "care_tips": [
            "DO NOT DELAY: Visit an oncologist or specialist dermatologist immediately.",
            "Protect lesion completely from mechanical friction and sun.",
            "Bring all personal medical and family cancer history to your consultation."
        ],
        "description": "A serious, aggressive form of skin cancer originating in melanocyte cells. Rapid diagnosis and early surgical removal are vital for optimal treatment outcome."
    },

    "seborrheic keratosis": {
        "disease_name": "Seborrheic Keratosis",
        "scientific_name": "Seborrheic Keratosis",
        "common_name": "Benign Warty Age Growth",
        "icd10_code": "ICD-10: L82.1",
        "category": "Benign Epidermal Growth",
        "urgency": "Routine Consultation",
        "urgency_level": "routine",
        "department": "General Dermatology",
        "specialist": "Dermatologist / Primary Care Physician",
        "medicines": [
            "Hydrogen Peroxide 40% Topical Solution (Eskata - in-office)",
            "Emollient Moisturizing Lotions",
            "Topical Antipruritics (Calamine lotion - if irritated)"
        ],
        "diagnostic_tests": [
            "Dermoscopic Evaluation",
            "Shave Biopsy (rarely needed, to confirm benign nature)"
        ],
        "care_tips": [
            "Non-cancerous growths that do not require removal unless irritated or cosmetic.",
            "Avoid scratching or cutting off growths at home to prevent secondary infection.",
            "Consult a doctor if multiple lesions erupt suddenly (Sign of Leser-Trélat)."
        ],
        "description": "A non-cancerous, waxy or greasy skin growth common in older adults, often appearing stuck-on to the skin surface."
    },

    "squamous cell carcinoma": {
        "disease_name": "Squamous Cell Carcinoma",
        "scientific_name": "Squamous Cell Carcinoma",
        "common_name": "SCC Skin Cancer (Scaly Ulcerated Nodule)",
        "icd10_code": "ICD-10: C44.92",
        "category": "Malignant Non-Melanoma Skin Cancer",
        "urgency": "Immediate Evaluation Required",
        "urgency_level": "immediate",
        "department": "Dermatology / Surgical Oncology",
        "specialist": "Dermatologist / Surgical Oncologist",
        "medicines": [
            "Topical 5-Fluorouracil (for Bowen's disease / in situ SCC)",
            "Cemiplimab Immunotherapy (for advanced/metastatic SCC)",
            "Post-surgical Wound Healing Ointments (Mupirocin)"
        ],
        "diagnostic_tests": [
            "Skin Biopsy (Punch or Excisional)",
            "Dermoscopy & Regional Lymph Node Palpation"
        ],
        "care_tips": [
            "Schedule surgical excision or Mohs micrographic surgery promptly.",
            "Keep lesion clean, covered with sterile dressing, and shielded from UV rays.",
            "Watch for deep tender expansion or swollen nearby lymph nodes."
        ],
        "description": "The second most common form of skin cancer, arising from squamous cells. Can metastasize if left untreated."
    },

    "vascular lesion": {
        "disease_name": "Vascular Lesion",
        "scientific_name": "Vascular Lesion",
        "common_name": "Cherry Angioma / Hemangioma (Red Blood Vessel Spot)",
        "icd10_code": "ICD-10: D18.01",
        "category": "Vascular Proliferation",
        "urgency": "Routine Consultation",
        "urgency_level": "routine",
        "department": "Dermatology / Vascular Medicine",
        "specialist": "Dermatologist / Vascular Specialist",
        "medicines": [
            "Topical Timolol Maleate 0.5% Solution (for superficial hemangiomas)",
            "Oral Propranolol (for infantile hemangiomas - under physician supervision)",
            "Laser Therapy / Pulsed Dye Laser (PDL)"
        ],
        "diagnostic_tests": [
            "Dermoscopic Vascular Examination",
            "Cutaneous Ultrasound (for deep vascular anomalies)"
        ],
        "care_tips": [
            "Avoid picking or traumatizing vascular spots to prevent profuse bleeding.",
            "Apply firm pressure with a clean cloth if accidental bleeding occurs.",
            "Consult a specialist if the lesion enlarges rapidly or ulcerates."
        ],
        "description": "Benign growths or malformations composed of blood vessels, including cherry angiomas, hemangiomas, and port-wine stains."
    },

    "eczema": {
        "disease_name": "Eczema",
        "scientific_name": "Eczema",
        "common_name": "Atopic Dermatitis",
        "icd10_code": "ICD-10: L30.9",
        "category": "Inflammatory Dermatosis",
        "urgency": "Moderate Priority",
        "urgency_level": "moderate",
        "department": "Dermatology / Allergy & Immunology",
        "specialist": "Dermatologist / Allergist",
        "medicines": [
            "Topical Corticosteroids (Hydrocortisone 1%, Triamcinolone 0.1%)",
            "Topical Calcineurin Inhibitors (Tacrolimus / Pimecrolimus)",
            "PDE4 Inhibitor (Crisaborole Ointment - Eucrisa)",
            "Biologic Injection (Dupilumab - for moderate to severe cases)",
            "Ceramide-Based Emollient Moisturizer (CeraVe, Cetaphil)"
        ],
        "diagnostic_tests": [
            "Clinical Skin Visual Evaluation",
            "Allergy Patch Testing (if contact allergen suspected)",
            "Serum IgE Blood Test"
        ],
        "care_tips": [
            "Moisturize skin within 3 minutes after bathing using thick fragrance-free creams.",
            "Avoid harsh soaps, synthetic detergents, and wool fabrics.",
            "Keep nails trimmed short to prevent secondary bacterial infection from scratching."
        ],
        "description": "A chronic inflammatory skin condition causing dry, intensely red, itchy, and sensitive skin patches."
    },

    "psoriasis": {
        "disease_name": "Psoriasis",
        "scientific_name": "Psoriasis",
        "common_name": "Psoriasis Vulgaris",
        "icd10_code": "ICD-10: L40.0",
        "category": "Autoimmune Inflammatory Disease",
        "urgency": "Moderate Priority",
        "urgency_level": "moderate",
        "department": "Dermatology / Rheumatology",
        "specialist": "Dermatologist",
        "medicines": [
            "Topical Clobetasol Propionate 0.05% Ointment",
            "Topical Vitamin D Analog (Calcipotriene)",
            "Coal Tar Shampoo & Creams",
            "Systemic Biologics (Adalimumab, Secukinumab, Ustekinumab)",
            "Phototherapy (Narrowband UVB)"
        ],
        "diagnostic_tests": [
            "Clinical Auspitz Sign Test (Punctate bleeding on scale removal)",
            "Skin Biopsy (Histopathology)",
            "Inflammatory Markers (CRP, ESR blood tests)"
        ],
        "care_tips": [
            "Maintain consistent skin hydration with salicylic acid scalp/body oils.",
            "Expose skin to controlled short sun intervals (under medical guidance).",
            "Manage stress levels and refrain from smoking, which can trigger flare-ups."
        ],
        "description": "An autoimmune skin condition that accelerates skin cell lifecycle, leading to thick, silvery scales and itchy red plaques."
    },

    "acne vulgaris": {
        "disease_name": "Acne Vulgaris",
        "scientific_name": "Acne Vulgaris",
        "common_name": "Acne / Pimples",
        "icd10_code": "ICD-10: L70.0",
        "category": "Pilosebaceous Inflammatory Disease",
        "urgency": "Routine Consultation",
        "urgency_level": "routine",
        "department": "General Dermatology",
        "specialist": "Dermatologist",
        "medicines": [
            "Topical Benzoyl Peroxide Gel (2.5% - 5%)",
            "Topical Retinoids (Adapalene 0.1%, Tretinoin 0.025%)",
            "Topical Antibiotics (Clindamycin 1% Solution)",
            "Oral Antibiotics (Doxycycline / Lymecycline)",
            "Oral Isotretinoin (Accutane - for severe nodulocystic acne)"
        ],
        "diagnostic_tests": [
            "Clinical Acne Severity Grading (GAGS Scale)",
            "Hormonal Panel Evaluation (Free Testosterone, DHEAS - if PCOS suspected)"
        ],
        "care_tips": [
            "Wash face twice daily with a mild non-comedogenic foaming cleanser.",
            "NEVER pop, squeeze, or pick acne lesions to prevent permanent scarring.",
            "Use oil-free, non-comedogenic sunscreen and cosmetics."
        ],
        "description": "An inflammatory skin condition occurring when hair follicles become clogged with oil, dead skin cells, and acne bacteria."
    },

    "rosacea": {
        "disease_name": "Rosacea",
        "scientific_name": "Rosacea",
        "common_name": "Facial Rosacea",
        "icd10_code": "ICD-10: L71.9",
        "category": "Facial Erythematous Disease",
        "urgency": "Routine Consultation",
        "urgency_level": "routine",
        "department": "Dermatology",
        "specialist": "Dermatologist",
        "medicines": [
            "Topical Metronidazole 0.75% Gel",
            "Topical Ivermectin 1% Cream (Soolantra)",
            "Topical Azelaic Acid 15% Gel (Finacea)",
            "Topical Brimonidine Gel (Mirvaso - for facial redness)",
            "Low-Dose Oral Doxycycline (40 mg modified release)"
        ],
        "diagnostic_tests": [
            "Clinical Visual Assessment",
            "Demodex Mite Skin Scraping Evaluation"
        ],
        "care_tips": [
            "Identify and avoid personal triggers (spicy food, hot drinks, alcohol, extreme weather).",
            "Apply mineral zinc oxide sunscreen daily.",
            "Use gentle physical skin cleansers and avoid vigorous scrubbing."
        ],
        "description": "A chronic facial skin condition causing facial redness, visible blood vessels (telangiectasia), and acne-like bumps."
    },

    "ringworm": {
        "disease_name": "Ringworm",
        "scientific_name": "Ringworm",
        "common_name": "Tinea Corporis",
        "icd10_code": "ICD-10: B35.4",
        "category": "Superficial Fungal Infection",

        "urgency": "Moderate Priority",
        "urgency_level": "moderate",
        "department": "Dermatology / General Medicine",
        "specialist": "Dermatologist / Primary Care Physician",
        "medicines": [
            "Topical Clotrimazole 1% Cream",
            "Topical Terbinafine 1% Cream (Lamisil)",
            "Topical Ketoconazole 2% Cream",
            "Oral Terbinafine / Itraconazole (for widespread or resistant infections)"
        ],
        "diagnostic_tests": [
            "KOH (Potassium Hydroxide) Microscopic Skin Scraping",
            "Fungal Culture",
            "Wood's Lamp Ultraviolet Examination"
        ],
        "care_tips": [
            "Keep infected skin clean, dry, and cool.",
            "Do not share personal towels, clothing, or hairbrushes.",
            "Wash bedding and clothes in hot water to eliminate fungal spores."
        ],
        "description": "A contagious superficial fungal skin infection causing a circular, raised, red, itchy ring-shaped rash."
    },

    "contact dermatitis": {
        "disease_name": "Contact Dermatitis",
        "scientific_name": "Contact Dermatitis",
        "common_name": "Allergic / Irritant Skin Contact Rash",
        "icd10_code": "ICD-10: L25.9",
        "category": "Allergic & Contact Dermatosis",
        "urgency": "Routine Consultation",
        "urgency_level": "routine",
        "department": "Dermatology / Allergy",
        "specialist": "Dermatologist / Allergist",
        "medicines": [
            "Topical Hydrocortisone 1% or Triamcinolone 0.1% Cream",
            "Oral Antihistamines (Cetirizine, Loratadine, Diphenhydramine)",
            "Calamine Lotion & Cold Compress",
            "Short Course Oral Prednisone (for severe widespread reaction)"
        ],
        "diagnostic_tests": [
            "Allergy Patch Test (Standard TRUE Test Panel)",
            "Clinical Visual Examination"
        ],
        "care_tips": [
            "Wash affected area immediately with mild soap and water to remove residual allergen.",
            "Apply cool compresses to relieve burning and itching.",
            "Identify offending substance (nickel, cosmetics, fragrance, poison ivy) and avoid contact."
        ],
        "description": "An itchy red skin rash caused by direct contact with an allergic substance or irritating chemical."
    },

    "vitiligo": {
        "disease_name": "Vitiligo",
        "scientific_name": "Vitiligo",
        "common_name": "Skin Depigmentation / White Patches",
        "icd10_code": "ICD-10: L80",
        "category": "Pigmentary Disorder",
        "urgency": "Routine Consultation",
        "urgency_level": "routine",
        "department": "Dermatology",
        "specialist": "Dermatologist",
        "medicines": [
            "Topical Corticosteroids",
            "Topical JAK Inhibitor (Ruxolitinib Cream - Opzelura)",
            "Topical Tacrolimus Ointment",
            "Phototherapy (Narrowband UVB)"
        ],
        "diagnostic_tests": [
            "Wood's Lamp Examination",
            "Thyroid Function Tests (TSH) & Autoantibody Screen"
        ],
        "care_tips": [
            "Apply broad-spectrum sunscreen to depigmented areas to prevent severe sunburn.",
            "Consider medical camouflage or cosmetics if desired."
        ],
        "description": "An autoimmune condition causing loss of skin pigment, resulting in smooth white patches on various parts of the body."
    },

    "hives": {
        "disease_name": "Urticaria",
        "scientific_name": "Urticaria",
        "common_name": "Hives / Acute Allergic Wheals",
        "icd10_code": "ICD-10: L50.9",
        "category": "Allergic Urticarial Disease",
        "urgency": "Moderate Priority",
        "urgency_level": "moderate",
        "department": "Dermatology / Allergy",
        "specialist": "Allergist / Dermatologist",
        "medicines": [
            "Second-Generation Non-Drowsy Antihistamines (Fexofenadine, Cetirizine)",
            "H2 Blocker (Famotidine - adjunctive therapy)",
            "Omalizumab Biologic Injection (for chronic refractory hives)"
        ],
        "diagnostic_tests": [
            "Clinical Visual Examination",
            "Complete Blood Count & Allergy Screen"
        ],
        "care_tips": [
            "Avoid hot showers and tight-fitting clothing.",
            "Apply cool compresses to soothe itching wheals."
        ],
        "description": "An allergic skin reaction featuring raised, intensely itchy red or skin-colored wheals."
    },

    "warts": {
        "disease_name": "Verruca Vulgaris",
        "scientific_name": "Verruca Vulgaris",
        "common_name": "Common Skin Warts (HPV Viral Lesions)",
        "icd10_code": "ICD-10: B07.9",
        "category": "Viral Epidermal Infection",
        "urgency": "Routine Consultation",
        "urgency_level": "routine",
        "department": "Dermatology / General Practice",
        "specialist": "Dermatologist / Podiatrist",
        "medicines": [
            "Over-the-counter Salicylic Acid 17% - 40% Liquid/Plasters",
            "Topical Cantharidin Solution (in-office)",
            "Cryotherapy (Liquid Nitrogen Spray)"
        ],
        "diagnostic_tests": [
            "Clinical Dermoscopy (Dermoscopic punctate black dots - thrombosed capillaries)"
        ],
        "care_tips": [
            "Keep warts covered with bandages to avoid spreading HPV to other body parts or people.",
            "Do not bite or scratch warts."
        ],
        "description": "Small, grainy skin growths caused by Human Papillomavirus (HPV) infection."
    },

    "seborrheic dermatitis": {
        "disease_name": "Seborrheic Dermatitis",
        "scientific_name": "Seborrheic Dermatitis",
        "common_name": "Dandruff / Seborrheic Scalp & Facial Rash",
        "icd10_code": "ICD-10: L21.9",
        "category": "Papulosquamous Inflammatory Dermatosis",
        "urgency": "Routine Consultation",
        "urgency_level": "routine",
        "department": "General Dermatology",
        "specialist": "Dermatologist",
        "medicines": [
            "Ketoconazole 2% Shampoo / Cream",
            "Selenium Sulfide 2.5% or Zinc Pyrithione Wash",
            "Ciclopirox 1% Shampoo / Gel",
            "Low-Potency Topical Hydrocortisone 1% or Desonide (short-term for flare-ups)"
        ],
        "diagnostic_tests": [
            "Clinical Visual Examination",
            "KOH Skin Scraping (to exclude Tinea Capitis or Psoriasis)"
        ],
        "care_tips": [
            "Leave medicated antifungal shampoo on the scalp or affected area for 5 minutes before rinsing.",
            "Avoid heavy oily hair pomades and alcohol-based skin products.",
            "Wash affected areas regularly with a gentle non-soap cleanser."
        ],
        "description": "A common chronic inflammatory condition causing flaky, greasy yellowish-white scales and redness on oil-rich areas like the scalp, eyebrows, and nasolabial folds."
    },

    "tinea versicolor": {
        "disease_name": "Tinea Versicolor",
        "scientific_name": "Pityriasis Versicolor",
        "common_name": "Tinea Versicolor (Fungal Pigment Patches)",
        "icd10_code": "ICD-10: B36.0",
        "category": "Superficial Fungal Infection",
        "urgency": "Routine Consultation",
        "urgency_level": "routine",
        "department": "Dermatology",
        "specialist": "Dermatologist / Primary Care Physician",
        "medicines": [
            "Selenium Sulfide 2.5% Lotion / Shampoo (topical wash)",
            "Ketoconazole 2% Shampoo or Cream",
            "Topical Terbinafine 1% Solution / Clotrimazole Cream",
            "Oral Fluconazole or Itraconazole (for widespread cases)"
        ],
        "diagnostic_tests": [
            "KOH Microscopic Examination ('Spaghetti and Meatballs' yeast hyphae)",
            "Wood's Lamp Examination (yellow-green fluorescence)"
        ],
        "care_tips": [
            "Wear loose, breathable cotton clothing to minimize heat and sweating.",
            "Skin color normalization may take weeks to months even after the fungus is cleared.",
            "Use maintenance antifungal wash monthly during humid summer months."
        ],
        "description": "A harmless superficial Malassezia yeast overgrowth causing patchy hypo- or hyper-pigmented scaly macules on the chest, back, neck, or upper arms."
    },

    "herpes zoster": {
        "disease_name": "Herpes Zoster",
        "scientific_name": "Herpes Zoster",
        "common_name": "Shingles (Painful Dermatomal Rash)",
        "icd10_code": "ICD-10: B02.9",
        "category": "Viral Neurocutaneous Infection",
        "urgency": "High Priority - Start Antivirals Within 72 Hours",
        "urgency_level": "high",
        "department": "Dermatology / Internal Medicine",
        "specialist": "Dermatologist / Primary Care Physician",
        "medicines": [
            "Oral Valacyclovir (Valtrex) or Acyclovir / Famciclovir (antiviral therapy)",
            "Neuropathic Pain Control (Gabapentin / Pregabalin if severe pain)",
            "Topical Calamine Lotion & Cool Compresses",
            "Over-the-counter Acetaminophen or Ibuprofen"
        ],
        "diagnostic_tests": [
            "Clinical Dermatomal Examination",
            "Varicella-Zoster Virus (VZV) PCR Swab (if presentation is atypical)"
        ],
        "care_tips": [
            "Seek medical evaluation within 72 hours of rash onset for effective antiviral therapy.",
            "Keep blisters clean and covered; avoid contact with pregnant women, newborns, and immunocompromised people.",
            "Seek immediate care if blisters appear near the eye or tip of the nose."
        ],
        "description": "Reactivation of varicella-zoster virus causing a painful, burning, unilateral band of clustered blisters along a single sensory nerve dermatome."
    },

    "impetigo": {
        "disease_name": "Impetigo",
        "scientific_name": "Impetigo",
        "common_name": "Honey-Crusted Bacterial Skin Infection",
        "icd10_code": "ICD-10: L01.0",
        "category": "Superficial Bacterial Infection",
        "urgency": "Moderate Priority",
        "urgency_level": "moderate",
        "department": "Dermatology / General Medicine",
        "specialist": "Dermatologist / Primary Care Physician",
        "medicines": [
            "Topical Mupirocin 2% Ointment (Bactroban)",
            "Topical Retapamulin or Ozenoxacin Cream",
            "Oral Cephalexin or Dicloxacillin / Amoxicillin-Clavulanate (for extensive lesions)"
        ],
        "diagnostic_tests": [
            "Clinical Visual Examination",
            "Bacterial Wound Culture & Sensitivity (if MRSA suspected or recurrent)"
        ],
        "care_tips": [
            "Gently soak and wash off crusts with warm soapy water before applying antibiotic ointment.",
            "Wash hands thoroughly and avoid sharing towels, toys, or bedding (highly contagious).",
            "Keep fingernails short to prevent autoinoculation to other skin areas."
        ],
        "description": "A contagious superficial bacterial skin infection (Staphylococcus aureus or Streptococcus pyogenes) presenting with red sores that rupture and form golden honey-colored crusts."
    },

    "folliculitis": {
        "disease_name": "Folliculitis",
        "scientific_name": "Folliculitis",
        "common_name": "Inflamed / Infected Hair Follicles",
        "icd10_code": "ICD-10: L73.9",
        "category": "Follicular Skin Infection / Inflammation",
        "urgency": "Routine Consultation",
        "urgency_level": "routine",
        "department": "General Dermatology",
        "specialist": "Dermatologist / Primary Care Physician",
        "medicines": [
            "Topical Benzoyl Peroxide Wash or Chlorhexidine Cleanser",
            "Topical Mupirocin 2% Ointment or Clindamycin 1% Lotion",
            "Oral Cephalexin or Doxycycline (for deep or widespread bacterial folliculitis)"
        ],
        "diagnostic_tests": [
            "Clinical Examination",
            "Pustule Swab Culture & KOH Prep (to differentiate bacterial vs fungal folliculitis)"
        ],
        "care_tips": [
            "Avoid shaving, waxing, or tight friction over affected skin until healed.",
            "Apply warm, moist compresses for 10-15 minutes to soothe inflammation.",
            "Use clean razors and wash workout clothes promptly after sweating."
        ],
        "description": "Inflammation or infection of hair follicles presenting as small red bumps or white-headed pustules around hair shafts."
    },

    "scabies": {
        "disease_name": "Scabies",
        "scientific_name": "Scabies",
        "common_name": "Mite Infestation (Intensely Itchy Burrows)",
        "icd10_code": "ICD-10: B86",
        "category": "Parasitic Skin Infestation",
        "urgency": "Moderate Priority",
        "urgency_level": "moderate",
        "department": "Dermatology / General Medicine",
        "specialist": "Dermatologist / Primary Care Physician",
        "medicines": [
            "Topical Permethrin 5% Cream (neck-to-toe overnight application)",
            "Oral Ivermectin (weight-based dosing under physician guidance)",
            "Oral Antihistamines (Cetirizine / Hydroxyzine for severe nighttime itching)"
        ],
        "diagnostic_tests": [
            "Dermoscopy ('Jet with Contrail' burrow sign)",
            "Skin Scraping Microscopy for Sarcoptes scabiei mites/eggs"
        ],
        "care_tips": [
            "All close household contacts must be treated simultaneously to prevent reinfestation.",
            "Machine-wash all bedding, towels, and worn clothing in hot water and dry on high heat.",
            "Post-scabies itching may persist for 2-4 weeks even after mites are eradicated."
        ],
        "description": "An intensely itchy parasitic infestation by microscopic Sarcoptes scabiei mites producing linear burrows in finger webs, wrists, and skin folds."
    },

    "cellulitis": {
        "disease_name": "Cellulitis",
        "scientific_name": "Cellulitis",
        "common_name": "Deep Bacterial Skin Infection",
        "icd10_code": "ICD-10: L03.90",
        "category": "Acute Bacterial Skin Infection",
        "urgency": "Immediate Evaluation Required",
        "urgency_level": "immediate",
        "department": "Emergency Medicine / Internal Medicine / Dermatology",
        "specialist": "Physician / Dermatologist / Infectious Disease Specialist",
        "medicines": [
            "Oral Cephalexin, Dicloxacillin, or Clindamycin (prescribed systemic antibiotics)",
            "TMP-SMX or Doxycycline (if MRSA coverage needed)",
            "Acetaminophen / Ibuprofen for fever and pain control"
        ],
        "diagnostic_tests": [
            "Clinical Margin Tracking & Vital Signs Assessment",
            "Complete Blood Count (CBC) & Blood Cultures (if febrile)",
            "Soft-Tissue Ultrasound (to rule out underlying abscess)"
        ],
        "care_tips": [
            "Outline the current redness border with a pen to monitor whether it is spreading.",
            "Elevate the affected limb above heart level to reduce swelling.",
            "Seek emergency medical care immediately if you develop fever, chills, or rapidly spreading redness."
        ],
        "description": "An acute bacterial infection of the dermis and subcutaneous tissue causing a warm, tender, swollen, poorly demarcated area of expanding redness."
    },

    "alopecia areata": {
        "disease_name": "Alopecia Areata",
        "scientific_name": "Alopecia Areata",
        "common_name": "Patchy Autoimmune Hair Loss",
        "icd10_code": "ICD-10: L63.9",
        "category": "Autoimmune Hair Follicle Disorder",
        "urgency": "Routine Consultation",
        "urgency_level": "routine",
        "department": "Dermatology",
        "specialist": "Dermatologist (Trichology Specialist)",
        "medicines": [
            "Intralesional Triamcinolone Acetonide Injections (in-office)",
            "High-Potency Topical Corticosteroid Foam / Solution (Clobetasol)",
            "Topical Minoxidil 5% Solution / Foam",
            "Oral JAK Inhibitors (Baricitinib / Ritlecitinib - for severe cases)"
        ],
        "diagnostic_tests": [
            "Trichoscopy ('Exclamation Mark' hairs & yellow dots)",
            "Thyroid Function (TSH), Iron/Ferritin, and Vitamin D Panel"
        ],
        "care_tips": [
            "Avoid harsh chemical hair treatments, tight hairstyles, and excessive heat styling.",
            "Protect exposed scalp patches from sunburn with sunscreen or hats.",
            "Hair follicles remain alive, so spontaneous or treatment-assisted regrowth is common."
        ],
        "description": "An autoimmune condition in which the immune system targets hair follicles, leading to smooth, round, non-scarring patches of hair loss."
    },

    "melasma": {
        "disease_name": "Melasma",
        "scientific_name": "Melasma",
        "common_name": "Facial Hyperpigmentation / Chloasma",
        "icd10_code": "ICD-10: L81.1",
        "category": "Pigmentary Disorder",
        "urgency": "Routine Consultation",
        "urgency_level": "routine",
        "department": "Dermatology",
        "specialist": "Dermatologist",
        "medicines": [
            "Triple Combination Cream (Hydroquinone 4% + Tretinoin 0.05% + Fluocinolone)",
            "Topical Azelaic Acid 15%-20% or Kojic Acid Serum",
            "Topical Tranexamic Acid or Cysteine Serum",
            "Tinted Iron-Oxide Broad-Spectrum SPF 50+ Sunscreen"
        ],
        "diagnostic_tests": [
            "Wood's Lamp Examination (epidermal vs dermal pigment depth)",
            "Clinical MASI Severity Assessment"
        ],
        "care_tips": [
            "Apply tinted mineral sunscreen containing iron oxides daily (blocks visible light & UV).",
            "Avoid heat triggers and irritating facial scrubs that worsen post-inflammatory pigment.",
            "Use hydroquinone creams only under dermatologist supervision to prevent rebound pigmentation."
        ],
        "description": "Symmetric brown or gray-brown hyperpigmented patches typically on the cheeks, forehead, and upper lip triggered by UV exposure and hormonal shifts."
    },

    "keloid": {
        "disease_name": "Keloid",
        "scientific_name": "Keloid Scar",
        "common_name": "Overgrown Raised Scar Tissue",
        "icd10_code": "ICD-10: L91.0",
        "category": "Fibroproliferative Scar Disorder",
        "urgency": "Routine Consultation",
        "urgency_level": "routine",
        "department": "Dermatology / Plastic & Reconstructive Surgery",
        "specialist": "Dermatologist / Plastic Surgeon",
        "medicines": [
            "Intralesional Triamcinolone Acetonide Corticosteroid Injections",
            "Medical-Grade Silicone Gel Sheets / Silicone Gel",
            "Topical Imiquimod or Intralesional 5-Fluorouracil (adjunctive)"
        ],
        "diagnostic_tests": [
            "Clinical Visual & Palpation Evaluation",
            "Skin Biopsy (only if atypical growth needs differentiation from tumor)"
        ],
        "care_tips": [
            "Avoid unnecessary body piercings, tattoos, or elective skin trauma if prone to keloids.",
            "Do NOT attempt to cut or excise a keloid at home; surgical removal without steroid/radiation therapy often recurs larger.",
            "Apply silicone gel sheets consistently for 12+ hours daily to flatten early scars."
        ],
        "description": "A firm, smooth, raised overgrowth of dense collagen scar tissue extending beyond the borders of the original skin wound."
    },

    "pityriasis rosea": {
        "disease_name": "Pityriasis Rosea",
        "scientific_name": "Pityriasis Rosea",
        "common_name": "Herald Patch & Self-Limiting Trunk Rash",
        "icd10_code": "ICD-10: L42",
        "category": "Self-Limiting Papulosquamous Rash",
        "urgency": "Routine Consultation",
        "urgency_level": "routine",
        "department": "General Dermatology",
        "specialist": "Dermatologist / Primary Care Physician",
        "medicines": [
            "Oral Antihistamines (Cetirizine / Loratadine - for itching)",
            "Topical Hydrocortisone 1% or Triamcinolone 0.1% Cream",
            "Soothing Colloidal Oatmeal Baths & Calamine Lotion"
        ],
        "diagnostic_tests": [
            "Clinical Visual Examination ('Herald Patch' & collarette scale)",
            "RPR / Syphilis Screen & KOH Prep (to rule out secondary syphilis or tinea)"
        ],
        "care_tips": [
            "Take lukewarm (not hot) showers and use gentle fragrance-free moisturizers.",
            "Condition is harmless, non-contagious, and typically resolves spontaneously within 6-8 weeks.",
            "Consult a physician if the rash involves palms/soles or lasts longer than 12 weeks."
        ],
        "description": "A benign, self-limiting rash that often begins with a single larger oval 'herald patch' followed by smaller scaly pink oval spots on the trunk."
    },

    "molluscum contagiosum": {
        "disease_name": "Molluscum Contagiosum",
        "scientific_name": "Molluscum Contagiosum",
        "common_name": "Umbilicated Pearly Viral Bumps",
        "icd10_code": "ICD-10: B08.1",
        "category": "Viral Epidermal Infection",
        "urgency": "Routine Consultation",
        "urgency_level": "routine",
        "department": "Dermatology / Pediatrics",
        "specialist": "Dermatologist / Pediatrician",
        "medicines": [
            "In-Office Cantharidin Topical Blistering Solution or Cryotherapy",
            "Topical Berdazimer Gel (Zelsuvmi) or Potassium Hydroxide Solution",
            "Gentle Emollient Cream (if surrounding eczema develops)"
        ],
        "diagnostic_tests": [
            "Clinical Dermoscopy (central umbilicated dimple with crown vessels)"
        ],
        "care_tips": [
            "Do NOT scratch, squeeze, or shave over bumps, as this spreads viral lesions across the skin.",
            "Cover visible bumps with bandages or clothing during swimming or contact sports.",
            "Avoid sharing towels, bath sponges, or clothing."
        ],
        "description": "A common poxvirus skin infection causing small, firm, dome-shaped, flesh-colored or pearly bumps with a characteristic central dimple."
    },

    "lichen planus": {
        "disease_name": "Lichen Planus",
        "scientific_name": "Lichen Planus",
        "common_name": "Purplish Flat-Topped Itchy Papules",
        "icd10_code": "ICD-10: L43.9",
        "category": "Immune-Mediated Mucocutaneous Disease",
        "urgency": "Moderate Priority",
        "urgency_level": "moderate",
        "department": "Dermatology",
        "specialist": "Dermatologist",
        "medicines": [
            "High-Potency Topical Corticosteroids (Clobetasol / Betamethasone)",
            "Topical Calcineurin Inhibitors (Tacrolimus Ointment - for sensitive/oral sites)",
            "Oral Antihistamines (for pruritus) or Short Oral Prednisone Taper (for widespread disease)"
        ],
        "diagnostic_tests": [
            "Dermoscopy (Wickham Striae white lacy lines)",
            "Skin Punch Biopsy & Hepatitis C Screening (if clinically indicated)"
        ],
        "care_tips": [
            "Avoid scratching or skin trauma (Koebner phenomenon can trigger new lesions).",
            "Have a clinician inspect mouth/nails as mucosal lichen planus can co-occur.",
            "Use mild unscented cleansers and cool compresses for itch relief."
        ],
        "description": "An immune-mediated inflammatory rash characterized by intensely itchy, flat-topped, polygonal purple-red bumps (often on wrists and ankles)."
    },

    "perioral dermatitis": {
        "disease_name": "Perioral Dermatitis",
        "scientific_name": "Perioral Dermatitis",
        "common_name": "Periorificial Facial Bump Rash",
        "icd10_code": "ICD-10: L71.0",
        "category": "Inflammatory Facial Dermatosis",
        "urgency": "Routine Consultation",
        "urgency_level": "routine",
        "department": "Dermatology",
        "specialist": "Dermatologist",
        "medicines": [
            "Topical Metronidazole 0.75% Gel or Erythromycin 2% Gel",
            "Topical Azelaic Acid 15% Gel or Pimecrolimus 1% Cream",
            "Oral Doxycycline / Minocycline (for moderate-to-severe cases)"
        ],
        "diagnostic_tests": [
            "Clinical Visual Assessment (sparing the immediate lip vermilion border)"
        ],
        "care_tips": [
            "STOP applying topical steroid creams (hydrocortisone/betamethasone) to the face, as steroids trigger and worsen perioral dermatitis.",
            "Switch to plain water or ultra-gentle cleanser and avoid heavy fluoridated toothpaste/occlusive cosmetics.",
            "Expect temporary rebound redness for 1-2 weeks after stopping facial steroids before clearing."
        ],
        "description": "Clusters of tiny red papules and mild scaling around the mouth, nose, or eyes, frequently triggered by topical steroid use or heavy skincare products."
    },

    "neurofibromatosis": {
        "disease_name": "Neurofibromatosis",
        "scientific_name": "Neurofibromatosis (Cutaneous Neurofibromas)",
        "common_name": "Cutaneous Neurofibromas (NF1 / Nerve Sheath Nodules)",
        "icd10_code": "ICD-10: Q85.00",
        "category": "Neurocutaneous Genetic Disorder",
        "urgency": "Moderate Priority - Specialist & Genetic Evaluation",
        "urgency_level": "moderate",
        "department": "Dermatology / Neurology / Clinical Genetics",
        "specialist": "Dermatologist / Neurologist / Medical Geneticist",
        "medicines": [
            "Selumetinib (Koselugo - MEK inhibitor for symptomatic plexiform neurofibromas)",
            "Surgical Excision, Electrodessication, or CO2 Laser Ablation (for symptomatic/cosmetic cutaneous nodules)",
            "Topical Emollients / Oral Antihistamines (if pruritic)"
        ],
        "diagnostic_tests": [
            "Clinical NIH Diagnostic Criteria Assessment (Café-au-Lait Macules, Axillary Freckling, Neurofibromas)",
            "Slit-Lamp Ophthalmologic Exam (Lisch Nodules)",
            "NF1 / NF2 Molecular Genetic Testing & Brain/Spine MRI (when indicated)"
        ],
        "care_tips": [
            "Consult a multidisciplinary Neurofibromatosis clinic or dermatologist for monitoring.",
            "Avoid picking, squeezing, or cutting nodules to prevent bleeding or infection.",
            "Seek prompt evaluation if any nodule grows rapidly, becomes hard, or causes persistent pain."
        ],
        "description": "A neurocutaneous disorder causing soft, flesh-colored or dome-shaped benign nerve-sheath tumors (cutaneous neurofibromas) on or beneath the skin, often accompanied by café-au-lait spots."
    },

    "lipoma": {
        "disease_name": "Lipoma",
        "scientific_name": "Lipoma",
        "common_name": "Benign Subcutaneous Fatty Tumor",
        "icd10_code": "ICD-10: D17.9",
        "category": "Benign Soft Tissue Tumor",
        "urgency": "Routine Consultation",
        "urgency_level": "routine",
        "department": "Dermatology / General Surgery",
        "specialist": "Dermatologist / General Surgeon",
        "medicines": [
            "No medication required for asymptomatic benign lipomas",
            "Simple Surgical Excision or Liposuction (if painful, growing, or cosmetically bothersome)",
            "Over-the-counter Analgesics (Ibuprofen / Acetaminophen if mildly tender)"
        ],
        "diagnostic_tests": [
            "Clinical Physical Palpation ('Slippage Sign')",
            "Soft-Tissue Ultrasound or MRI (if deep, firm, or >5 cm to exclude liposarcoma)"
        ],
        "care_tips": [
            "Harmless slow-growing fat deposits under the skin usually need monitoring only.",
            "Do not attempt to drain or cut at home (lipomas are solid fat, not fluid cysts).",
            "See a doctor if the lump becomes firm, fixed, painful, or enlarges rapidly."
        ],
        "description": "A benign, soft, rubbery, movable lump composed of mature fat cells situated just beneath the skin."
    },

    "epidermal inclusion cyst": {
        "disease_name": "Epidermal Inclusion Cyst",
        "scientific_name": "Epidermal Inclusion Cyst",
        "common_name": "Epidermoid / Sebaceous Cyst",
        "icd10_code": "ICD-10: L72.0",
        "category": "Benign Cutaneous Cyst",
        "urgency": "Routine Consultation",
        "urgency_level": "routine",
        "department": "General Dermatology / Minor Surgery",
        "specialist": "Dermatologist / General Surgeon",
        "medicines": [
            "Intralesional Triamcinolone Injection (to calm acutely inflamed non-infected cysts)",
            "Incision & Drainage or Complete Cyst Wall Excision (in-office)",
            "Oral Antibiotics e.g. Cephalexin / Doxycycline (only if secondary bacterial infection occurs)"
        ],
        "diagnostic_tests": [
            "Clinical Inspection (characteristic central punctum pore)",
            "High-Frequency Cutaneous Ultrasound (if deeper soft-tissue assessment needed)"
        ],
        "care_tips": [
            "NEVER squeeze or pop a cyst at home—rupturing the cyst wall under the skin causes severe inflammation.",
            "Apply a clean warm compress for 10-15 minutes to soothe mild swelling.",
            "Seek medical attention if it becomes hot, red, throbbing, or drains foul-smelling pus."
        ],
        "description": "A common, benign, slow-growing encapsulated sac beneath the skin filled with keratin, often showing a tiny dark central pore (punctum)."
    },

    "hidradenitis suppurativa": {
        "disease_name": "Hidradenitis Suppurativa",
        "scientific_name": "Hidradenitis Suppurativa",
        "common_name": "Chronic Follicular Occlusion / Acne Inversa",
        "icd10_code": "ICD-10: L73.2",
        "category": "Chronic Inflammatory Follicular Disease",
        "urgency": "Moderate Priority",
        "urgency_level": "moderate",
        "department": "Dermatology",
        "specialist": "Dermatologist (HS Specialist)",
        "medicines": [
            "Topical Clindamycin 1% Lotion + Benzoyl Peroxide / Chlorhexidine Antiseptic Wash",
            "Oral Doxycycline or Clindamycin + Rifampin Combination Therapy",
            "Biologic Therapy (Adalimumab / Secukinumab / Bimekizumab - for moderate-to-severe HS)",
            "Intralesional Triamcinolone Injections (for acute painful flares)"
        ],
        "diagnostic_tests": [
            "Hurley Staging Clinical Assessment",
            "Wound Culture (if acute superinfection suspected) & Metabolic/Inflammatory Screening"
        ],
        "care_tips": [
            "Wear loose, breathable cotton clothing to minimize friction in skin folds (underarms, groin).",
            "Do NOT squeeze painful nodules; apply warm compresses instead.",
            "Smoking cessation and weight optimization significantly reduce flare severity."
        ],
        "description": "A chronic inflammatory skin disease causing recurrent painful nodules, abscesses, and draining sinus tracts in friction-prone areas such as armpits and groin."
    },

    "granuloma annulare": {
        "disease_name": "Granuloma Annulare",
        "scientific_name": "Granuloma Annulare",
        "common_name": "Annular Dermal Papular Ring",
        "icd10_code": "ICD-10: L92.0",
        "category": "Benign Granulomatous Dermatosis",
        "urgency": "Routine Consultation",
        "urgency_level": "routine",
        "department": "Dermatology",
        "specialist": "Dermatologist",
        "medicines": [
            "High-Potency Topical Corticosteroids (Triamcinolone / Clobetasol)",
            "Intralesional Triamcinolone Acetonide Injections",
            "Topical Tacrolimus Ointment or Narrowband UVB / PUVA Phototherapy (for generalized cases)"
        ],
        "diagnostic_tests": [
            "KOH Scraping (to distinguish from Ringworm / Tinea Corporis)",
            "Skin Punch Biopsy & Blood Glucose / Lipid Screen (for generalized GA)"
        ],
        "care_tips": [
            "Condition is benign, non-contagious, and often fades spontaneously over 1-2 years.",
            "Avoid harsh OTC antifungal creams unless prescribed, as GA is not a fungal infection.",
            "Protect affected skin from minor trauma."
        ],
        "description": "A benign, chronic skin condition presenting as smooth, raised, flesh-colored to reddish-purple ring-shaped bumps without surface scaling, commonly on hands and feet."
    },

    "keratosis pilaris": {
        "disease_name": "Keratosis Pilaris",
        "scientific_name": "Keratosis Pilaris",
        "common_name": "Chicken Skin / Follicular Keratin Plugs",
        "icd10_code": "ICD-10: L11.0",
        "category": "Follicular Keratinization Disorder",
        "urgency": "Routine Consultation",
        "urgency_level": "routine",
        "department": "General Dermatology",
        "specialist": "Dermatologist / Primary Care Physician",
        "medicines": [
            "Topical Lactic Acid (AmLactin) or Urea 10%-20% Keratolytic Cream",
            "Salicylic Acid 2% or Glycolic Acid Body Wash/Lotion",
            "Topical Retinoids (Tretinoin / Adapalene - for stubborn texture)"
        ],
        "diagnostic_tests": [
            "Clinical Visual Examination"
        ],
        "care_tips": [
            "Apply keratolytic moisturizer immediately after lukewarm showers.",
            "Avoid abrasive scrubbing or loofahs, which worsen redness.",
            "Use a humidifier during dry winter months."
        ],
        "description": "A harmless genetic follicular condition causing tiny rough, painless bumps ('chicken skin') on the upper arms, thighs, or cheeks due to keratin buildup."
    },

    "acanthosis nigricans": {
        "disease_name": "Acanthosis Nigricans",
        "scientific_name": "Acanthosis Nigricans",
        "common_name": "Velvety Darkened Skin Fold Patches",
        "icd10_code": "ICD-10: L83",
        "category": "Insulin-Resistance Cutaneous Marker",
        "urgency": "Moderate Priority - Metabolic Screening Recommended",
        "urgency_level": "moderate",
        "department": "Dermatology / Endocrinology / Internal Medicine",
        "specialist": "Dermatologist / Endocrinologist / Primary Care Physician",
        "medicines": [
            "Address Underlying Insulin Resistance / Endocrine Cause (Metformin / Lifestyle Management)",
            "Topical Retinoids (Tretinoin 0.025%-0.05% Cream) or Ammonium Lactate 12% Lotion",
            "Topical Urea 20% or Salicylic Acid Cream (to soften thickened skin)"
        ],
        "diagnostic_tests": [
            "Fasting Blood Glucose, HbA1c, and Fasting Insulin Level",
            "Thyroid / Hormonal & Lipid Panel (plus malignancy screen if sudden onset in older adults)"
        ],
        "care_tips": [
            "Do NOT scrub darkened skin aggressively with bleach or harsh exfoliants; it thickens the skin further.",
            "Schedule blood sugar and insulin resistance testing with your physician.",
            "Gradual weight and glycemic management often fades skin darkening naturally."
        ],
        "description": "Velvety, thickened, darkened skin plaques typically in body folds (neck, armpits, groin), frequently associated with insulin resistance or endocrine changes."
    },

    "erythema multiforme": {
        "disease_name": "Erythema Multiforme",
        "scientific_name": "Erythema Multiforme",
        "common_name": "Target-Lesion Immune Skin Eruption",
        "icd10_code": "ICD-10: L51.9",
        "category": "Acute Immune-Mediated Dermatosis",
        "urgency": "High Priority",
        "urgency_level": "high",
        "department": "Dermatology / Internal Medicine",
        "specialist": "Dermatologist / Physician",
        "medicines": [
            "Topical Corticosteroids & Oral Antihistamines (Cetirizine / Hydroxyzine for mild cutaneous EM)",
            "Oral Acyclovir / Valacyclovir (prophylaxis if triggered by Herpes Simplex Virus)",
            "Systemic Corticosteroids (Prednisone - for severe mucosal involvement)"
        ],
        "diagnostic_tests": [
            "Clinical Target-Lesion & Mucosal Examination",
            "HSV PCR / Mycoplasma Testing & Medication Review"
        ],
        "care_tips": [
            "Seek urgent medical care if blisters involve the mouth, lips, eyes, or genitals (to rule out Stevens-Johnson Syndrome).",
            "Do not restart any suspected trigger drug without physician clearance.",
            "Use soothing saline mouth rinses if oral soreness is present."
        ],
        "description": "An acute immune hypersensitivity skin eruption characterized by classic three-zone 'target' or bullseye lesions, often triggered by HSV infection or medications."
    },

    "herpes simplex": {
        "disease_name": "Herpes Simplex",
        "scientific_name": "Herpes Simplex Virus Infection",
        "common_name": "Cold Sore / HSV Vesicular Outbreak",
        "icd10_code": "ICD-10: B00.9",
        "category": "Viral Mucocutaneous Infection",
        "urgency": "Moderate Priority",
        "urgency_level": "moderate",
        "department": "Dermatology / General Medicine",
        "specialist": "Dermatologist / Primary Care Physician",
        "medicines": [
            "Oral Valacyclovir (Valtrex), Acyclovir, or Famciclovir (most effective when started at tingling onset)",
            "Topical Docosanol 10% Cream (Abreva) or Penciclovir 1% Cream",
            "Petroleum Jelly / Soothing Lip Balm (to prevent cracking)"
        ],
        "diagnostic_tests": [
            "Clinical Clustered-Vesicle Examination",
            "HSV-1 / HSV-2 PCR Swab (from fresh fluid vesicle)"
        ],
        "care_tips": [
            "Avoid kissing, sharing utensils, or touching eyes after touching an active sore.",
            "Wash hands thoroughly after applying any topical treatment.",
            "Apply SPF lip balm outdoors, as UV sunlight often triggers recurrences."
        ],
        "description": "A common viral infection (HSV-1 or HSV-2) causing painful clusters of small fluid-filled blisters on a red base, typically around the lips or skin."
    },

    "onychomycosis": {
        "disease_name": "Onychomycosis",
        "scientific_name": "Onychomycosis",
        "common_name": "Fungal Nail Infection (Tinea Unguium)",
        "icd10_code": "ICD-10: B35.1",
        "category": "Superficial Fungal Nail Infection",
        "urgency": "Routine Consultation",
        "urgency_level": "routine",
        "department": "Dermatology / Podiatry",
        "specialist": "Dermatologist / Podiatrist",
        "medicines": [
            "Oral Terbinafine or Itraconazole (gold-standard systemic antifungal therapy)",
            "Topical Efinaconazole 10% (Jublia) or Tavaborole 5% Nail Solution",
            "Topical Ciclopirox 8% Medicated Nail Lacquer"
        ],
        "diagnostic_tests": [
            "Nail Clipping KOH Microscopy & Fungal Culture / PAS Stain (confirm before oral therapy)"
        ],
        "care_tips": [
            "Keep nails trimmed short and feet clean and dry; wear moisture-wicking socks.",
            "Wear shower sandals in public locker rooms and pool decks.",
            "Expect healthy nail regrowth to take 6-12 months as the cleared nail grows out."
        ],
        "description": "A persistent fungal infection of the fingernails or toenails causing nail thickening, yellow-brown discoloration, brittleness, and crumbling."
    },

    "healthy skin": {
        "disease_name": "Healthy / Normal Skin",
        "scientific_name": "Healthy / Normal Skin",
        "common_name": "No Active Skin Disease Detected",
        "icd10_code": "ICD-10: Z00.00",
        "category": "Normal Cutaneous Finding",
        "urgency": "No Urgent Care Needed",
        "urgency_level": "routine",
        "department": "Preventive Dermatology",
        "specialist": "General Practitioner / Dermatologist (Annual Checkup)",
        "medicines": [
            "Daily Broad-Spectrum SPF 30-50+ Sunscreen",
            "Gentle Fragrance-Free Moisturizer",
            "No prescription medication indicated"
        ],
        "diagnostic_tests": [
            "Routine Annual Full-Body Skin Check (recommended for preventive care)"
        ],
        "care_tips": [
            "Protect skin daily with broad-spectrum sunscreen and UV-protective clothing.",
            "Stay hydrated and use mild, pH-balanced cleansers.",
            "Consult a dermatologist if any new or changing spot appears."
        ],
        "description": "No clear pathological skin lesion or active dermatological disease is identified in the provided image."
    }
}

DEFAULT_MEDICAL_INFO = {
    "disease_name": "Unspecified Skin Lesion",
    "scientific_name": "Unspecified Cutaneous Condition",
    "common_name": "Skin Rash / Lesion",
    "icd10_code": "ICD-10: R21 (Rash and other nonspecific skin eruption)",
    "category": "Dermatological Assessment",
    "urgency": "Dermatological Evaluation Recommended",
    "urgency_level": "moderate",
    "department": "General Dermatology",
    "specialist": "Dermatologist / General Practitioner",
    "medicines": [
        "Soothing Calamine Lotion",
        "Gentle Emollient Moisturizer",
        "Mild Over-the-counter Hydrocortisone 1% Cream (if itchy)"
    ],
    "diagnostic_tests": [
        "Dermoscopic Evaluation",
        "Skin Biopsy / Scraping (if clinically indicated)"
    ],
    "care_tips": [
        "Keep the area clean, hydrated, and protected from sun exposure.",
        "Avoid picking, scratching, or applying unverified home remedies.",
        "Consult a certified dermatologist for professional diagnosis and treatment."
    ],
    "description": "An identified skin condition requiring professional dermatological evaluation for definitive diagnosis."
}


_VALID_URGENCY_LEVELS = {"routine", "moderate", "high", "immediate"}
_MOD_DIR = os.path.dirname(os.path.abspath(__file__))
_IS_READONLY_ENV = bool(os.environ.get("VERCEL") or os.environ.get("VERCEL_ENV") or not os.access(_MOD_DIR, os.W_OK))
_AI_CACHE_FILE = (
    os.path.join(tempfile.gettempdir(), ".ai_medical_cache.json")
    if _IS_READONLY_ENV
    else os.path.join(_MOD_DIR, ".ai_medical_cache.json")
)
_AI_CACHE_LOCK = threading.Lock()


def _load_ai_medical_cache():
    if os.path.exists(_AI_CACHE_FILE):
        try:
            with open(_AI_CACHE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    return data
        except Exception:
            pass
    return {}


def _save_ai_medical_cache(cache_dict):
    try:
        with open(_AI_CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(cache_dict, f, indent=2)
    except Exception:
        pass


_AI_MEDICAL_CACHE = _load_ai_medical_cache()


def _clean_str_list(val, fallback):
    if isinstance(val, list):
        cleaned = [str(x).strip() for x in val if str(x).strip()]
        if cleaned:
            return cleaned
    return list(fallback)


def has_curated_medical_info(prediction_name):
    """Returns True if prediction_name resolves directly to MEDICAL_DATABASE or cached AI recommendations."""
    if not prediction_name:
        return False
    name_str = str(prediction_name).strip()
    if name_str.lower() in _AI_MEDICAL_CACHE:
        return True
    nlp_res = correct_disease_name(name_str, strict=True)
    target_key = nlp_res.get("target_key")
    return bool(target_key and target_key in MEDICAL_DATABASE)


def get_medical_info(prediction_name, ai_medical_data=None, exact_only=False):
    """
    Retrieves structured medical details for a given disease name.
    Uses Google-like NLP spell corrector and auto-resolution engine.
    When exact_only=True and a real-life condition isn't in MEDICAL_DATABASE,
    preserves the actual disease name and uses ai_medical_data recommendations.
    """
    if not prediction_name:
        return DEFAULT_MEDICAL_INFO.copy()

    nlp_res = correct_disease_name(str(prediction_name), strict=exact_only)
    target_key = nlp_res.get("target_key")

    if target_key and target_key in MEDICAL_DATABASE:
        info = MEDICAL_DATABASE[target_key].copy()
        info["scientific_name"] = nlp_res.get("scientific_name", info.get("scientific_name", info.get("disease_name")))
        info["common_name"] = nlp_res.get("common_name", info.get("common_name"))
        info["icd10_code"] = nlp_res.get("icd10_code", info.get("icd10_code"))
        info["category"] = nlp_res.get("category", info.get("category"))
    else:
        info = DEFAULT_MEDICAL_INFO.copy()
        actual_name = str(prediction_name).strip() if exact_only else nlp_res["scientific_name"]
        info["disease_name"] = actual_name
        info["scientific_name"] = actual_name
        info["common_name"] = actual_name

        cache_key = actual_name.lower()
        if isinstance(ai_medical_data, dict) and (
            ai_medical_data.get("medicines") or ai_medical_data.get("department")
        ):
            with _AI_CACHE_LOCK:
                _AI_MEDICAL_CACHE[cache_key] = dict(ai_medical_data)
                _save_ai_medical_cache(_AI_MEDICAL_CACHE)
        elif ai_medical_data is None:
            with _AI_CACHE_LOCK:
                ai_medical_data = _AI_MEDICAL_CACHE.get(cache_key)

        if isinstance(ai_medical_data, dict):
            if ai_medical_data.get("common_name"):
                info["common_name"] = str(ai_medical_data["common_name"]).strip()
            if ai_medical_data.get("icd10_code"):
                code = str(ai_medical_data["icd10_code"]).strip()
                info["icd10_code"] = code if code.upper().startswith("ICD-10") else f"ICD-10: {code}"
            if ai_medical_data.get("category"):
                info["category"] = str(ai_medical_data["category"]).strip()
            if ai_medical_data.get("urgency"):
                info["urgency"] = str(ai_medical_data["urgency"]).strip()
            urg_lvl = str(ai_medical_data.get("urgency_level", "")).strip().lower()
            if urg_lvl in _VALID_URGENCY_LEVELS:
                info["urgency_level"] = urg_lvl
            if ai_medical_data.get("department"):
                info["department"] = str(ai_medical_data["department"]).strip()
            if ai_medical_data.get("specialist"):
                info["specialist"] = str(ai_medical_data["specialist"]).strip()
            if ai_medical_data.get("description"):
                info["description"] = str(ai_medical_data["description"]).strip()
            info["medicines"] = _clean_str_list(ai_medical_data.get("medicines"), info["medicines"])
            info["diagnostic_tests"] = _clean_str_list(ai_medical_data.get("diagnostic_tests"), info["diagnostic_tests"])
            info["care_tips"] = _clean_str_list(ai_medical_data.get("care_tips"), info["care_tips"])

    info["match_confidence"] = nlp_res.get("match_confidence", 100.0)
    info["is_corrected"] = nlp_res.get("is_corrected", False)
    info["did_you_mean"] = nlp_res.get("did_you_mean")

    return info
