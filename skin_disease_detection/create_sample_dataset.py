"""
Sample Dataset Generator for Skin Disease Detection Model
Creates dataset folder structure with realistic synthetic image samples
for training and evaluating the skin disease classification model across 14 skin conditions.
"""

import os
import numpy as np  # type: ignore
from PIL import Image, ImageFilter  # type: ignore

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CLASSES = [
    "Acne Vulgaris",
    "Actinic Keratosis",
    "Basal Cell Carcinoma",
    "Contact Dermatitis",
    "Dermatofibroma",
    "Eczema",
    "Melanocytic Nevus",
    "Melanoma",
    "Psoriasis",
    "Ringworm",
    "Rosacea",
    "Seborrheic Keratosis",
    "Squamous Cell Carcinoma",
    "Vascular Lesion"
]


def generate_synthetic_skin_patch(class_name: str, seed: int) -> Image.Image:
    """
    Generates realistic synthetic dermatological image patches across 14 skin conditions.
    Simulates natural skin tones (Fitzpatrick skin types I-VI), skin grain texture,
    lesion asymmetry, erythema, hyperpigmentation, scaling, and annular ring patterns.
    """
    np.random.seed(seed)

    # 1. Base skin tone variation across Fitzpatrick types (Fair, Medium, Olive, Dark)
    skin_tone = seed % 4
    if skin_tone == 0:  # Fair
        r_base, g_base, b_base = np.random.randint(225, 245), np.random.randint(185, 210), np.random.randint(160, 185)
    elif skin_tone == 1:  # Medium / Peach
        r_base, g_base, b_base = np.random.randint(205, 230), np.random.randint(155, 180), np.random.randint(125, 150)
    elif skin_tone == 2:  # Olive / Tan
        r_base, g_base, b_base = np.random.randint(180, 205), np.random.randint(130, 155), np.random.randint(95, 120)
    else:  # Dark / Brown
        r_base, g_base, b_base = np.random.randint(120, 150), np.random.randint(80, 105), np.random.randint(60, 85)

    img_data = np.full((224, 224, 3), [r_base, g_base, b_base], dtype=np.uint8)

    # Add realistic skin pore noise and subtle lighting gradient
    skin_noise = np.random.randint(-10, 10, (224, 224, 3))
    img_data = np.clip(img_data.astype(np.int16) + skin_noise, 0, 255).astype(np.uint8)

    y, x = np.ogrid[:224, :224]
    cy, cx = 112 + np.random.randint(-12, 12), 112 + np.random.randint(-12, 12)

    if class_name == "Melanoma":
        # Asymmetric, multi-hued dark brown/black/notched lesion with irregular borders
        radius = np.random.randint(40, 60)
        angle = np.arctan2(y - cy, x - cx)
        distortion = 1.0 + 0.38 * np.sin(3 * angle + seed) + 0.25 * np.cos(5 * angle)
        mask = ((x - cx)**2 + (y - cy)**2) <= (radius * distortion)**2

        lesion = np.zeros((224, 224, 3), dtype=np.uint8)
        lesion[:, :] = [np.random.randint(15, 40), np.random.randint(10, 30), np.random.randint(5, 20)]
        var_mask1 = np.random.rand(224, 224) > 0.55
        lesion[var_mask1] = [np.random.randint(65, 95), np.random.randint(25, 45), np.random.randint(15, 30)]
        var_mask2 = np.random.rand(224, 224) > 0.82
        lesion[var_mask2] = [np.random.randint(140, 175), np.random.randint(50, 75), np.random.randint(30, 50)]
        img_data[mask] = lesion[mask]

    elif class_name == "Melanocytic Nevus":
        # Regular, symmetric round brown mole with smooth sharp border
        radius = np.random.randint(22, 42)
        dist = np.sqrt((x - cx)**2 + (y - cy)**2)
        mask = dist <= radius
        mole_r = max(20, r_base - np.random.randint(80, 120))
        mole_g = max(10, g_base - np.random.randint(70, 105))
        mole_b = max(10, b_base - np.random.randint(60, 95))
        img_data[mask] = [mole_r, mole_g, mole_b]

    elif class_name == "Vascular Lesion":
        # Crimson bright red/purple cherry angioma with small red vessel specks
        radius = np.random.randint(22, 40)
        mask = (x - cx)**2 + (y - cy)**2 <= radius**2
        img_data[mask] = [np.random.randint(190, 235), np.random.randint(10, 45), np.random.randint(35, 80)]
        speckle = mask & (np.random.rand(224, 224) > 0.7)
        img_data[speckle] = [245, 10, 30]

    elif class_name == "Basal Cell Carcinoma":
        # Pearly translucent pink nodule with shiny center reflection and tiny telangiectasia
        radius = np.random.randint(28, 48)
        mask = (x - cx)**2 + (y - cy)**2 <= radius**2
        img_data[mask] = [np.random.randint(225, 250), np.random.randint(145, 180), np.random.randint(155, 190)]
        center = (x - cx)**2 + (y - cy)**2 <= (radius // 3)**2
        img_data[center] = [250, 220, 225]
        # Micro red blood vessels (telangiectasia)
        vessel_mask = mask & (np.random.rand(224, 224) > 0.88)
        img_data[vessel_mask] = [210, 30, 40]

    elif class_name == "Squamous Cell Carcinoma":
        # Firm red inflamed nodule with central scaly yellowish ulcerated crust
        radius = np.random.randint(32, 52)
        mask = (x - cx)**2 + (y - cy)**2 <= radius**2
        img_data[mask] = [np.random.randint(200, 230), np.random.randint(65, 105), np.random.randint(65, 105)]
        crust = (x - cx)**2 + (y - cy)**2 <= (radius // 2)**2
        img_data[crust] = [np.random.randint(220, 245), np.random.randint(190, 220), np.random.randint(135, 165)]

    elif class_name == "Actinic Keratosis":
        # Rough, scaly pinkish-red sun-damaged patch
        radius = np.random.randint(32, 58)
        mask = (x - cx)**2 + (y - cy)**2 <= radius**2
        img_data[mask] = [np.random.randint(215, 245), np.random.randint(115, 150), np.random.randint(105, 140)]
        scale_mask = mask & (np.random.rand(224, 224) > 0.5)
        img_data[scale_mask] = [240, 220, 190]

    elif class_name == "Seborrheic Keratosis":
        # Stuck-on waxy dark brown verrucous patch with pitted surface
        radius = np.random.randint(32, 52)
        mask = (x - cx)**2 + (y - cy)**2 <= radius**2
        img_data[mask] = [np.random.randint(55, 90), np.random.randint(35, 65), np.random.randint(20, 45)]
        pits = mask & (np.random.rand(224, 224) > 0.75)
        img_data[pits] = [np.random.randint(30, 50), np.random.randint(20, 35), np.random.randint(10, 25)]

    elif class_name == "Dermatofibroma":
        # Firm brown nodule with lighter central pale scar halo
        radius = np.random.randint(24, 40)
        mask = (x - cx)**2 + (y - cy)**2 <= radius**2
        img_data[mask] = [np.random.randint(125, 160), np.random.randint(85, 115), np.random.randint(60, 90)]
        scar = (x - cx)**2 + (y - cy)**2 <= (radius // 3)**2
        img_data[scar] = [215, 180, 155]

    elif class_name == "Eczema":
        # Diffuse erythematous dry patch with fine flaking and scratching marks
        mask = (x - cx)**2 + (y - cy)**2 <= (65)**2
        img_data[mask] = [np.random.randint(220, 250), np.random.randint(105, 140), np.random.randint(115, 145)]
        flakes = mask & (np.random.rand(224, 224) > 0.6)
        img_data[flakes] = [245, 225, 205]

    elif class_name == "Psoriasis":
        # Thick salmon-pink red plaque with silvery-white micaceous scales
        mask = (x - cx)**2 + (y - cy)**2 <= (60)**2
        img_data[mask] = [np.random.randint(210, 240), np.random.randint(55, 90), np.random.randint(65, 100)]
        silver = mask & (np.random.rand(224, 224) > 0.42)
        img_data[silver] = [np.random.randint(235, 255), np.random.randint(235, 255), np.random.randint(230, 250)]

    elif class_name == "Acne Vulgaris":
        # Multiple inflamed red papules and pustules with yellowish comedone centers
        num_pimples = np.random.randint(6, 12)
        for _ in range(num_pimples):
            px = np.random.randint(35, 189)
            py = np.random.randint(35, 189)
            pradius = np.random.randint(10, 16)
            pmask = (x - px)**2 + (y - py)**2 <= pradius**2
            img_data[pmask] = [np.random.randint(220, 245), 40, 50]
            pcenter = (x - px)**2 + (y - py)**2 <= (max(3, pradius // 3))**2
            img_data[pcenter] = [250, 245, 195]

    elif class_name == "Rosacea":
        # Facial redness flush with fine micro-red papules
        mask = (x - cx)**2 + (y - cy)**2 <= (75)**2
        img_data[mask] = [np.random.randint(230, 255), np.random.randint(95, 130), np.random.randint(105, 135)]
        speckle = mask & (np.random.rand(224, 224) > 0.78)
        img_data[speckle] = [235, 25, 35]

    elif class_name == "Ringworm":
        # Annular ring pattern: raised active red scaly edge with central skin clearing
        outer_mask = (x - cx)**2 + (y - cy)**2 <= (60)**2
        inner_mask = (x - cx)**2 + (y - cy)**2 <= (38)**2
        ring_mask = outer_mask & (~inner_mask)
        img_data[ring_mask] = [np.random.randint(220, 250), np.random.randint(70, 100), np.random.randint(75, 105)]

    elif class_name == "Contact Dermatitis":
        # Streaky linear red rash with micro-vesicle clear blisters
        mask = (np.abs(x - cx) < 28) & (np.abs(y - cy) < 70)
        img_data[mask] = [np.random.randint(225, 250), np.random.randint(85, 120), np.random.randint(95, 125)]
        blisters = mask & (np.random.rand(224, 224) > 0.68)
        img_data[blisters] = [250, 240, 225]

    pil_img = Image.fromarray(img_data)
    # Apply soft Gaussian blur to naturalize lesion edges
    pil_img = pil_img.filter(ImageFilter.GaussianBlur(radius=0.8))
    return pil_img


def build_sample_dataset():
    dataset_dir = os.path.join(BASE_DIR, "dataset")
    train_dir = os.path.join(dataset_dir, "train")
    val_dir = os.path.join(dataset_dir, "validation")

    print(f"Generating realistic clinical dataset for {len(CLASSES)} skin disease classes at: {dataset_dir}")
    seed_idx = 100

    for cls in CLASSES:
        cls_train_path = os.path.join(train_dir, cls)
        cls_val_path = os.path.join(val_dir, cls)
        os.makedirs(cls_train_path, exist_ok=True)
        os.makedirs(cls_val_path, exist_ok=True)

        for i in range(35):
            seed_idx += 1
            img = generate_synthetic_skin_patch(cls, seed_idx)
            img.save(os.path.join(cls_train_path, f"sample_tr_{i+1}.jpg"))

        for i in range(10):
            seed_idx += 1
            img = generate_synthetic_skin_patch(cls, seed_idx)
            img.save(os.path.join(cls_val_path, f"sample_val_{i+1}.jpg"))

    print("Dataset generated successfully for all 14 disease classes!")


if __name__ == "__main__":
    build_sample_dataset()

