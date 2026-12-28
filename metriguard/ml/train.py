"""Training script for MetriGuard AI's custom self-made ML models.

Generates synthetic + dataset-enriched training corpora and trains:
1. ``char_ocr_cnn.pt`` — PyTorch 2D Convolutional Neural Network (CharOCRCNN)
   for character recognition from normalized 32x32 glyph patches + geometry.
2. ``field_retriever.joblib`` — Multi-feature TF-IDF (char + word n-grams) +
   Logistic Regression classifier for retrieving statutory declaration fields
   and values from OCR text lines.
3. ``training_metrics.json`` — Validation accuracy, macro/weighted F1, loss
   curves, per-class metrics, and top confusion pairs for AIML evaluation.

Usage:
    python3 -m metriguard.ml.train
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import re
from pathlib import Path

import cv2
import joblib
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageFont
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from torch.utils.data import DataLoader, TensorDataset

from ..core.enums import DeclarationField as DF
from .char_features import CHAR_VOCAB, CNN_PATCH_SIZE, extract_cnn_batch
from .char_ocr import MODEL_PATH as CHAR_MODEL_PATH
from .char_ocr import build_char_cnn
from .field_retriever import MODEL_PATH as FIELD_MODEL_PATH
from .field_retriever import NONE_LABEL

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

METRICS_PATH = CHAR_MODEL_PATH.parent / "training_metrics.json"

_FONT_PATHS = [
    # macOS
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Verdana.ttf",
    "/System/Library/Fonts/Supplemental/Trebuchet MS.ttf",
    "/System/Library/Fonts/Supplemental/Courier New.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/Menlo.ttc",
    # Linux
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    # Windows (sans, bold, wide, monospace, modern sans, serif)
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/verdana.ttf",
    "C:/Windows/Fonts/trebuc.ttf",
    "C:/Windows/Fonts/cour.ttf",
    "C:/Windows/Fonts/calibri.ttf",
    "C:/Windows/Fonts/consola.ttf",
    "C:/Windows/Fonts/georgia.ttf",
]


def _load_fonts(sizes: tuple[int, ...]) -> list[ImageFont.FreeTypeFont]:
    fonts: list[ImageFont.FreeTypeFont] = []
    for path in _FONT_PATHS:
        if os.path.exists(path):
            for sz in sizes:
                try:
                    fonts.append(ImageFont.truetype(path, sz))
                except OSError:
                    pass
    if not fonts:
        for sz in sizes:
            try:
                fonts.append(ImageFont.load_default(size=sz))
            except TypeError:
                fonts.append(ImageFont.load_default())
    return fonts


def _render_char_mask(
    ch: str,
    font: ImageFont.FreeTypeFont,
    rng: random.Random,
    augment: bool = True,
) -> np.ndarray | None:
    """Render a single character and return its tight binary foreground mask."""
    canvas_size = 96
    bg_val = rng.randint(205, 255) if augment else 255
    fg_val = rng.randint(0, 80) if augment else 0

    img = Image.new("L", (canvas_size, canvas_size), color=bg_val)
    draw = ImageDraw.Draw(img)
    draw.text((canvas_size // 2, canvas_size // 2), ch, font=font, fill=fg_val, anchor="mm")
    arr = np.array(img, dtype=np.uint8)

    if augment:
        # Mild rotation (-6 to +6 deg), scale, and subtle shear (curved packaging).
        if rng.random() < 0.65:
            angle = rng.uniform(-6.0, 6.0)
            m = cv2.getRotationMatrix2D((canvas_size / 2, canvas_size / 2), angle, rng.uniform(0.93, 1.07))
            m[0, 1] += rng.uniform(-0.05, 0.05)
            arr = cv2.warpAffine(
                arr, m, (canvas_size, canvas_size),
                borderValue=bg_val, flags=cv2.INTER_LINEAR,
            )
        # Random slight blur (camera softness / downscaling).
        if rng.random() < 0.35:
            arr = cv2.GaussianBlur(arr, (3, 3), sigmaX=rng.uniform(0.25, 0.70))
        # Random sensor noise.
        if rng.random() < 0.30:
            noise = rng.normalvariate(0, 1)
            sigma = rng.uniform(2.0, 6.0)
            np_rng = np.random.default_rng(int(abs(noise) * 10000) + rng.randint(0, 99999))
            noisy = arr.astype(np.float32) + np_rng.normal(0.0, sigma, arr.shape).astype(np.float32)
            arr = np.clip(noisy, 0, 255).astype(np.uint8)

    mask = cv2.adaptiveThreshold(
        arr, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 31, 8,
    )

    if augment and rng.random() < 0.15:
        k = np.ones((2, 2), np.uint8)
        if rng.random() < 0.5:
            mask = cv2.dilate(mask, k, iterations=1)
        else:
            mask = cv2.erode(mask, k, iterations=1)

    ys, xs = np.where(mask > 0)
    if ys.size < 4 or xs.size < 2:
        return None
    return mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]


def train_char_ocr(save_path: Path = CHAR_MODEL_PATH, epochs: int = 24) -> dict:
    """Generate synthetic glyph dataset and train the custom PyTorch CNN."""
    rng = random.Random(42)
    torch.manual_seed(42)
    np.random.seed(42)

    sizes = (12, 15, 18, 22, 26, 32, 38)
    fonts = _load_fonts(sizes)
    logger.info("Loaded %d font/size variants for PyTorch CNN OCR training.", len(fonts))

    masks: list[np.ndarray] = []
    labels: list[str] = []

    aug_per_font = 6 if len(fonts) >= 24 else 7
    for ch in CHAR_VOCAB:
        for font in fonts:
            clean = _render_char_mask(ch, font, rng, augment=False)
            if clean is not None:
                masks.append(clean)
                labels.append(ch)
            for _ in range(aug_per_font):
                aug = _render_char_mask(ch, font, rng, augment=True)
                if aug is not None:
                    masks.append(aug)
                    labels.append(ch)

    classes = sorted(set(labels))
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([cls_to_idx[c] for c in labels], dtype=np.int64)

    logger.info("Extracting 32x32 CNN patches for %d glyph samples across %d classes...", len(masks), len(classes))
    patches, geom = extract_cnn_batch(masks, size=CNN_PATCH_SIZE)

    idx_all = np.arange(len(y_idx))
    idx_train, idx_val = train_test_split(
        idx_all, test_size=0.12, stratify=y_idx, random_state=42
    )

    train_ds = TensorDataset(
        torch.from_numpy(patches[idx_train]),
        torch.from_numpy(geom[idx_train]),
        torch.from_numpy(y_idx[idx_train]),
    )
    val_ds = TensorDataset(
        torch.from_numpy(patches[idx_val]),
        torch.from_numpy(geom[idx_val]),
        torch.from_numpy(y_idx[idx_val]),
    )
    train_loader = DataLoader(train_ds, batch_size=512, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False)

    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model = build_char_cnn(len(classes)).to(device)
    param_count = sum(p.numel() for p in model.parameters())

    criterion = nn.CrossEntropyLoss(label_smoothing=0.03)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_acc = 0.0
    best_state = None
    history: list[dict] = []

    logger.info("Training PyTorch CharOCRCNN (%d params) on %s (%d train / %d val)...", param_count, device, len(idx_train), len(idx_val))
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        total_train = 0
        for bx, bg, by in train_loader:
            bx, bg, by = bx.to(device), bg.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx, bg)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(by)
            total_train += len(by)
        scheduler.step()

        model.eval()
        correct = 0
        total_val = 0
        with torch.no_grad():
            for bx, bg, by in val_loader:
                bx, bg, by = bx.to(device), bg.to(device), by.to(device)
                preds = model(bx, bg).argmax(dim=1)
                correct += int((preds == by).sum().item())
                total_val += len(by)

        train_loss = running_loss / max(1, total_train)
        val_acc = correct / max(1, total_val)
        history.append({"epoch": epoch, "train_loss": round(train_loss, 4), "val_acc": round(val_acc, 4)})
        logger.info("Epoch %02d/%02d — train_loss: %.4f | val_acc: %.2f%%", epoch, epochs, train_loss, val_acc * 100.0)

        if val_acc >= best_acc:
            best_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.cpu()
        model.load_state_dict(best_state)
    model.eval()

    # Final validation evaluation for metrics report.
    y_true_val: list[int] = []
    y_pred_val: list[int] = []
    with torch.no_grad():
        for bx, bg, by in val_loader:
            preds = model(bx, bg).argmax(dim=1)
            y_true_val.extend(by.tolist())
            y_pred_val.extend(preds.tolist())

    macro_f1 = float(f1_score(y_true_val, y_pred_val, average="macro"))
    weighted_f1 = float(f1_score(y_true_val, y_pred_val, average="weighted"))

    cm = confusion_matrix(y_true_val, y_pred_val)
    np.fill_diagonal(cm, 0)
    conf_pairs = []
    flat_top = np.argsort(cm.ravel())[::-1][:10]
    for flat_idx in flat_top:
        r, c = divmod(int(flat_idx), len(classes))
        cnt = int(cm[r, c])
        if cnt > 0:
            conf_pairs.append({"true": classes[r], "pred": classes[c], "count": cnt})

    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "architecture": "CharOCRCNN(Conv32-64-128+Geom2->FC192)",
            "patch_size": CNN_PATCH_SIZE,
            "classes": classes,
            "val_acc": best_acc,
            "macro_f1": macro_f1,
            "state_dict": model.state_dict(),
        },
        save_path,
    )
    logger.info("Saved PyTorch CNN OCR model to %s (%.2f MB)", save_path, save_path.stat().st_size / 1e6)
    _save_sample_glyph_grid(masks, labels)

    return {
        "model": "CharOCRCNN (PyTorch)",
        "num_samples": len(masks),
        "num_classes": len(classes),
        "parameters": param_count,
        "val_accuracy": round(best_acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "history": history,
        "top_confusions": conf_pairs,
    }


def _save_sample_glyph_grid(
    masks: list[np.ndarray],
    labels: list[str],
    out_dir: Path | None = None,
) -> Path:
    """Save a contact-sheet PNG of sample synthetic training glyphs."""
    root = Path(__file__).resolve().parents[2]
    target_dir = out_dir or (root / "data" / "synthetic_samples")
    target_dir.mkdir(parents=True, exist_ok=True)

    cell = 44
    cols = 16
    sample_indices = list(range(0, min(len(masks), 16 * 8 * 24), max(1, len(masks) // 128)))[:128]
    rows = max(1, (len(sample_indices) + cols - 1) // cols)
    sheet = Image.new("RGB", (cols * cell, rows * cell), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)

    for idx, m_idx in enumerate(sample_indices):
        r, c = divmod(idx, cols)
        x0, y0 = c * cell, r * cell
        glyph = masks[m_idx]
        gh, gw = glyph.shape[:2]
        scale = min(28.0 / max(1, gh), 28.0 / max(1, gw))
        nw, nh = max(1, int(gw * scale)), max(1, int(gh * scale))
        resized = cv2.resize(glyph, (nw, nh), interpolation=cv2.INTER_AREA)
        pil_g = Image.fromarray(255 - resized).convert("RGB")
        sheet.paste(pil_g, (x0 + (cell - nw) // 2, y0 + (cell - nh) // 2 - 4))
        draw.text((x0 + 3, y0 + cell - 12), labels[m_idx], fill=(120, 120, 120))
        draw.rectangle([x0, y0, x0 + cell - 1, y0 + cell - 1], outline=(230, 230, 230))

    grid_path = target_dir / "synthetic_glyph_grid.png"
    sheet.save(grid_path)
    logger.info("Saved synthetic glyph sample grid to %s", grid_path)
    return grid_path


def _deduplicate_corpus(
    texts: list[str], labels: list[str]
) -> tuple[list[str], list[str]]:
    """Deduplicate corpus rows by whitespace-normalized text, keeping first label."""
    seen: set[str] = set()
    out_texts: list[str] = []
    out_labels: list[str] = []
    for text, label in zip(texts, labels):
        cleaned = re.sub(r"\s+", " ", (text or "").strip())
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        out_texts.append(cleaned)
        out_labels.append(label)
    return out_texts, out_labels


def _build_field_training_corpus() -> tuple[list[str], list[str]]:
    """Build an enriched training corpus of Indian commodity label lines."""
    rng = random.Random(123)
    texts: list[str] = []
    labels: list[str] = []

    def add(label: str, samples: list[str]) -> None:
        for s in samples:
            texts.append(s)
            labels.append(label)
            noisy = (
                s.replace("I", "l")
                .replace("rt", "n")
                .replace("ri", "d")
                .replace("ty", "w")
            )
            if noisy != s:
                texts.append(noisy)
                labels.append(label)

    brands = ["NutriWave", "Crispo", "PureGlow", "AromaBean", "Alpine Swiss", "FreshMart", "VedaHerb", "Parle", "Britannia", "Haldiram"]
    companies = [
        "NutriWave Foods Pvt Ltd", "AromaBean Roasters Pvt Ltd", "PureGlow Cosmetics Pvt Ltd",
        "Continental Gourmet Imports Pvt Ltd", "Crispo Snacks India LLP", "Himalaya Wellness Co",
        "Sunrise Agro Industries Ltd", "Metro Consumer Products Pvt Ltd",
        "Britannia Industries Ltd", "ITC Limited Foods Division",
    ]
    cities = [
        "Plot 14, MIDC Industrial Estate, Pune, Maharashtra 411019",
        "Survey 88, Chikmagalur, Karnataka 577101",
        "Unit 7, Baddi Industrial Area, Himachal Pradesh 173205",
        "Warehouse 22, Andheri East, Mumbai, Maharashtra 400059",
        "Sector 18, Gurugram, Haryana 122015",
        "12/B, Peenya Industrial Area, Bengaluru, Karnataka 560058",
        "Regd. Office: 5/1A, Hungerford Street, Kolkata 700017",
    ]
    addr_estates = [
        ("MIDC Industrial Estate, Pune, Maharashtra", 411001, 411099),
        ("GIDC Estate, Phase IV, Ahmedabad, Gujarat", 380001, 382490),
        ("SIPCOT Estate, Hosur, Tamil Nadu", 635101, 635199),
        ("Peenya Industrial Area, Bengaluru, Karnataka", 560020, 560099),
        ("Baddi Industrial Area, Solan, Himachal Pradesh", 173205, 174199),
        ("Haridwar Industrial Park, Uttarakhand", 249401, 249499),
        ("Industrial Suburb, Mysuru, Karnataka", 570001, 570030),
        ("Sector 62, Noida, Uttar Pradesh", 201301, 201318),
        ("IDA Nacharam, Hyderabad, Telangana", 500001, 500099),
        ("Ambattur Industrial Estate, Chennai, Tamil Nadu", 600050, 600099),
    ]
    addr_prefixes = ["Plot", "Survey No.", "Unit", "Khasra No.", "Block", "Shed", "Gate No."]
    generics = [
        "Rolled Oats", "Extruded Snack Mix", "Moisturising Face Cream",
        "Roasted & Ground Coffee", "Filled Wafer Biscuits", "Instant Noodles",
        "Herbal Shampoo", "Dishwash Liquid Gel", "LED Desk Lamp", "Glucose Biscuits",
        "Whole Wheat Atta", "Roasted Salted Cashews", "California Almonds",
        "Carbonated Fruit Beverage", "Dark Chocolate Bar 70%", "Fresh Tomato Ketchup",
        "Marie Gold Biscuits", "Cashew Butter Cookies", "Mixed Fruit Jam",
        "Instant Coffee Powder", "Green Tea Bags", "Masala Oats",
        "Salted Potato Chips", "Punjabi Tadka Namkeen", "Refined Sunflower Oil",
        "Pure Cow Ghee", "Creamy Peanut Butter", "Raw Forest Honey",
        "Mild Bathing Soap", "Liquid Laundry Detergent", "Apple Fruit Juice",
        "Packaged Drinking Water", "Spiced Buttermilk", "Pasteurised Butter",
    ]
    unlabelled_generics = [
        "Roasted Salted Cashews", "Whole Wheat Atta", "Filled Wafer Biscuits",
        "Extruded Snack Mix", "Moisturising Face Cream", "Herbal Shampoo",
        "Dishwash Liquid Gel", "Carbonated Fruit Beverage", "Instant Coffee Powder",
        "Salted Potato Chips", "Refined Sunflower Oil", "Creamy Peanut Butter",
        "Pure Cow Ghee", "Raw Forest Honey", "Liquid Laundry Detergent",
        "Packaged Drinking Water", "Dark Chocolate Bar", "Fresh Tomato Ketchup",
        "Marie Gold Biscuits", "Cashew Butter Cookies", "Green Tea Bags",
        "Apple Fruit Juice", "Spiced Buttermilk", "Pasteurised Butter",
        "Roasted & Ground Coffee", "Glucose Biscuits", "Mixed Fruit Jam",
        "Mild Bathing Soap", "California Almonds", "Rolled Oats",
        "Instant Noodles", "Masala Oats", "Punjabi Tadka Namkeen",
        "Natural Spring Water", "Organic Brown Rice", "Whole Grain Cornflakes",
        "Multigrain Breakfast Cereal", "Spicy Mango Pickle", "Ginger Garlic Paste",
        "Classic Salted Peanuts", "Choco Chip Cookies", "Soft White Bread",
        "Skimmed Milk Powder", "Cold Pressed Coconut Oil", "Herbal Hair Oil",
        "Aloe Vera Gel", "Foaming Face Wash", "Anti Dandruff Shampoo",
    ]
    generic_prefixes = [
        "Generic Name:", "Common Name:", "Common/Generic Name:",
        "Commodity:", "Commodity Name:", "Name of Commodity:",
        "Product Name:", "Product:", "Item Name:",
        "Description:", "Product Description:",
    ]
    months = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
    quantities = [
        "45 g", "50 g", "90 g", "100 g", "200 g", "250 g", "500 g", "1 kg",
        "200 ml", "250 ml", "500 ml", "750 ml", "1 L", "10 Units", "10 N",
    ]

    def rand_date(year_min: int = 2024, year_max: int = 2027) -> str:
        mo = f"{rng.randint(1, 12):02d}"
        dy = f"{rng.randint(1, 28):02d}"
        yr = rng.randint(year_min, year_max)
        mon = rng.choice(months)
        return rng.choice([
            f"{mo}/{yr}",
            f"{mon} {yr}",
            f"{dy}/{mo}/{yr}",
            f"{dy}.{mo}.{yr}",
            f"{mo}/{str(yr)[2:]}",
        ])

    dataset_dir = Path(__file__).resolve().parents[2] / "legal_metrology_dataset"
    for fname in ("annotations.json", "back_annotations.json"):
        fpath = dataset_dir / fname
        if not fpath.exists():
            continue
        try:
            records = json.loads(fpath.read_text(encoding="utf-8"))
            for rec in records:
                if pname := str(rec.get("product_name", "")).strip():
                    generics.append(pname)
                if bname := str(rec.get("brand_or_manufacturer", "")).strip():
                    brands.append(bname)
                    companies.append(bname)
                if qty := str(rec.get("net_quantity", "")).strip():
                    quantities.append(qty)
                if place := str(rec.get("manufacturing_places", "")).strip():
                    cities.append(place)
        except Exception as exc:
            logger.warning("Could not read %s: %s", fpath, exc)

    # Curated subset of clean unlabelled multi-word commodity descriptions (2-4 words).
    for desc in unlabelled_generics:
        add(DF.GENERIC_NAME.value, [desc])

    for i in range(180):
        price = f"{rng.randint(10, 1999)}.{rng.choice(['00', '50'])}"
        cur = rng.choice(["Rs.", "₹", "INR", "Rs"])
        prefix = rng.choice(["Maximum Retail Price:", "MRP:", "M.R.P.", "MRP", "Retail Sale Price:", "M.R.P. Rs.", "M.R.P. (Incl. of all taxes):"])
        suffix = rng.choice(["", " (inclusive of all taxes)", " (incl. of all taxes)", "/-"])
        add(DF.RETAIL_SALE_PRICE.value, [f"{prefix} {cur} {price}{suffix}"])

        qty = rng.choice(quantities)
        qpref = rng.choice(["Net Quantity:", "Net Qty:", "Net Wt:", "Net Wt.", "Net Weight:", "Quantity:", "Net Content:", "Net Wt / Vol:"])
        add(DF.NET_QUANTITY.value, [f"{qpref} {qty}"])

        usp = f"{rng.uniform(0.2, 15.0):.2f}"
        unit = rng.choice(["g", "ml", "kg", "unit"])
        add(DF.UNIT_SALE_PRICE.value, [f"Unit Sale Price: Rs. {usp} per {unit}", f"USP: ₹{usp}/{unit}", f"USP Rs.{usp}/{unit}"])

        comp = rng.choice(companies)
        mpref = rng.choice(["Manufactured by:", "Mfd by:", "Mfg by:", "Mfd. by:", "Marketed by:", "Mktd. by:"])
        add(DF.MANUFACTURER_NAME.value, [f"{mpref} {comp}"])
        if rng.random() < 0.75:
            estate, pmin, pmax = rng.choice(addr_estates)
            apref = rng.choice(addr_prefixes)
            anum = f"{rng.randint(1, 299)}" if rng.random() < 0.7 else f"{rng.choice(['A', 'B', 'C', 'D'])}-{rng.randint(1, 99)}"
            pin = rng.randint(pmin, pmax)
            add(DF.MANUFACTURER_ADDRESS.value, [f"{apref} {anum}, {estate} {pin}"])
        else:
            add(DF.MANUFACTURER_ADDRESS.value, [rng.choice(cities)])
        add(DF.PACKER_NAME.value, [f"{rng.choice(['Packed by:', 'Pkd by:', 'Pkd. by:', 'Pkgd. by:'])} {comp}"])
        add(DF.IMPORTER_NAME.value, [f"{rng.choice(['Imported by:', 'Imported & Marketed by:'])} {comp}"])

        mo = f"{rng.randint(1, 12):02d}"
        yr = rng.randint(2024, 2027)
        dpref = rng.choice(["Mfg Date:", "Date of Manufacture:", "Mfd:", "Manufactured on:", "Mfg. Date:", "DOM:"])
        add(DF.MANUFACTURE_DATE.value, [f"{dpref} {rand_date(2024, 2027)}"])
        add(DF.PACKING_DATE.value, [f"{rng.choice(['Pkd Date:', 'Packed on:', 'Date of Packing:', 'Pkd:', 'DOP:'])} {rand_date(2024, 2027)}"])
        imp_pref = rng.choice([
            "Date of Import:", "Import Date:", "Imported on:",
            "Date of Imp.:", "Imp. Date:", "DOI:", "Month & Year of Import:",
        ])
        add(DF.IMPORT_DATE.value, [f"{imp_pref} {rand_date(2024, 2027)}"])

        bb = rng.choice([
            f"Best Before: {rng.randint(6, 24)} months from date of packaging",
            f"Best Before: {mo}/{yr + 1}",
            f"BB: {mo}/{yr + 1}",
            f"Use By: {mo}/{yr + 1}",
            f"Expiry Date: {mo}/{yr + 1}",
            f"Best before {rng.randint(3, 18)} months from mfg",
        ])
        add(DF.BEST_BEFORE.value, [bb])

        b = rng.choice(brands).lower().replace(" ", "")
        phone = f"1800-{rng.randint(100, 999)}-{rng.randint(1000, 9999)}"
        add(DF.CONSUMER_CARE.value, [
            f"{rng.choice(['Consumer Care:', 'Customer Care:', 'Helpline:'])} care@{b}.in | {phone}",
            f"For feedback contact: support@{b}.com, {phone}",
        ])

        country = rng.choice([
            "India", "Switzerland", "Germany", "Japan", "USA", "Italy", "Thailand",
            "Vietnam", "Malaysia", "Republic of Korea", "Indonesia", "UK", "France",
            "UAE", "Singapore", "China",
        ])
        add(DF.COUNTRY_OF_ORIGIN.value, [
            f"{rng.choice(['Country of Origin:', 'Made in', 'Origin:', 'Product of'])} {country}",
        ])

        add(DF.GENERIC_NAME.value, [f"{rng.choice(generic_prefixes)} {rng.choice(generics)}"])
        add(DF.BRAND_NAME.value, [f"Brand: {rng.choice(brands)}", f"Brand Name: {rng.choice(brands)}"])

        # Hard negatives: varied unique nutrition tables, serving sizes, ingredients,
        # FSSAI licenses, batch/lot codes, barcodes, allergens, storage, and promos.
        add(NONE_LABEL, [
            "(inclusive of all taxes)",
            "SYNTHETIC DEMO LABEL - NOT A REAL PRODUCT",
            "Ingredients: Rice flour, corn, edible vegetable oil, spices, salt",
            "INGREDIENTS: Wheat flour (Atta) 55.53%, Sugar, Refined palm oil",
            f"Nutrition Information per {rng.choice(['100 g', '100 ml'])}: Energy {rng.randint(150, 580)} kcal, Protein {rng.randint(1, 20)} g",
            f"Serving Size: {rng.randint(10, 60)} {rng.choice(['g', 'ml'])} (approx. {rng.randint(1, 6)} {rng.choice(['biscuits', 'servings', 'pieces'])})",
            f"Energy {rng.randint(100, 590)} kcal | Total Fat {rng.randint(1, 35)} g | Saturated Fat {rng.randint(0, 15)} g",
            f"Carbohydrates {rng.randint(10, 85)} g | Added Sugar {rng.randint(0, 45)} g | Total Sugars {rng.randint(0, 50)}.{rng.randint(0, 9)} g",
            f"Protein {rng.randint(1, 25)} g | Sodium {rng.randint(10, 950)} mg | Dietary Fibre {rng.randint(0, 12)} g",
            f"FSSAI Lic. No. 100{rng.randint(10000000000, 99999999999)}",
            f"Batch No: {rng.choice(['B', 'L', 'LOT', 'BN'])}{rng.randint(1000, 9999)}{rng.choice(['A', 'B', 'C', 'K', 'X'])}",
            f"Barcode: 890{rng.randint(1000000000, 9999999999)}",
            f"ALLERGEN ADVICE: Contains {rng.choice(['wheat', 'milk', 'soy', 'peanuts', 'tree nuts'])} and {rng.choice(['barley', 'sesame', 'oats', 'gluten'])}",
            f"{rng.randint(5, 25)}% EXTRA FREE",
            "Store in a cool and dry place",
            "STORAGE CONDITIONS: STORE IN A COOL, DRY PLACE",
            "Keep away from direct sunlight. Store in airtight container.",
            "For external use only. Keep out of reach of children",
            "Once opened, transfer contents to an airtight container",
            "Shake well before use. Serve chilled.",
            "Recycle this pouch responsibly",
            "Contains permitted natural colours and added flavours",
            "100% Vegetarian - No Artificial Preservatives",
            f"Proprietary Food - {rng.choice(['Namkeen', 'Biscuits', 'Confectionery', 'Beverage'])} ({rng.randint(1, 16)}.{rng.randint(1, 9)})",
            "For industrial & institutional use only",
            "fssai",
            "BRAND",
            "LOT No.",
            "PKD.:",
            "MARKETED BY:",
            "Use By:",
            "Contact Information",
            "Item Type Name",
            f"Unit No. {rng.randint(100, 2999)}, {rng.randint(1, 25)}th Floor, Tower {rng.choice(['A', 'B', 'C'])}",
            "For brand owner's address, please scan the QR code",
            "MADE WITH THE WORLD'S FINEST INGREDIENTS",
            "CHOCOLATE",
            "EXTRA",
            "BISCUIT",
            "WITH",
            "CREME",
            "NUTRITIONAL INFORMATION",
            "Item Form",
            "Product Details",
            f"Ref No. {10000 + i}",
        ])

    return texts, labels


def train_field_retriever(save_path: Path = FIELD_MODEL_PATH) -> dict:
    """Train the upgraded char+word TF-IDF + LogisticRegression field retriever."""
    raw_texts, raw_labels = _build_field_training_corpus()
    texts, labels = _deduplicate_corpus(raw_texts, raw_labels)
    logger.info(
        "Deduplicated Field Retriever corpus: %d -> %d unique label lines.",
        len(raw_texts),
        len(texts),
    )
    X_train, X_val, y_train, y_val = train_test_split(
        texts, labels, test_size=0.2, stratify=labels, random_state=42
    )
    assert set(X_train).isdisjoint(set(X_val)), "Train/val leakage detected after deduplication!"

    features = FeatureUnion([
        (
            "char_tfidf",
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(2, 6),
                max_features=35000,
                sublinear_tf=True,
            ),
        ),
        (
            "word_tfidf",
            TfidfVectorizer(
                analyzer="word",
                ngram_range=(1, 3),
                max_features=15000,
                sublinear_tf=True,
            ),
        ),
    ])

    pipeline = Pipeline([
        ("features", features),
        (
            "clf",
            LogisticRegression(
                max_iter=1500,
                C=10.0,
                random_state=42,
            ),
        ),
    ])
    logger.info("Training custom Field Retriever on %d label lines...", len(X_train))
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_val)
    val_acc = float(pipeline.score(X_val, y_val))
    macro_f1 = float(f1_score(y_val, y_pred, average="macro"))
    report = classification_report(y_val, y_pred, output_dict=True, zero_division=0)
    logger.info(
        "Custom Field Retriever validation accuracy: %.2f%% (macro-F1: %.2f%%)",
        val_acc * 100.0,
        macro_f1 * 100.0,
    )

    save_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, save_path, compress=3)
    logger.info("Saved Field Retriever model to %s (%.2f MB)", save_path, save_path.stat().st_size / 1e6)

    return {
        "model": "TF-IDF (char+word) + LogisticRegression",
        "raw_samples": len(raw_texts),
        "num_samples": len(texts),
        "train_samples": len(X_train),
        "val_samples": len(X_val),
        "verbatim_overlap": 0,
        "num_classes": len(set(labels)),
        "val_accuracy": round(val_acc, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class": {
            k: {
                "precision": round(float(v["precision"]), 4),
                "recall": round(float(v["recall"]), 4),
                "f1": round(float(v["f1-score"]), 4),
                "support": int(v["support"]),
            }
            for k, v in report.items()
            if isinstance(v, dict) and k not in {"macro avg", "weighted avg"}
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MetriGuard AI custom ML models.")
    parser.add_argument(
        "--field-only",
        action="store_true",
        help="Retrain only field_retriever.joblib and preserve existing char_ocr metrics.",
    )
    args = parser.parse_args()

    existing: dict = {}
    if METRICS_PATH.exists():
        try:
            existing = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            existing = {}

    if args.field_only:
        field_metrics = train_field_retriever()
        summary = {
            **({"char_ocr": existing["char_ocr"]} if "char_ocr" in existing else {}),
            "field_retriever": field_metrics,
        }
        METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
        METRICS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        logger.info(
            "Field-only training complete. Field Retriever acc: %.2f%% (F1 %.2f%%, overlap: %d)",
            field_metrics["val_accuracy"] * 100.0,
            field_metrics["macro_f1"] * 100.0,
            field_metrics["verbatim_overlap"],
        )
        return

    char_metrics = train_char_ocr()
    field_metrics = train_field_retriever()
    summary = {
        "char_ocr": char_metrics,
        "field_retriever": field_metrics,
    }
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(
        "Training complete. CNN Char OCR acc: %.2f%% (F1 %.2f%%) | Field Retriever acc: %.2f%% (F1 %.2f%%)",
        char_metrics["val_accuracy"] * 100.0,
        char_metrics["macro_f1"] * 100.0,
        field_metrics["val_accuracy"] * 100.0,
        field_metrics["macro_f1"] * 100.0,
    )


if __name__ == "__main__":
    main()
