"""Reference data: app metadata, demo scenarios, the real-product dataset and benchmark."""

from __future__ import annotations

from functools import lru_cache

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import Response

from ...core.config import get_settings
from ..deps import CurrentUser, current_user, require
from ..serialize import sniff_mime
from ..util import records

router = APIRouter(tags=["data"])

ENGINE_LABELS = {
    "local": "Local Hybrid ML (PP-OCRv6 + PyTorch CNN, offline)",
    "rapidocr": "RapidOCR PP-OCRv6 (pretrained ONNX, offline)",
    "gemini": "Gemini vision (cloud API)",
}


@router.get("/meta")
def meta() -> dict:
    """Public application metadata (used on the sign-in page)."""
    from ...compliance.engine import load_ruleset
    from ...dataset.off_dataset import load_dataset
    from ...perception.gemini_engine import gemini_configured, groq_configured
    from ..engines import CLOUD_ENGINES, LOCAL_PRIORITY, usable_engines

    settings = get_settings()
    ruleset = load_ruleset()
    try:
        dataset_count = len(load_dataset())
    except Exception:  # pragma: no cover - dataset is optional
        dataset_count = 0
    engines = usable_engines()
    default_eng = next(
        (k for k in (*LOCAL_PRIORITY, *CLOUD_ENGINES) if k in engines),
        next(iter(engines), ""),
    )
    fallback_chain = []
    if settings.cloud_fallback:
        if gemini_configured():
            fallback_chain.append("Gemini")
        if groq_configured():
            fallback_chain.append("Groq")
    local_label = (
        f"Local Hybrid ML (PP-OCRv6 + PyTorch CNN, {' -> '.join(fallback_chain)} fallback)"
        if fallback_chain
        else ENGINE_LABELS["local"]
    )
    return {
        "app": "MetriGuard",
        "ruleset": {
            "title": ruleset.get("title", ""),
            "version": ruleset.get("version", ""),
            "rule_count": len(ruleset.get("rules", [])),
        },
        "engines": [
            {
                "key": k,
                "label": (
                    local_label
                    if k == "local"
                    else (str(v) if k in CLOUD_ENGINES else ENGINE_LABELS.get(k, str(v)))
                ),
            }
            for k, v in engines.items()
        ],
        "default_engine": default_eng,
        "llm_enabled": settings.llm_enabled,
        "dataset_count": dataset_count,
        "max_upload_mb": settings.max_upload_mb,
        "allowed_image_types": list(settings.allowed_image_types),
    }


@router.get("/ml/metrics")
def ml_metrics(_: CurrentUser = Depends(current_user)) -> dict:
    """Training and validation metrics for the custom-trained PyTorch CNN and Field Retriever."""
    import json
    from ...ml.train import METRICS_PATH

    if not METRICS_PATH.exists():
        return {"available": False}
    try:
        data = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        return {"available": True, **data}
    except (OSError, ValueError):
        return {"available": False}


# --------------------------------------------------------------------------- #
# Demo scenarios
# --------------------------------------------------------------------------- #
@router.get("/demo/scenarios")
def scenarios(_: CurrentUser = Depends(current_user)) -> list[dict]:
    from ...demo.generator import cached_scenarios

    return [
        {
            "key": s.key, "title": s.title, "description": s.description, "expected": s.expected,
            "calibration": s.calibration,
            "images": [
                {"index": i, "filename": name, "category": cat.value}
                for i, (name, cat, _data) in enumerate(s.images)
            ],
        }
        for s in cached_scenarios()
    ]


@router.get("/demo/scenarios/{key}/images/{index}")
def scenario_image(key: str, index: int, _: CurrentUser = Depends(current_user)) -> Response:
    from ...demo.generator import get_scenario

    s = get_scenario(key)
    if s is None or not 0 <= index < len(s.images):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Scenario image not found.")
    data = s.images[index][2]
    return Response(data, media_type=sniff_mime(data), headers={"Cache-Control": "private, max-age=3600"})


# --------------------------------------------------------------------------- #
# Real-product dataset
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def _items_cached():
    from ...dataset.off_dataset import load_dataset

    return tuple(load_dataset())


def _item(item_id: str):
    item = next((i for i in _items_cached() if i.item_id == item_id), None)
    if item is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Dataset item not found.")
    return item


@router.get("/dataset")
def dataset(
    q: str = "", panel: str = "", offset: int = 0, limit: int = Query(24, le=200),
    _: CurrentUser = Depends(current_user),
) -> dict:
    items = list(_items_cached())
    if panel in ("front", "back"):
        items = [i for i in items if i.panel == panel]
    if q:
        needle = q.lower()
        items = [i for i in items if needle in f"{i.product_name} {i.brand} {i.barcode}".lower()]
    page = items[offset: offset + limit]
    return {
        "total": len(items),
        "items": [
            {
                "item_id": i.item_id, "barcode": i.barcode, "panel": i.panel, "title": i.title,
                "product_name": i.product_name, "brand": i.brand, "net_quantity": i.net_quantity,
                "country_of_origin": i.country_of_origin, "filename": i.filename,
            }
            for i in page
        ],
    }


@lru_cache(maxsize=512)
def _thumb(path: str) -> bytes:
    from pathlib import Path

    from ...dataset.off_dataset import thumbnail

    return thumbnail(Path(path))


@router.get("/dataset/{item_id}/image")
def dataset_image(item_id: str, thumb: bool = False, _: CurrentUser = Depends(current_user)) -> Response:
    item = _item(item_id)
    data = _thumb(str(item.image_path)) if thumb else item.image_path.read_bytes()
    return Response(data, media_type=sniff_mime(data), headers={"Cache-Control": "private, max-age=86400"})


@router.get("/benchmark")
def benchmark(engine: str = "", _: CurrentUser = Depends(require("inspection.view"))) -> dict:
    from ...dataset.benchmark import results_frame, summarise
    from ...dataset.off_dataset import dataset_summary
    from ...perception.ocr_engine import available_engines

    items = list(_items_cached())
    engines = {}
    frames = {}
    for key in ("local", "custom", "rapidocr"):
        df = results_frame(key, items)
        if df.empty:
            continue
        frames[key] = df
        engines[key] = {"label": ENGINE_LABELS.get(key, key), "available": key in available_engines(),
                        **summarise(df)}

    gallery_key = engine if engine in frames else ("local" if "local" in frames else ("rapidocr" if "rapidocr" in frames else next(iter(frames), "")))
    rows = []
    panel_mix = []
    histogram = {}
    if gallery_key:
        df = frames[gallery_key]
        rows = records(df, [
            "item_id", "barcode", "panel", "product", "brand", "ms", "text_regions", "plausibility",
            "gate_tripped", "verdict", "score", "findings", "panel_type", "declarations_found",
            "netq_truth", "netq_extracted", "netq_match", "brand_read", "corrections", "ocr_excerpt",
            "error",
        ])
        vc = df["panel_type"].fillna("Unknown").value_counts()
        panel_mix = [{"key": k, "count": int(v)} for k, v in vc.items()]
    for key, df in frames.items():
        bins = [0] * 20
        for p in df["plausibility"].fillna(0):
            bins[min(19, int(float(p) * 20))] += 1
        histogram[key] = bins
    return {
        "dataset": dataset_summary(items),
        "engines": engines,
        "gallery_engine": gallery_key,
        "rows": rows,
        "panel_mix": panel_mix,
        "plausibility_histogram": histogram,
        "gate_threshold": get_settings().ocr_plausibility_min,
    }
