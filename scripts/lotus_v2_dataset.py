"""Build, audit, and load frozen Dataset v2 (multi-seed 2048 color-preserving).

Dataset v2 extends frozen v1 (`yolo_dataset_rebalanced2048_colorpreserve`) with
264 newly annotated real multi-seed images from `dataset/multiseed_v2/` grouped
strictly by EXIF capture session to guarantee zero cross-split leakage:
  - `train`: v1 train (413 single + 54 multi + 600 synth PNG) + 178 round-2 real multi
  - `val`:   v1 val (103 single + 12 multi + 80 synth PNG) + 33 round-2 cross-camera real multi
  - `test_v1`: exact byte-for-byte v1 test (28 single + 11 multi = 39 images, 165 boxes)
  - `test_v2`: brand-new independent session holdout (53 round-2 real multi images, 428 boxes)

Original v1 dataset and v1 sources are never modified.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import yaml
from PIL import Image, ImageOps

from scripts.lotus_complete_dataset import (
    STANDARD_DIR as V1_STANDARD_DIR,
    STANDARD_FINGERPRINT as V1_STANDARD_FINGERPRINT,
    load_standard_dataset as load_v1_standard_dataset,
)
from scripts.lotus_dataset import EXTENSIONS, NAMES, digest, read_record, signature, yolo_text
from scripts.lotus_dense_synthesis import _parse_and_validate_yolo_label
from scripts.lotus_preprocess import POLICY as PREPROCESS_POLICY, plan_transform, render_image, transform_boxes

V2_POLICY = "lotus_v2_multiseed_session_disjoint_colorpreserve_v1"
V2_STANDARD_DIR = "yolo_dataset_v2_multiseed2048_colorpreserve"
V2_LOADER_VERSION = 2
V2_SPLITS = ("train", "val", "test_v1", "test_v2")

# Optimal whole-session partition across the 8 EXIF-separated round-2 capture sessions
# (0% cross-session leakage; balanced class coverage across train, val, and test_v2).
DEFAULT_ROUND2_SESSION_SPLITS: dict[str, str] = {
    "r2_session_00_other": "val",
    "r2_session_01_1352": "test_v2",
    "r2_session_02_1409": "train",
    "r2_session_03_1517": "train",
    "r2_session_04_1535": "train",
    "r2_session_05_1603": "test_v2",
    "r2_session_06_1636": "train",
    "r2_session_07_1721": "train",
}


def load_round2_groups(groups_csv: Path) -> dict[str, dict[str, str]]:
    with Path(groups_csv).open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if not {"path", "group"} <= set(reader.fieldnames or []):
            raise ValueError("groups_v2.csv requires path,group columns")
        result: dict[str, dict[str, str]] = {}
        for row in reader:
            rel = row["path"].strip()
            group = row["group"].strip()
            if not rel or not group or rel in result:
                raise ValueError(f"Invalid or duplicate group entry: {rel}")
            result[rel] = {
                "group": group,
                "exif_datetime": row.get("exif_datetime", "").strip(),
                "camera": row.get("camera", "").strip(),
            }
    return result


def scan_round2_sources(
    source_root: Path,
    round2_subdir: str = "multiseed_v2",
    groups_csv: Path | None = None,
) -> list[dict[str, Any]]:
    source_root = Path(source_root).resolve()
    r2_dir = source_root / round2_subdir
    if not r2_dir.is_dir():
        raise ValueError(f"Missing round-2 source directory: {r2_dir}")
    csv_path = Path(groups_csv) if groups_csv is not None else (r2_dir / "groups_v2.csv")
    group_meta = load_round2_groups(csv_path)

    files = sorted(
        p for p in r2_dir.rglob("*") if p.is_file() and not p.is_symlink() and p.suffix.lower() in EXTENSIONS
    )
    if not files:
        raise ValueError(f"No images found in {r2_dir}")

    records: list[dict[str, Any]] = []
    seen_pixels: dict[str, str] = {}
    for img_path in files:
        rec = read_record(img_path, source_root)
        rel = rec["source"]
        if rel not in group_meta:
            raise ValueError(f"Image missing from groups_v2.csv: {rel}")
        px = rec["pixel_sha256"]
        if px in seen_pixels:
            raise ValueError(f"Duplicate pixel image inside round-2 sources: {rel} == {seen_pixels[px]}")
        seen_pixels[px] = rel
        rec["group"] = group_meta[rel]["group"]
        rec["exif_datetime"] = group_meta[rel]["exif_datetime"]
        rec["camera"] = group_meta[rel]["camera"]
        rec["id"] = signature(f"v2:{rel}")[:20]
        records.append(rec)

    if set(group_meta) != {r["source"] for r in records}:
        missing = set(group_meta) ^ {r["source"] for r in records}
        raise ValueError(f"groups_v2.csv does not match round-2 files: {sorted(missing)[:5]}")
    return records


def write_v2_configs(output: Path, final_path: Path | None = None) -> None:
    output = Path(output)
    # Không ghi cứng `path:` tuyệt đối để data*.yaml chạy trực tiếp trên mọi máy (macOS/Linux/Colab)
    base_cfg = dict(nc=3, names=dict(enumerate(NAMES)))

    val_real_imgs = sorted((output / "images/val/real_single").glob("*.jpg")) + sorted(
        (output / "images/val/real_multi").glob("*.jpg")
    )
    (output / "val_real.txt").write_text(
        "".join("./" + p.relative_to(output).as_posix() + "\n" for p in val_real_imgs),
        encoding="utf-8",
    )

    train_real_imgs = sorted((output / "images/train/real_single").glob("*.jpg")) + sorted(
        (output / "images/train/real_multi").glob("*.jpg")
    )
    (output / "train_real.txt").write_text(
        "".join("./" + p.relative_to(output).as_posix() + "\n" for p in train_real_imgs),
        encoding="utf-8",
    )

    test_combined_imgs = (
        sorted((output / "images/test_v1/real_single").glob("*.jpg"))
        + sorted((output / "images/test_v1/real_multi").glob("*.jpg"))
        + sorted((output / "images/test_v2/real_multi").glob("*.jpg"))
    )
    (output / "test_combined.txt").write_text(
        "".join("./" + p.relative_to(output).as_posix() + "\n" for p in test_combined_imgs),
        encoding="utf-8",
    )

    yaml_specs = [
        ("data.yaml", "images/train", "val_real.txt", "images/test_v2"),
        ("data_val_real.yaml", "images/train", "val_real.txt", "images/test_v2"),
        ("data_val_real_multi.yaml", "images/train", "images/val/real_multi", "images/test_v2"),
        ("data_val_dense.yaml", "images/train", "images/val/synthetic_multi", "images/test_v2"),
        ("data_val_combined.yaml", "images/train", "images/val", "images/test_v2"),
        ("data_test_v1.yaml", "images/train", "val_real.txt", "images/test_v1"),
        ("data_test_v2.yaml", "images/train", "val_real.txt", "images/test_v2"),
        ("data_test_combined.yaml", "images/train", "val_real.txt", "test_combined.txt"),
        ("data_train_real_only.yaml", "train_real.txt", "val_real.txt", "images/test_v2"),
    ]
    for filename, train_ref, val_ref, test_ref in yaml_specs:
        payload = dict(base_cfg, train=train_ref, val=val_ref, test=test_ref)
        (output / filename).write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def write_v2_statistics(output: Path, data: dict[str, Any]) -> None:
    output = Path(output)
    statistics: list[dict[str, Any]] = []
    per_image: list[dict[str, Any]] = []
    for split in V2_SPLITS:
        rows = data["splits"][split]
        for kind in ("real_single", "real_multi", "synthetic_multi"):
            group = [r for r in rows if r["kind"] == kind]
            sizes = [len(r["boxes"]) for r in group]
            classes = Counter(cid for r in group for cid in r["classes"])
            statistics.append(
                dict(
                    split=split,
                    kind=kind,
                    images=len(group),
                    boxes=sum(sizes),
                    min_boxes=min(sizes, default=0),
                    max_boxes=max(sizes, default=0),
                    **{n: classes[c] for c, n in enumerate(NAMES)},
                )
            )
        for r in rows:
            per_image.append(
                dict(
                    split=split,
                    origin=r["origin"],
                    kind=r["kind"],
                    group=r.get("group", ""),
                    image=r["image"],
                    label=r["label"],
                    boxes=len(r["boxes"]),
                    image_sha256=r["image_sha256"],
                )
            )

    for name, rows in [("statistics.csv", statistics), ("per_image.csv", per_image)]:
        with (output / name).open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    session_rows: list[dict[str, Any]] = []
    for split in V2_SPLITS:
        by_group: dict[str, list[dict[str, Any]]] = {}
        for r in data["splits"][split]:
            if r["origin"] == "round2":
                by_group.setdefault(r["group"], []).append(r)
        for grp, items in sorted(by_group.items()):
            cls = Counter(cid for r in items for cid in r["classes"])
            session_rows.append(
                dict(
                    session=grp,
                    split=split,
                    images=len(items),
                    boxes=sum(len(r["boxes"]) for r in items),
                    immature=cls[0],
                    mature=cls[1],
                    overripe=cls[2],
                )
            )
    if session_rows:
        with (output / "session_splits.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(session_rows[0]))
            writer.writeheader()
            writer.writerows(session_rows)

    lines = [
        "# Dataset v2 — Multi-seed 2048 Color-Preserving",
        "",
        "Dataset huấn luyện & đánh giá phiên bản **v2** cho *Nelumbo nucifera* (`2048 × 2048 px`, giữ màu nguồn, không HSV augmentation).",
        "Bộ dữ liệu v1 (`yolo_dataset_rebalanced2048_colorpreserve/`) được giữ nguyên bất biến cho báo cáo cuối kỳ học phần.",
        "",
        "## Tổng quan phân bổ",
        "",
        "| Split | Thật đơn hạt | Thật đa hạt | Synthetic đa hạt (PNG) | Tổng ảnh | Tổng bbox | `immature` | `mature` | `overripe` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for split in V2_SPLITS:
        rows = data["splits"][split]
        k_cnt = Counter(r["kind"] for r in rows)
        c_cnt = Counter(cid for r in rows for cid in r["classes"])
        lines.append(
            f"| `{split}` | {k_cnt['real_single']} | {k_cnt['real_multi']} | {k_cnt['synthetic_multi']} | "
            f"{len(rows)} | {sum(len(r['boxes']) for r in rows)} | {c_cnt[0]} | {c_cnt[1]} | {c_cnt[2]} |"
        )
    lines += [
        "",
        "## Chính sách chia phiên chụp đợt 2 (chống rò rỉ dữ liệu)",
        "",
        "Toàn bộ 264 ảnh đa hạt thật đợt 2 (`dataset/multiseed_v2/`) được gom thành **8 phiên chụp độc lập theo EXIF** (cách nhau > 120 giây) và phân bổ nguyên phiên:",
        "",
        "| Phiên chụp | Split | Ảnh | Bbox | `immature` | `mature` | `overripe` |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for sr in session_rows:
        lines.append(
            f"| `{sr['session']}` | `{sr['split']}` | {sr['images']} | {sr['boxes']} | "
            f"{sr['immature']} | {sr['mature']} | {sr['overripe']} |"
        )
    lines += [
        "",
        "## Tập cấu hình YAML đánh giá song song",
        "",
        "- `data.yaml`: cấu hình chuẩn v2 (`train`: 1.245 ảnh, `val`: 148 ảnh thật qua `val_real.txt`, `test`: `images/test_v2`).",
        "- `data_test_v1.yaml`: đánh giá trên đúng **39 ảnh test v1** (byte-for-byte giống v1) để đối chứng trực tiếp **v2 vs v1**.",
        "- `data_test_v2.yaml`: đánh giá trên **53 ảnh đa hạt thật độc lập hoàn toàn** (2 phiên chụp tách biệt, 428 hạt).",
        "- `data_test_combined.yaml`: đánh giá gộp cả 92 ảnh test thật (`test_v1` + `test_v2`).",
        "- `data_val_real_multi.yaml`: đánh giá chuyên biệt trên **45 ảnh validation đa hạt thật** (gồm 33 ảnh khác camera).",
        "- `data_val_dense.yaml`: 80 ảnh validation synthetic mật độ cao.",
        "- `data_train_real_only.yaml`: cấu hình ablation chỉ train trên **645 ảnh thật** (không dùng synthetic).",
        "",
        "## Xác minh toàn vẹn",
        "",
        "```bash",
        ".venv/bin/python -m scripts.lotus_v2_dataset",
        "```",
        "",
        f"- **Policy:** `{data['policy']}`",
        f"- **v2 Fingerprint:** `{data['dataset_fingerprint']}`",
        f"- **v1 Base Fingerprint:** `{data['v1_source_fingerprint']}`",
    ]
    (output / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def audit_v2_dataset(output: Path) -> tuple[dict[str, Any], str]:
    output = Path(output).resolve()
    manifest_path = output / "complete_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing v2 manifest: {manifest_path}")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if data.get("policy") != V2_POLICY or data.get("names") != NAMES:
        raise ValueError("Unexpected Dataset v2 policy or class names")
    expected_fp = data.get("dataset_fingerprint")
    calc_fp = signature({k: v for k, v in data.items() if k != "dataset_fingerprint"})
    if expected_fp != calc_fp:
        raise ValueError("Dataset v2 manifest fingerprint mismatch")

    stamp_path = output / "STANDARD.json"
    if stamp_path.is_file():
        stamp = json.loads(stamp_path.read_text(encoding="utf-8"))
        if stamp.get("fingerprint") != expected_fp:
            raise ValueError("STANDARD.json fingerprint mismatch")

    if set(data.get("splits", {})) != set(V2_SPLITS):
        raise ValueError(f"Expected splits {V2_SPLITS}, got {tuple(data.get('splits', {}))}")

    expected_files: set[Path] = set()
    image_hash_owner: dict[str, str] = {}
    pixel_hash_owner: dict[str, str] = {}
    group_owner: dict[str, str] = {}
    id_set: set[str] = set()
    real_source_split: dict[str, str] = {}

    # Pass 1: index all real image IDs and verify files/hashes/boxes/groups
    for split in V2_SPLITS:
        for row in data["splits"][split]:
            rid = row["id"]
            if rid in id_set:
                raise ValueError(f"Duplicate row id: {rid}")
            id_set.add(rid)
            if row["kind"].startswith("real_"):
                real_source_split[rid] = split

    for split in V2_SPLITS:
        for row in data["splits"][split]:
            img_rel = row["image"]
            lbl_rel = row["label"]
            if not img_rel.startswith(f"images/{split}/") or not lbl_rel.startswith(f"labels/{split}/"):
                raise ValueError(f"Split/path mismatch: {img_rel}")
            image = (output / img_rel).resolve()
            label = (output / lbl_rel).resolve()
            if not image.is_relative_to(output) or not label.is_relative_to(output):
                raise ValueError(f"Unsafe path outside dataset: {img_rel}")
            expected_files.update((image, label))
            if not image.is_file() or not label.is_file():
                raise FileNotFoundError(f"Missing image or label: {img_rel}")
            if digest(image) != row["image_sha256"] or digest(label) != row["label_sha256"]:
                raise ValueError(f"Hash mismatch on exported file: {img_rel}")

            ids = _parse_and_validate_yolo_label(label)
            if Counter(ids) != Counter(row["classes"]) or len(ids) != len(row["boxes"]):
                raise ValueError(f"Label/manifest mismatch: {lbl_rel}")
            if label.read_text(encoding="utf-8") != yolo_text(row):
                raise ValueError(f"YOLO label coordinates differ from manifest: {lbl_rel}")

            if image_hash_owner.setdefault(row["image_sha256"], split) != split:
                raise ValueError(f"Cross-split duplicate image_sha256: {img_rel}")
            px = row.get("pixel_sha256")
            if px and pixel_hash_owner.setdefault(px, split) != split:
                raise ValueError(f"Cross-split pixel leakage: {img_rel}")
            grp = row.get("group")
            if grp and group_owner.setdefault(grp, split) != split:
                raise ValueError(f"Cross-split capture group leakage: {grp} ({img_rel})")

            if row["kind"] == "synthetic_multi":
                if split in ("test_v1", "test_v2") or len(ids) < 2:
                    raise ValueError(f"Invalid synthetic placement or box count: {img_rel}")
                if image.suffix != ".png":
                    raise ValueError(f"Color-preserving synthetic must be PNG: {img_rel}")
                for sid in row["source_ids"]:
                    if real_source_split.get(sid) != split:
                        raise ValueError(f"Cross-split synthetic provenance {sid} in {img_rel}")
            else:
                wanted = "real_multi" if len(ids) >= 2 else "real_single" if len(ids) == 1 else "real_negative"
                if row["kind"] != wanted:
                    raise ValueError(f"Wrong real kind {row['kind']} != {wanted} for {img_rel}")

    actual_files = {
        p.resolve()
        for folder in ("images", "labels")
        for p in (output / folder).rglob("*")
        if p.is_file() and p.suffix != ".cache" and p.name != ".DS_Store"
    }
    if actual_files != expected_files:
        diff = actual_files ^ expected_files
        raise ValueError(f"Unexpected or missing files in Dataset v2 ({len(diff)} diffs)")

    return data, expected_fp


def load_v2_dataset(output: Path | None = None) -> tuple[dict[str, Any], str]:
    target = Path(output or Path(__file__).resolve().parents[1] / V2_STANDARD_DIR).resolve()
    return audit_v2_dataset(target)


def _process_round2_item(
    item: tuple[dict[str, Any], str, Path, Path, int]
) -> dict[str, Any]:
    rec, split, source_root, stage, size = item
    src_path = source_root / rec["source"]
    crop_allowed = split == "train"
    plan = plan_transform(
        rec["width"], rec["height"], rec["boxes"], size=size, crop_allowed=crop_allowed, margin_fraction=0.02
    )
    new_boxes = transform_boxes(rec["boxes"], plan)
    with Image.open(src_path) as raw:
        rgb = ImageOps.exif_transpose(raw).convert("RGB")
        rendered = render_image(rgb, plan)

    kind = "real_multi" if len(new_boxes) >= 2 else "real_single"
    img_rel = Path("images") / split / kind / f"{rec['id']}.jpg"
    lbl_rel = Path("labels") / split / kind / f"{rec['id']}.txt"
    img_dst = stage / img_rel
    lbl_dst = stage / lbl_rel
    img_dst.parent.mkdir(parents=True, exist_ok=True)
    lbl_dst.parent.mkdir(parents=True, exist_ok=True)
    rendered.save(img_dst, format="JPEG", quality=97, subsampling=0)

    row = dict(
        id=rec["id"],
        origin="round2",
        source=rec["source"],
        group=rec["group"],
        exif_datetime=rec.get("exif_datetime", ""),
        camera=rec.get("camera", ""),
        kind=kind,
        image=img_rel.as_posix(),
        label=lbl_rel.as_posix(),
        width=size,
        height=size,
        boxes=new_boxes,
        classes=[int(b[0]) for b in new_boxes],
        source_ids=[rec["id"]],
        source_sha256=rec["sha256"],
        pixel_sha256=rec["pixel_sha256"],
        annotation_sha256=rec["annotation_sha256"],
        preprocess_policy=PREPROCESS_POLICY,
        transform=plan,
    )
    lbl_dst.write_text(yolo_text(row), encoding="utf-8")
    row["image_sha256"] = digest(img_dst)
    row["label_sha256"] = digest(lbl_dst)
    return row


def build_v2_dataset(
    v1_dir: Path | None = None,
    source_root: Path | None = None,
    output: Path | None = None,
    round2_subdir: str = "multiseed_v2",
    session_splits: dict[str, str] | None = None,
    include_v1_synthetic: bool = True,
    size: int = 2048,
    workers: int = 4,
) -> dict[str, Any]:
    repo_root = Path(__file__).resolve().parents[1]
    v1_dir = Path(v1_dir or repo_root / V1_STANDARD_DIR).resolve()
    source_root = Path(source_root or repo_root / "dataset").resolve()
    output = Path(output or repo_root / V2_STANDARD_DIR).resolve()
    split_map = dict(session_splits or DEFAULT_ROUND2_SESSION_SPLITS)

    if output.exists():
        if (output / "STANDARD.json").is_file():
            raise ValueError(f"Frozen Dataset v2 already exists: {output}. Refusing overwrite.")
        raise ValueError(f"Output directory already exists: {output}")

    # 1) Verify frozen v1 dataset intact
    v1_data, v1_fp, _ = load_v1_standard_dataset(v1_dir)
    v1_base_meta = {
        r["id"]: r for rows in v1_data["base_records"].values() for r in rows
    }
    v1_pixels = {r["pixel_sha256"]: r["source"] for r in v1_base_meta.values() if r.get("pixel_sha256")}

    # 2) Scan and validate all round-2 images + session groups
    r2_records = scan_round2_sources(source_root, round2_subdir=round2_subdir)
    for rec in r2_records:
        if rec["pixel_sha256"] in v1_pixels:
            raise ValueError(
                f"Round-2 image duplicates v1 image: {rec['source']} == {v1_pixels[rec['pixel_sha256']]}"
            )
        if rec["group"] not in split_map:
            raise ValueError(f"Session {rec['group']} missing from session_splits map")
        if split_map[rec["group"]] not in ("train", "val", "test_v2"):
            raise ValueError(f"Invalid target split for round-2 session {rec['group']}: {split_map[rec['group']]}")

    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".lotus-v2-", dir=output.parent))
    try:
        splits: dict[str, list[dict[str, Any]]] = {s: [] for s in V2_SPLITS}
        for split in V2_SPLITS:
            for folder in ("images", "labels"):
                (stage / folder / split / "real_multi").mkdir(parents=True, exist_ok=True)
                if split != "test_v2":
                    (stage / folder / split / "real_single").mkdir(parents=True, exist_ok=True)
                if split in ("train", "val"):
                    (stage / folder / split / "synthetic_multi").mkdir(parents=True, exist_ok=True)

        # 3) Copy v1 real images & optional v1 color-preserving synthetic PNGs byte-for-byte
        v1_split_remap = {"train": "train", "val": "val", "test": "test_v1"}
        for old_split, new_split in v1_split_remap.items():
            for old_row in v1_data["splits"][old_split]:
                if old_row["kind"] == "synthetic_multi" and not include_v1_synthetic:
                    continue
                img_src = v1_dir / old_row["image"]
                lbl_src = v1_dir / old_row["label"]
                img_rel = Path("images") / new_split / old_row["kind"] / img_src.name
                lbl_rel = Path("labels") / new_split / old_row["kind"] / lbl_src.name
                img_dst = stage / img_rel
                lbl_dst = stage / lbl_rel
                img_dst.parent.mkdir(parents=True, exist_ok=True)
                lbl_dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(img_src, img_dst)
                shutil.copy2(lbl_src, lbl_dst)

                base_info = v1_base_meta.get(old_row["id"], {})
                entry: dict[str, Any] = dict(
                    id=old_row["id"],
                    origin="v1_synth" if old_row["kind"] == "synthetic_multi" else "v1_real",
                    source=old_row.get("source", old_row["id"]),
                    group=f"v1_{base_info['group']}" if base_info.get("group") else "",
                    kind=old_row["kind"],
                    image=img_rel.as_posix(),
                    label=lbl_rel.as_posix(),
                    width=old_row["width"],
                    height=old_row["height"],
                    boxes=old_row["boxes"],
                    classes=old_row["classes"],
                    source_ids=old_row["source_ids"],
                    image_sha256=old_row["image_sha256"],
                    label_sha256=old_row["label_sha256"],
                )
                if base_info.get("pixel_sha256"):
                    entry["pixel_sha256"] = base_info["pixel_sha256"]
                if "provenance" in old_row:
                    entry["provenance"] = old_row["provenance"]
                splits[new_split].append(entry)

        # 4) Preprocess and add 264 round-2 real multi-seed images at 2048x2048 color-preserving
        tasks = [
            (rec, split_map[rec["group"]], source_root, stage, size)
            for rec in r2_records
        ]
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            for idx, row in enumerate(pool.map(_process_round2_item, tasks), 1):
                splits[split_map[row["group"]]].append(row)
                if idx % 40 == 0 or idx == len(tasks):
                    print(f"Preprocessed round-2 multi-seed: {idx}/{len(tasks)}", flush=True)

        for split in V2_SPLITS:
            splits[split].sort(key=lambda r: (r["kind"], r["origin"], r["source"]))

        counts: dict[str, int] = {}
        for split in V2_SPLITS:
            rows = splits[split]
            counts[f"{split}_total"] = len(rows)
            counts[f"{split}_real"] = sum(r["kind"].startswith("real_") for r in rows)
            counts[f"{split}_real_single"] = sum(r["kind"] == "real_single" for r in rows)
            counts[f"{split}_real_multi"] = sum(r["kind"] == "real_multi" for r in rows)
            counts[f"{split}_synth"] = sum(r["kind"] == "synthetic_multi" for r in rows)
            counts[f"{split}_boxes"] = sum(len(r["boxes"]) for r in rows)
        counts["total_images"] = sum(len(splits[s]) for s in V2_SPLITS)
        counts["total_boxes"] = sum(len(r["boxes"]) for s in V2_SPLITS for r in splits[s])

        data: dict[str, Any] = dict(
            policy=V2_POLICY,
            names=NAMES,
            size=size,
            photometry_policy="source_color_identity_v1",
            preprocess_policy=PREPROCESS_POLICY,
            v1_source_dir=v1_dir.name,
            v1_source_fingerprint=v1_fp,
            include_v1_synthetic=include_v1_synthetic,
            round2_source=round2_subdir,
            round2_session_splits=split_map,
            counts=counts,
            splits=splits,
        )
        data["dataset_fingerprint"] = signature(data)

        (stage / "complete_manifest.json").write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (stage / "STANDARD.json").write_text(
            json.dumps(
                {
                    "version": "v2",
                    "fingerprint": data["dataset_fingerprint"],
                    "v1_fingerprint": v1_fp,
                    "images": counts["total_images"],
                    "boxes": counts["total_boxes"],
                    "frozen": True,
                    "policy": "Read/audit only; never overwrite frozen v1 or v2 standard exports.",
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        write_v2_configs(stage, final_path=output)
        write_v2_statistics(stage, data)

        # Full integrity audit before committing staging directory
        audit_v2_dataset(stage)
        stage.rename(output)
        print(f"Dataset v2 verified and frozen at: {output}", flush=True)
        print(f"Fingerprint: {data['dataset_fingerprint']}", flush=True)
        return data
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise


def _save_v2_cache(output: Path, archive: Path, replace: bool = False) -> None:
    if archive.exists() and not replace:
        return
    archive.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix="." + archive.name + ".", suffix=".partial", dir=archive.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with tarfile.open(tmp_path, "w:") as handle:
            for path in sorted(output.rglob("*")):
                if path.is_symlink():
                    raise ValueError("Refusing symlink in frozen dataset v2 cache")
                if path.is_file() and path.suffix != ".cache" and path.name != ".DS_Store":
                    handle.add(
                        path,
                        arcname=(Path(output.name) / path.relative_to(output)).as_posix(),
                        recursive=False,
                    )
        tmp_path.replace(archive)
    finally:
        tmp_path.unlink(missing_ok=True)


def _restore_v2_cache(archive: Path, output: Path, expected_fingerprint: str) -> dict[str, Any]:
    stage = Path(tempfile.mkdtemp(prefix=".lotus-v2-cache-", dir=output.parent))
    try:
        with tarfile.open(archive, "r:") as handle:
            seen: set[Path] = set()
            for member in handle:
                rel = Path(member.name)
                if rel.is_absolute() or ".." in rel.parts or not rel.parts or rel.parts[0] != output.name:
                    raise ValueError("Unsafe or unrelated dataset v2 archive path")
                if member.isdir():
                    continue
                if not member.isfile() or len(rel.parts) < 2:
                    raise ValueError("Dataset v2 cache may contain only regular files")
                target = stage / Path(*rel.parts[1:])
                if target in seen:
                    raise ValueError("Repeated file in dataset v2 archive")
                seen.add(target)
                target.parent.mkdir(parents=True, exist_ok=True)
                with handle.extractfile(member) as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
        data, fp = audit_v2_dataset(stage)
        if fp != expected_fingerprint:
            raise ValueError("Drive cache v2 fingerprint mismatch")
        write_v2_configs(stage, final_path=output)
        write_v2_statistics(stage, data)
        if output.exists():
            shutil.rmtree(output)
        stage.rename(output)
        return data
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise


def _download_v2_dataset(
    output: Path,
    expected_fingerprint: str,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    import urllib3

    git_root = Path(repo_root or Path(__file__).resolve().parents[1]).resolve()
    commit = subprocess.check_output(["git", "-C", str(git_root), "rev-parse", "HEAD"], text=True).strip()
    url = f"https://raw.githubusercontent.com/nmtrucworking/Nelumbo-nucifera/{commit}/{output.name}"
    http = urllib3.PoolManager(retries=urllib3.Retry(total=3, backoff_factor=0.3))
    resp = http.request("GET", f"{url}/complete_manifest.json", timeout=30.0)
    if resp.status != 200:
        raise FileNotFoundError(
            "Dataset v2 not found locally or in checked-out commit. Push or upload tar cache to Drive first."
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".lotus-v2-dl-", dir=output.parent))
    try:
        (stage / "complete_manifest.json").write_bytes(resp.data)
        data = json.loads(resp.data)
        if data.get("dataset_fingerprint") != expected_fingerprint:
            raise ValueError("Repo Dataset v2 fingerprint differs from expected fingerprint")
        tasks = []
        for split in V2_SPLITS:
            for row in data["splits"][split]:
                for field in ("image", "label"):
                    rel = Path(row[field])
                    if rel.is_absolute() or ".." in rel.parts:
                        raise ValueError("Unsafe path in Dataset v2 manifest")
                    (stage / rel).parent.mkdir(parents=True, exist_ok=True)
                (stage / row["label"]).write_text(yolo_text(row), encoding="utf-8")
                tasks.append((row["image"], row["image_sha256"]))

        def fetch(item: tuple[str, str]) -> None:
            rel_str, exp_sha = item
            local = output / rel_str
            if local.is_file() and not local.is_symlink() and digest(local) == exp_sha:
                shutil.copy2(local, stage / rel_str)
                return
            r = http.request("GET", f"{url}/{rel_str}", timeout=60.0)
            if r.status != 200:
                raise OSError(f"Download failed: {rel_str}")
            (stage / rel_str).write_bytes(r.data)
            if digest(stage / rel_str) != exp_sha:
                raise ValueError(f"Downloaded hash mismatch: {rel_str}")

        with ThreadPoolExecutor(max_workers=8) as pool:
            for count, _ in enumerate(pool.map(fetch, tasks), 1):
                if count % 100 == 0 or count == len(tasks):
                    print(f"Downloading frozen Dataset v2: {count}/{len(tasks)} images", flush=True)

        (stage / "STANDARD.json").write_text(
            json.dumps(
                {
                    "version": "v2",
                    "fingerprint": data["dataset_fingerprint"],
                    "v1_fingerprint": data["v1_source_fingerprint"],
                    "images": data["counts"]["total_images"],
                    "boxes": data["counts"]["total_boxes"],
                    "frozen": True,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        write_v2_configs(stage, final_path=output)
        write_v2_statistics(stage, data)
        audit_v2_dataset(stage)
        if output.exists():
            shutil.rmtree(output)
        stage.rename(output)
        return data
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise


def ensure_v2_dataset(
    output: Path | None = None,
    drive_cache_dir: Path | None = None,
    expected_fingerprint: str | None = None,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Colab/local loader: verified local -> Drive tar cache -> repo commit download."""
    git_root = Path(repo_root or Path(__file__).resolve().parents[1]).resolve()
    output = Path(output or git_root / V2_STANDARD_DIR).resolve()
    if expected_fingerprint is None:
        stamp_file = output / "STANDARD.json"
        if stamp_file.is_file():
            expected_fingerprint = json.loads(stamp_file.read_text(encoding="utf-8"))["fingerprint"]
        else:
            registry = git_root / "dataset_registry.json"
            if registry.is_file():
                reg = json.loads(registry.read_text(encoding="utf-8"))
                for ds in reg.get("datasets", []):
                    if ds.get("path") == V2_STANDARD_DIR and ds.get("fingerprint"):
                        expected_fingerprint = ds["fingerprint"]
                        break
    if not expected_fingerprint:
        raise ValueError("expected_fingerprint is required when STANDARD.json / registry lacks v2 fingerprint")

    archive = None
    invalid_cache = False
    if drive_cache_dir is not None:
        cache = Path(drive_cache_dir).resolve()
        if cache == output or cache.is_relative_to(output):
            raise ValueError("Drive cache must be outside the v2 export")
        archive = cache / f"{output.name}_{expected_fingerprint[:16]}.tar"

    data = None
    if output.exists():
        try:
            data, fp = audit_v2_dataset(output)
            if fp != expected_fingerprint:
                raise ValueError("Local Dataset v2 fingerprint differs from expected standard")
            write_v2_configs(output)
            if not (output / "statistics.csv").is_file():
                write_v2_statistics(output, data)
            print("Verified frozen Dataset v2 on local runtime disk.", flush=True)
        except Exception as exc:
            print(f"Incomplete/invalid local Dataset v2 ({exc}); restoring exact standard.", flush=True)
            data = None

    if data is None:
        if archive is not None and archive.is_file():
            print(f"Restoring fingerprint-matched Drive cache: {archive.name}", flush=True)
            try:
                data = _restore_v2_cache(archive, output, expected_fingerprint)
            except Exception as exc:
                print(f"Drive cache rejected ({exc}); downloading from repo commit.", flush=True)
                invalid_cache = True
        if data is None:
            data = _download_v2_dataset(output, expected_fingerprint, repo_root=git_root)

    if archive is not None and (not archive.exists() or invalid_cache):
        print(f"Saving verified Dataset v2 cache to Drive: {archive.name}", flush=True)
        try:
            _save_v2_cache(output, archive, replace=invalid_cache)
        except OSError as exc:
            print(f"Drive cache was not saved ({exc}). Local Dataset v2 remains ready.", flush=True)
        else:
            print("Drive Dataset v2 cache saved.", flush=True)
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="Build frozen Dataset v2 export")
    parser.add_argument(
        "--export-tar",
        type=Path,
        default=None,
        help="Export verified Dataset v2 as a single tar cache file for Colab/Drive",
    )
    parser.add_argument("--v1-dir", type=Path, default=None)
    parser.add_argument("--source-root", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    if args.build:
        data = build_v2_dataset(
            v1_dir=args.v1_dir,
            source_root=args.source_root,
            output=args.output,
            workers=args.workers,
        )
        print(json.dumps(data["counts"], indent=2))
    else:
        data, fp = load_v2_dataset(args.output)
        print("Frozen Dataset v2 verified:", fp)
        print(json.dumps(data["counts"], indent=2))
        if args.export_tar is not None:
            target_dir = Path(args.output or Path(__file__).resolve().parents[1] / V2_STANDARD_DIR).resolve()
            out_tar = args.export_tar.resolve()
            if out_tar.is_dir():
                out_tar = out_tar / f"{target_dir.name}_{fp[:16]}.tar"
            _save_v2_cache(target_dir, out_tar, replace=True)
            print(f"Exported Colab/Drive tar cache: {out_tar} ({out_tar.stat().st_size / (1024*1024):.1f} MB)")


if __name__ == "__main__":
    main()
