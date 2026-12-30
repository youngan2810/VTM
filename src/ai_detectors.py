"""Frozen AI detectors (Faster R-CNN X101-FPN, YOLOv8x, RT-DETR) and COCO evaluation."""

from __future__ import annotations

import contextlib
import io
import json
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from src.yuv_metrics import iter_yuv_frames, yuv_frame_to_rgb


# Official mapping: contiguous COCO-80 index (0..79) -> COCO-91 category_id (1..90)
COCO80_TO_COCO91: List[int] = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
    11, 13, 14, 15, 16, 17, 18, 19, 20, 21,
    22, 23, 24, 25, 27, 28, 31, 32, 33, 34,
    35, 36, 37, 38, 39, 40, 41, 42, 43, 44,
    46, 47, 48, 49, 50, 51, 52, 53, 54, 55,
    56, 57, 58, 59, 60, 61, 62, 63, 64, 65,
    67, 70, 72, 73, 74, 75, 76, 77, 78, 79,
    80, 81, 82, 84, 85, 86, 87, 88, 89, 90,
]

COCO91_SET = set(COCO80_TO_COCO91)

COCO80_NAMES: List[str] = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]


def _default_coco_categories() -> List[Dict[str, Any]]:
    return [
        {"id": cid, "name": name, "supercategory": "object"}
        for cid, name in zip(COCO80_TO_COCO91, COCO80_NAMES)
    ]


def _build_coco_object(coco_dict: Dict[str, Any]) -> COCO:
    coco = COCO()
    coco.dataset = coco_dict
    with contextlib.redirect_stdout(io.StringIO()):
        coco.createIndex()
    return coco


def _extract_frame_index(stem: str) -> Optional[int]:
    """Extract numeric frame index from stems like `00000`, `frame_0001`, `BasketballDrive_0002`."""
    m = re.search(r"(\d+)$", stem)
    return int(m.group(1)) if m else None


def _detect_class_hint(path: Path) -> Optional[str]:
    """Detect HEVC/VVC CTC class letter (A..E) from parent directory names like `Class_B` or `ClassD`."""
    for part in path.parts:
        m = re.fullmatch(r"class[\s_-]*([a-e])", part.strip(), flags=re.IGNORECASE)
        if m:
            return m.group(1).upper()
    return None


def _score_candidate_path(candidate: Path, seq_meta: dict) -> int:
    """Score how closely a candidate file/folder matches `seq_meta` (handles nested Class_C/Class_D)."""
    seq_id = seq_meta["id"].lower()
    seq_name = seq_meta["name"].lower()
    seq_class = str(seq_meta.get("class", "")).upper()
    w, h = int(seq_meta["width"]), int(seq_meta["height"])
    res_tag = f"{w}x{h}"
    aliases = [a.lower() for a in seq_meta.get("aliases", [])]
    # Include base prefix before trailing class letter (e.g., RaceHorsesC -> racehorses)
    names_to_check = list(dict.fromkeys([seq_id, f"{seq_name}_{res_tag}", seq_name] + aliases))

    stem = (candidate.stem if candidate.is_file() else candidate.name).lower()
    full_low = str(candidate).lower()

    score = 0
    if stem == seq_id:
        score += 120
    elif stem in [f"{seq_name}_{res_tag}"] + aliases or stem == seq_name:
        score += 85
    elif seq_id in stem:
        score += 75
    elif any(a in stem for a in aliases if len(a) >= 4) or (len(seq_name) >= 4 and seq_name in stem):
        score += 55
    else:
        return -1

    if res_tag in full_low:
        score += 60

    cls_hint = _detect_class_hint(candidate)
    if cls_hint and seq_class:
        if cls_hint == seq_class:
            score += 50
        else:
            score -= 150

    # Extra disambiguation for RaceHorsesLow (Class D) vs RaceHorses (Class C)
    if "low" in stem and seq_class == "D":
        score += 35
    elif "low" in stem and seq_class == "C":
        score -= 100

    return score


def find_annotation_source(
    ann_dir: str | Path,
    seq_meta: dict,
    ann_format: str = "auto",
) -> Tuple[str, Path]:
    """Locate ground-truth annotations recursively (supports flat or Class_A..E nested SFU folders)."""
    root = Path(ann_dir)
    seq_id = seq_meta["id"]
    if not root.is_dir():
        raise FileNotFoundError(f"Annotation directory does not exist: {root}")

    if ann_format in ("auto", "coco_json"):
        best_json: Tuple[int, Optional[Path]] = (-1, None)
        merged_fallback: Optional[Path] = None
        for p in sorted(root.rglob("*.json")):
            if p.name.lower() in ("instances.json", "sfu_hw_objects_v1.json", "annotations.json"):
                merged_fallback = merged_fallback or p
                continue
            sc = _score_candidate_path(p, seq_meta)
            if sc > best_json[0]:
                best_json = (sc, p)
        if best_json[1] is not None and best_json[0] >= 50:
            return "coco_json", best_json[1]
        if merged_fallback is not None:
            return "coco_json_merged", merged_fallback

    if ann_format in ("auto", "yolo_txt"):
        # Discover all directories containing at least one label .txt file (supports Class_A..E nesting)
        txt_dirs: Dict[Path, bool] = {}
        for txt_file in root.rglob("*.txt"):
            if txt_file.name.lower() in ("classes.txt", "readme.txt"):
                continue
            txt_dirs[txt_file.parent] = True

        best_dir: Tuple[int, Optional[Path]] = (-1, None)
        for d in sorted(txt_dirs.keys()):
            sc = _score_candidate_path(d, seq_meta)
            if sc > best_dir[0]:
                best_dir = (sc, d)
        if best_dir[1] is not None and best_dir[0] >= 50:
            return "yolo_txt", best_dir[1]

    raise FileNotFoundError(
        f"Annotation not found for sequence '{seq_id}' inside '{root}' (format='{ann_format}'). "
        f"Place either '<seq_id>.json' (COCO JSON) or '<Class_X>/<seq_name>/*.txt' (SFU YOLO labels)."
    )


def _load_from_coco_json(
    json_path: Path,
    seq_meta: dict,
    num_frames: int,
    merged: bool = False,
) -> COCO:
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    width, height = int(seq_meta["width"]), int(seq_meta["height"])
    seq_id = seq_meta["id"].lower()
    seq_name = seq_meta["name"].lower()

    images_in = raw.get("images", [])
    anns_in = raw.get("annotations", [])
    cats_in = raw.get("categories") or _default_coco_categories()

    # Map original image_id -> frame_idx (0-based)
    img_id_to_frame: Dict[int, int] = {}
    if merged:
        matched_imgs = []
        for img in images_in:
            fname = str(img.get("file_name", "")).lower()
            s_field = str(img.get("sequence", "")).lower()
            if seq_id in fname or seq_id == s_field or (seq_name in fname and f"{width}x{height}" in fname):
                matched_imgs.append(img)
        images_in = matched_imgs

    # Assign frame index cleanly (prefer explicit frame_idx / trailing digits / sorted order)
    parsed_entries = []
    for idx, img in enumerate(images_in):
        if "frame_id" in img:
            fidx = int(img["frame_id"])
        elif "frame_idx" in img:
            fidx = int(img["frame_idx"])
        else:
            stem = Path(str(img.get("file_name", f"{idx}"))).stem
            extracted = _extract_frame_index(stem)
            fidx = extracted if extracted is not None else idx
        parsed_entries.append((fidx, img))

    parsed_entries.sort(key=lambda x: x[0])
    # Normalize 1-based frame numbering if needed (also handles sparse annotated sequences)
    if parsed_entries and parsed_entries[0][0] == 1 and 0 not in {f for f, _ in parsed_entries}:
        parsed_entries = [(f - 1, img) for f, img in parsed_entries]

    for fidx, img in parsed_entries:
        if 0 <= fidx < num_frames:
            img_id_to_frame[int(img["id"])] = fidx

    # Ensure every frame 0..num_frames-1 exists in COCO images
    images_out = [
        {"id": fidx, "width": width, "height": height, "file_name": f"{fidx:06d}.png"}
        for fidx in range(num_frames)
    ]

    # Auto-normalize COCO-80 (0..79) category IDs to standard COCO-91 (1..90) if detected
    name_to_coco91 = {name.lower(): cid for cid, name in zip(COCO80_TO_COCO91, COCO80_NAMES)}
    in_cat_ids = {int(c["id"]) for c in cats_in if "id" in c}
    has_zero_based = 0 in in_cat_ids
    cat_id_remap: Dict[int, int] = {}
    for c in cats_in:
        if "id" not in c:
            continue
        cid = int(c["id"])
        cname = str(c.get("name", "")).strip().lower()
        if cname in name_to_coco91:
            cat_id_remap[cid] = name_to_coco91[cname]
        elif has_zero_based and 0 <= cid < len(COCO80_TO_COCO91):
            cat_id_remap[cid] = COCO80_TO_COCO91[cid]
        else:
            cat_id_remap[cid] = cid

    anns_out = []
    next_ann_id = 1
    for ann in anns_in:
        orig_img_id = int(ann["image_id"])
        if orig_img_id not in img_id_to_frame:
            continue
        orig_cid = int(ann["category_id"])
        norm_cid = cat_id_remap.get(orig_cid, COCO80_TO_COCO91[orig_cid] if (has_zero_based and 0 <= orig_cid < len(COCO80_TO_COCO91)) else orig_cid)
        x, y, bw, bh = [float(v) for v in ann["bbox"]]
        area = float(ann.get("area", max(0.0, bw) * max(0.0, bh)))
        anns_out.append({
            "id": next_ann_id,
            "image_id": img_id_to_frame[orig_img_id],
            "category_id": norm_cid,
            "bbox": [x, y, bw, bh],
            "area": area,
            "iscrowd": int(ann.get("iscrowd", 0)),
        })
        next_ann_id += 1

    return _build_coco_object({
        "info": {"description": f"SFU-HW-Objects-v1 ({seq_meta['id']})"},
        "images": images_out,
        "annotations": anns_out,
        "categories": _default_coco_categories() if has_zero_based else cats_in,
    })


def _load_from_yolo_dir(label_dir: Path, seq_meta: dict, num_frames: int) -> COCO:
    width, height = int(seq_meta["width"]), int(seq_meta["height"])
    txt_files = sorted(label_dir.glob("*.txt"))
    indexed: List[Tuple[int, Path]] = []
    for i, p in enumerate(txt_files):
        if p.name.lower() in ("classes.txt", "readme.txt"):
            continue
        fidx = _extract_frame_index(p.stem)
        indexed.append((fidx if fidx is not None else i, p))

    indexed.sort(key=lambda x: x[0])
    if indexed and indexed[0][0] == 1 and 0 not in {f for f, _ in indexed}:
        indexed = [(f - 1, p) for f, p in indexed]

    file_by_frame: Dict[int, Path] = {f: p for f, p in indexed if 0 <= f < num_frames}

    images_out = [
        {"id": fidx, "width": width, "height": height, "file_name": f"{fidx:06d}.png"}
        for fidx in range(num_frames)
    ]
    anns_out = []
    next_ann_id = 1
    for fidx in range(num_frames):
        p = file_by_frame.get(fidx)
        if p is None:
            continue
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls_idx = int(float(parts[0]))
            # Support both standard 5-col YOLO (`cls cx cy w h`) and 6-col SFU (`cls obj_id cx cy w h`)
            if len(parts) >= 6 and re.fullmatch(r"-?\d+", parts[1]):
                cand_box = [float(v) for v in parts[2:6]]
                if all(0.0 <= v <= 1.0001 for v in cand_box):
                    cx, cy, bw, bh = cand_box
                else:
                    cx, cy, bw, bh = [float(v) for v in parts[1:5]]
            else:
                cx, cy, bw, bh = [float(v) for v in parts[1:5]]
            if not (0 <= cls_idx < len(COCO80_TO_COCO91)):
                continue
            abs_w = bw * width
            abs_h = bh * height
            x = (cx - bw / 2.0) * width
            y = (cy - bh / 2.0) * height
            anns_out.append({
                "id": next_ann_id,
                "image_id": fidx,
                "category_id": COCO80_TO_COCO91[cls_idx],
                "bbox": [x, y, abs_w, abs_h],
                "area": max(0.0, abs_w * abs_h),
                "iscrowd": 0,
            })
            next_ann_id += 1

    return _build_coco_object({
        "info": {"description": f"SFU-HW-Objects-v1 YOLO ({seq_meta['id']})"},
        "images": images_out,
        "annotations": anns_out,
        "categories": _default_coco_categories(),
    })


def load_sfu_annotations(
    ann_dir: str | Path,
    seq_meta: dict,
    num_frames: int,
    ann_format: str = "auto",
) -> COCO:
    """Load SFU-HW-Objects-v1 ground truth (COCO JSON or YOLO .txt) as an in-memory COCO object."""
    kind, path = find_annotation_source(ann_dir, seq_meta, ann_format=ann_format)
    if kind == "coco_json":
        return _load_from_coco_json(path, seq_meta, num_frames, merged=False)
    if kind == "coco_json_merged":
        return _load_from_coco_json(path, seq_meta, num_frames, merged=True)
    if kind == "yolo_txt":
        return _load_from_yolo_dir(path, seq_meta, num_frames)
    raise ValueError(f"Unsupported annotation kind: {kind}")


def evaluate_coco_detections(
    coco_gt: COCO,
    predictions: Sequence[Dict[str, Any]],
) -> Dict[str, float]:
    """Compute COCO mAP@0.5:0.95 and AP_S (area < 32^2) using pycocotools.

    Returns NaN for AP_S when the sequence has no small ground-truth objects (e.g., Class E)
    so macro averages of AP_S / ΔAP_S are never biased downward by 0.0 placeholders.
    """
    gt_anns = coco_gt.dataset.get("annotations", [])
    if len(gt_anns) == 0:
        return {"mAP": float("nan"), "AP_S": float("nan")}
    if len(predictions) == 0:
        has_small = any(float(a.get("area", 0.0)) < 32.0 * 32.0 for a in gt_anns)
        return {"mAP": 0.0, "AP_S": 0.0 if has_small else float("nan")}

    with contextlib.redirect_stdout(io.StringIO()):
        coco_dt = coco_gt.loadRes(list(predictions))
        evaluator = COCOeval(coco_gt, coco_dt, iouType="bbox")
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()

    mAP = float(evaluator.stats[0]) if evaluator.stats[0] >= 0 else float("nan")
    ap_s = float(evaluator.stats[3]) if evaluator.stats[3] >= 0 else float("nan")
    return {"mAP": mAP, "AP_S": ap_s}


def _parse_cuda_index(device: str) -> Optional[int]:
    if not device or not device.startswith("cuda"):
        return None
    if ":" in device:
        try:
            return int(device.split(":", 1)[1])
        except ValueError:
            return 0
    return 0


def _autocast_ctx(device: str, enabled: bool):
    if not enabled or not device.startswith("cuda"):
        return contextlib.nullcontext()
    import torch

    if not torch.cuda.is_available():
        return contextlib.nullcontext()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast("cuda", dtype=torch.float16)
    return torch.cuda.amp.autocast(dtype=torch.float16)


def decode_yuv_to_rgb_frames(
    rec_yuv_path: str | Path,
    width: int,
    height: int,
    num_frames: int,
    chroma_format: int,
    bit_depth: int,
    bt709_min_height: int = 720,
) -> List[np.ndarray]:
    """Decode reconstructed YUV frames to uint8 RGB once for reuse across multiple detectors."""
    frames: List[np.ndarray] = []
    for y, u, v in iter_yuv_frames(
        rec_yuv_path, width, height, num_frames, chroma_format=chroma_format, bit_depth=bit_depth
    ):
        frames.append(
            yuv_frame_to_rgb(
                y, u, v, chroma_format=chroma_format, bit_depth=bit_depth, bt709_min_height=bt709_min_height
            )
        )
    return frames


class BaseFrozenDetector(ABC):
    """Abstract base class for strictly frozen object detection models."""

    def __init__(
        self,
        display_name: str,
        device: str = "cuda",
        batch_size: int = 1,
        use_fp16: bool = True,
    ) -> None:
        self.display_name = display_name
        self.device = device
        self.batch_size = max(1, int(batch_size))
        self.use_fp16 = bool(use_fp16)

    @abstractmethod
    def predict_frame(self, rgb_uint8: np.ndarray, image_id: int) -> List[Dict[str, Any]]:
        """Run inference on one uint8 RGB image (H, W, 3) and return COCO detection dicts."""

    def predict_batch(
        self,
        rgb_frames: Sequence[np.ndarray],
        image_ids: Sequence[int],
    ) -> List[Dict[str, Any]]:
        """Run inference on a batch of uint8 RGB frames and return COCO detection dicts."""
        dets: List[Dict[str, Any]] = []
        for rgb, img_id in zip(rgb_frames, image_ids):
            dets.extend(self.predict_frame(rgb, image_id=int(img_id)))
        return dets

    def evaluate_rgb_frames(
        self,
        rgb_frames: Sequence[np.ndarray],
        coco_gt: COCO,
    ) -> Dict[str, float]:
        """Run batched frozen inference on pre-decoded uint8 RGB frames and return COCO mAP/AP_S."""
        preds: List[Dict[str, Any]] = []
        bs = max(1, self.batch_size)
        n = len(rgb_frames)
        for start in range(0, n, bs):
            chunk = rgb_frames[start : start + bs]
            ids = list(range(start, start + len(chunk)))
            preds.extend(self.predict_batch(chunk, image_ids=ids))
        return evaluate_coco_detections(coco_gt, preds)

    def evaluate_yuv_video(
        self,
        rec_yuv_path: str | Path,
        width: int,
        height: int,
        num_frames: int,
        chroma_format: int,
        bit_depth: int,
        coco_gt: COCO,
        bt709_min_height: int = 720,
    ) -> Dict[str, float]:
        """Stream frames from reconstructed YUV in batches, run frozen inference, and return COCO mAP/AP_S."""
        preds: List[Dict[str, Any]] = []
        bs = max(1, self.batch_size)
        buf_frames: List[np.ndarray] = []
        buf_ids: List[int] = []
        for fidx, (y, u, v) in enumerate(
            iter_yuv_frames(rec_yuv_path, width, height, num_frames, chroma_format=chroma_format, bit_depth=bit_depth)
        ):
            rgb = yuv_frame_to_rgb(y, u, v, chroma_format=chroma_format, bit_depth=bit_depth, bt709_min_height=bt709_min_height)
            buf_frames.append(rgb)
            buf_ids.append(fidx)
            if len(buf_frames) >= bs:
                preds.extend(self.predict_batch(buf_frames, image_ids=buf_ids))
                buf_frames.clear()
                buf_ids.clear()
        if buf_frames:
            preds.extend(self.predict_batch(buf_frames, image_ids=buf_ids))
        return evaluate_coco_detections(coco_gt, preds)


class FasterRCNNX101Detector(BaseFrozenDetector):
    """MPEG-VCM reference anchor detector: Detectron2 Faster R-CNN ResNeXt-101-32x8d FPN."""

    def __init__(
        self,
        display_name: str,
        config_name: str = "COCO-Detection/faster_rcnn_X_101_32x8d_FPN_3x.yaml",
        score_thresh: float = 0.05,
        device: str = "cuda",
        batch_size: int = 4,
        use_fp16: bool = True,
    ) -> None:
        super().__init__(display_name=display_name, device=device, batch_size=batch_size, use_fp16=use_fp16)
        import torch

        try:
            from detectron2 import model_zoo
            from detectron2.config import get_cfg
            from detectron2.engine import DefaultPredictor
        except ImportError as exc:
            raise ImportError(
                "Detectron2 is required for Faster R-CNN ResNeXt-101 FPN (MPEG-VCM anchor).\n"
                "Install on Windows (with Visual Studio C++ Build Tools + matching PyTorch CUDA):\n"
                '  pip install --no-build-isolation "git+https://github.com/facebookresearch/detectron2.git"\n'
                "Or on Ubuntu Linux:\n"
                '  pip install --no-build-isolation "git+https://github.com/facebookresearch/detectron2.git"'
            ) from exc

        dev_idx = _parse_cuda_index(device)
        if dev_idx is not None and torch.cuda.is_available():
            torch.cuda.set_device(dev_idx)

        cfg = get_cfg()
        cfg.merge_from_file(model_zoo.get_config_file(config_name))
        cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url(config_name)
        cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = float(score_thresh)
        cfg.MODEL.DEVICE = device
        self.predictor = DefaultPredictor(cfg)
        self.predictor.model.eval()
        for p in self.predictor.model.parameters():
            p.requires_grad_(False)
        self._torch = torch
        self._fp16_warned = False

    def predict_batch(
        self,
        rgb_frames: Sequence[np.ndarray],
        image_ids: Sequence[int],
    ) -> List[Dict[str, Any]]:
        if not rgb_frames:
            return []
        torch = self._torch
        batched_inputs = []
        for rgb in rgb_frames:
            bgr = rgb[:, :, ::-1].copy()
            h, w = bgr.shape[:2]
            img = self.predictor.aug.get_transform(bgr).apply_image(bgr)
            tensor = torch.as_tensor(np.ascontiguousarray(img.astype("float32").transpose(2, 0, 1)))
            batched_inputs.append({"image": tensor, "height": h, "width": w})

        try:
            with torch.no_grad(), _autocast_ctx(self.device, self.use_fp16):
                raw_outputs = self.predictor.model(batched_inputs)
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and len(rgb_frames) > 1:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                mid = max(1, len(rgb_frames) // 2)
                self.batch_size = min(self.batch_size, mid)
                print(f"[WARN] {self.display_name} CUDA OOM at batch={len(rgb_frames)}; splitting batch -> {self.batch_size}.")
                return (
                    self.predict_batch(rgb_frames[:mid], image_ids[:mid])
                    + self.predict_batch(rgb_frames[mid:], image_ids[mid:])
                )
            if not self.use_fp16:
                raise
            if not self._fp16_warned:
                print(f"[WARN] {self.display_name} FP16 failed ({exc}); falling back to FP32.")
                self._fp16_warned = True
            self.use_fp16 = False
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            with torch.no_grad():
                raw_outputs = self.predictor.model(batched_inputs)

        dets: List[Dict[str, Any]] = []
        for img_id, out in zip(image_ids, raw_outputs):
            instances = out["instances"].to("cpu")
            if len(instances) == 0:
                continue
            boxes = instances.pred_boxes.tensor.float().numpy()
            scores = instances.scores.float().numpy()
            classes = instances.pred_classes.numpy()
            for (x1, y1, x2, y2), score, cls_idx in zip(boxes, scores, classes):
                idx = int(cls_idx)
                if not (0 <= idx < len(COCO80_TO_COCO91)):
                    continue
                dets.append({
                    "image_id": int(img_id),
                    "category_id": COCO80_TO_COCO91[idx],
                    "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                    "score": float(score),
                })
        return dets

    def predict_frame(self, rgb_uint8: np.ndarray, image_id: int) -> List[Dict[str, Any]]:
        return self.predict_batch([rgb_uint8], [image_id])


class UltralyticsFrozenDetector(BaseFrozenDetector):
    """Frozen Ultralytics detector supporting both YOLOv8x and RT-DETR."""

    def __init__(
        self,
        display_name: str,
        backend: str,
        weights: str,
        conf: float = 0.001,
        iou: Optional[float] = 0.65,
        imgsz: int = 1280,
        device: str = "cuda",
        batch_size: int = 8,
        use_fp16: bool = True,
    ) -> None:
        super().__init__(display_name=display_name, device=device, batch_size=batch_size, use_fp16=use_fp16)
        import torch
        from ultralytics import RTDETR, YOLO

        dev_idx = _parse_cuda_index(device)
        if dev_idx is not None and torch.cuda.is_available():
            torch.cuda.set_device(dev_idx)
            self._ultralytics_device: Any = dev_idx
        elif device.startswith("cuda") and torch.cuda.is_available():
            self._ultralytics_device = 0
        else:
            self._ultralytics_device = "cpu"

        self.conf = float(conf)
        self.iou = iou
        self.imgsz = int(imgsz)
        self.backend = backend
        if backend == "ultralytics_yolo":
            self.model = YOLO(weights)
        elif backend == "ultralytics_rtdetr":
            self.model = RTDETR(weights)
        else:
            raise ValueError(f"Unsupported Ultralytics backend: {backend}")

        if hasattr(self.model, "model") and self.model.model is not None:
            self.model.model.eval()
            for p in self.model.model.parameters():
                p.requires_grad_(False)
        self._torch = torch
        self._fp16_warned = False

    def predict_batch(
        self,
        rgb_frames: Sequence[np.ndarray],
        image_ids: Sequence[int],
    ) -> List[Dict[str, Any]]:
        if not rgb_frames:
            return []
        bgr_list = [rgb[:, :, ::-1].copy() for rgb in rgb_frames]
        use_half = bool(self.use_fp16 and self.device.startswith("cuda") and self._torch.cuda.is_available())
        kwargs: Dict[str, Any] = {
            "source": bgr_list,
            "conf": self.conf,
            "imgsz": self.imgsz,
            "device": self._ultralytics_device,
            "half": use_half,
            "batch": len(bgr_list),
            "verbose": False,
        }
        if self.iou is not None and self.backend == "ultralytics_yolo":
            kwargs["iou"] = float(self.iou)

        try:
            with self._torch.no_grad():
                results = self.model.predict(**kwargs)
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and len(rgb_frames) > 1:
                if self._torch.cuda.is_available():
                    self._torch.cuda.empty_cache()
                mid = max(1, len(rgb_frames) // 2)
                self.batch_size = min(self.batch_size, mid)
                print(f"[WARN] {self.display_name} CUDA OOM at batch={len(rgb_frames)}; splitting batch -> {self.batch_size}.")
                return (
                    self.predict_batch(rgb_frames[:mid], image_ids[:mid])
                    + self.predict_batch(rgb_frames[mid:], image_ids[mid:])
                )
            if not use_half:
                raise
            if not self._fp16_warned:
                print(f"[WARN] {self.display_name} FP16 failed ({exc}); falling back to FP32.")
                self._fp16_warned = True
            self.use_fp16 = False
            kwargs["half"] = False
            if self._torch.cuda.is_available():
                self._torch.cuda.empty_cache()
            with self._torch.no_grad():
                results = self.model.predict(**kwargs)

        dets: List[Dict[str, Any]] = []
        if not results:
            return dets
        for img_id, res in zip(image_ids, results):
            if res.boxes is None or len(res.boxes) == 0:
                continue
            boxes = res.boxes
            xyxy = boxes.xyxy.detach().cpu().float().numpy()
            confs = boxes.conf.detach().cpu().float().numpy()
            clss = boxes.cls.detach().cpu().numpy().astype(int)
            for (x1, y1, x2, y2), score, cls_idx in zip(xyxy, confs, clss):
                if not (0 <= cls_idx < len(COCO80_TO_COCO91)):
                    continue
                dets.append({
                    "image_id": int(img_id),
                    "category_id": COCO80_TO_COCO91[cls_idx],
                    "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                    "score": float(score),
                })
        return dets

    def predict_frame(self, rgb_uint8: np.ndarray, image_id: int) -> List[Dict[str, Any]]:
        return self.predict_batch([rgb_uint8], [image_id])


class TorchvisionFasterRCNNDetector(BaseFrozenDetector):
    """Frozen Torchvision Faster R-CNN FPN detector (outputs COCO-91 category IDs directly)."""

    def __init__(
        self,
        display_name: str,
        score_thresh: float = 0.05,
        device: str = "cuda",
        batch_size: int = 4,
        use_fp16: bool = True,
    ) -> None:
        super().__init__(display_name=display_name, device=device, batch_size=batch_size, use_fp16=use_fp16)
        import torch
        from torchvision.models.detection import (
            FasterRCNN_ResNet50_FPN_V2_Weights,
            fasterrcnn_resnet50_fpn_v2,
        )

        dev_idx = _parse_cuda_index(device)
        if dev_idx is not None and torch.cuda.is_available():
            torch.cuda.set_device(dev_idx)

        self.score_thresh = float(score_thresh)
        weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
        self.model = fasterrcnn_resnet50_fpn_v2(weights=weights, box_score_thresh=self.score_thresh)
        self.model.to(device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self._torch = torch
        self._fp16_warned = False

    def predict_batch(
        self,
        rgb_frames: Sequence[np.ndarray],
        image_ids: Sequence[int],
    ) -> List[Dict[str, Any]]:
        if not rgb_frames:
            return []
        torch = self._torch
        tensors = [
            torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0).to(self.device)
            for rgb in rgb_frames
        ]
        try:
            with torch.no_grad(), _autocast_ctx(self.device, self.use_fp16):
                outputs = self.model(tensors)
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and len(rgb_frames) > 1:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                mid = max(1, len(rgb_frames) // 2)
                self.batch_size = min(self.batch_size, mid)
                print(f"[WARN] {self.display_name} CUDA OOM at batch={len(rgb_frames)}; splitting batch -> {self.batch_size}.")
                return (
                    self.predict_batch(rgb_frames[:mid], image_ids[:mid])
                    + self.predict_batch(rgb_frames[mid:], image_ids[mid:])
                )
            if not self.use_fp16:
                raise
            if not self._fp16_warned:
                print(f"[WARN] {self.display_name} FP16 failed ({exc}); falling back to FP32.")
                self._fp16_warned = True
            self.use_fp16 = False
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            with torch.no_grad():
                outputs = self.model(tensors)

        dets: List[Dict[str, Any]] = []
        for img_id, out in zip(image_ids, outputs):
            boxes = out["boxes"].detach().cpu().float().numpy()
            scores = out["scores"].detach().cpu().float().numpy()
            labels = out["labels"].detach().cpu().numpy().astype(int)
            for (x1, y1, x2, y2), score, cid in zip(boxes, scores, labels):
                if int(cid) not in COCO91_SET or float(score) < self.score_thresh:
                    continue
                # Torchvision COCO labels are already COCO-91 (1..90)
                dets.append({
                    "image_id": int(img_id),
                    "category_id": int(cid),
                    "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                    "score": float(score),
                })
        return dets

    def predict_frame(self, rgb_uint8: np.ndarray, image_id: int) -> List[Dict[str, Any]]:
        return self.predict_batch([rgb_uint8], [image_id])


def create_detector(model_key: str, model_cfg: dict, device: str = "cuda") -> BaseFrozenDetector:
    """Instantiate one frozen detector from config.yaml."""
    backend = model_cfg["backend"]
    display_name = model_cfg["display_name"]
    use_fp16 = bool(model_cfg.get("use_fp16", True))
    if backend == "detectron2":
        return FasterRCNNX101Detector(
            display_name=display_name,
            config_name=model_cfg["config_name"],
            score_thresh=float(model_cfg.get("score_thresh", 0.05)),
            device=device,
            batch_size=int(model_cfg.get("batch_size", 4)),
            use_fp16=use_fp16,
        )
    if backend == "torchvision_fasterrcnn":
        return TorchvisionFasterRCNNDetector(
            display_name=display_name,
            score_thresh=float(model_cfg.get("score_thresh", 0.05)),
            device=device,
            batch_size=int(model_cfg.get("batch_size", 6)),
            use_fp16=use_fp16,
        )
    if backend in ("ultralytics_yolo", "ultralytics_rtdetr"):
        default_bs = 16 if backend == "ultralytics_rtdetr" else 8
        return UltralyticsFrozenDetector(
            display_name=display_name,
            backend=backend,
            weights=model_cfg["weights"],
            conf=float(model_cfg.get("conf", 0.001)),
            iou=model_cfg.get("iou"),
            imgsz=int(model_cfg.get("imgsz", 640)),
            device=device,
            batch_size=int(model_cfg.get("batch_size", default_bs)),
            use_fp16=use_fp16,
        )
    raise ValueError(f"Unknown detector backend '{backend}' for model '{model_key}'.")


def check_detector_backends(models_cfg: dict) -> Dict[str, Tuple[bool, str]]:
    """Check whether required Python packages for each enabled model are importable."""
    status: Dict[str, Tuple[bool, str]] = {}
    for key, cfg in models_cfg.items():
        if not cfg.get("enabled", True):
            continue
        backend = cfg.get("backend", "")
        if backend == "detectron2":
            try:
                import detectron2  # noqa: F401
                status[key] = (True, "detectron2 OK")
            except ImportError:
                status[key] = (False, "MISSING detectron2 (see requirements.txt for Windows install)")
        elif backend == "torchvision_fasterrcnn":
            try:
                import torchvision  # noqa: F401
                status[key] = (True, f"torchvision {torchvision.__version__} OK (Faster R-CNN ResNet50-FPN-v2)")
            except ImportError:
                status[key] = (False, "MISSING torchvision")
        elif backend in ("ultralytics_yolo", "ultralytics_rtdetr"):
            try:
                import ultralytics  # noqa: F401
                status[key] = (True, f"ultralytics OK ({cfg.get('weights')})")
            except ImportError:
                status[key] = (False, "MISSING ultralytics")
        else:
            status[key] = (False, f"Unknown backend: {backend}")
    return status
