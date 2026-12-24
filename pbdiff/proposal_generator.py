from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import cv2
import numpy as np

from .skeleton_utils import skeletonize_mask


def load_probability_map(path: str | Path) -> np.ndarray:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"无法读取 probability map: {path}")
    if path.suffix.lower() != ".npy":
        raise ValueError(f"probability map 必须为 .npy 浮点数组: {path}")
    prob = np.load(str(path))
    prob = np.asarray(prob, dtype=np.float32)
    if prob.ndim != 2:
        raise ValueError(f"probability map 维度错误，应为 HxW: {path}, got {prob.shape}")
    return np.clip(prob, 0.0, 1.0)


def save_probability_map(path: str | Path, prob_map: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() != ".npy":
        raise ValueError(f"probability map 输出必须为 .npy: {path}")
    prob = np.clip(np.asarray(prob_map, dtype=np.float32), 0.0, 1.0)
    np.save(str(path), prob)


def probability_to_uncertainty(prob_map: np.ndarray) -> np.ndarray:
    prob = np.clip(np.asarray(prob_map, dtype=np.float32), 0.0, 1.0)
    return 1.0 - np.abs(2.0 * prob - 1.0)


def make_skeleton_tube(mask: np.ndarray, radius: int) -> np.ndarray:
    mask_u8 = (np.asarray(mask, dtype=np.uint8) > 0).astype(np.uint8)
    skeleton = skeletonize_mask(mask_u8)
    radius = int(max(0, radius))
    if radius <= 0:
        return skeleton
    kernel_size = 2 * radius + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    return (cv2.dilate(skeleton, kernel) > 0).astype(np.uint8)


def detect_skeleton_endpoints(mask: np.ndarray) -> np.ndarray:
    skeleton = skeletonize_mask(mask)
    if skeleton.max() == 0:
        return np.zeros_like(skeleton, dtype=np.uint8)
    skeleton = (skeleton > 0).astype(np.uint8)
    kernel = np.array(
        [
            [1, 1, 1],
            [1, 10, 1],
            [1, 1, 1],
        ],
        dtype=np.int16,
    )
    response = cv2.filter2D(skeleton, ddepth=cv2.CV_16S, kernel=kernel, borderType=cv2.BORDER_CONSTANT)
    endpoints = np.logical_and(skeleton > 0, response == 11)
    return endpoints.astype(np.uint8)


def detect_skeleton_branchpoints(mask: np.ndarray) -> np.ndarray:
    skeleton = skeletonize_mask(mask)
    if skeleton.max() == 0:
        return np.zeros_like(skeleton, dtype=np.uint8)
    skeleton = (skeleton > 0).astype(np.uint8)
    kernel = np.array(
        [
            [1, 1, 1],
            [1, 10, 1],
            [1, 1, 1],
        ],
        dtype=np.int16,
    )
    response = cv2.filter2D(skeleton, ddepth=cv2.CV_16S, kernel=kernel, borderType=cv2.BORDER_CONSTANT)
    branchpoints = np.logical_and(skeleton > 0, response >= 13)
    return branchpoints.astype(np.uint8)


def sample_suspicious_component_anchor_points(
    mask: np.ndarray,
    prob_map: np.ndarray,
    stride: int,
    short_len_thr: int,
    mean_uncertainty_thr: float,
) -> np.ndarray:
    coarse = (np.asarray(mask, dtype=np.uint8) > 0).astype(np.uint8)
    skeleton = skeletonize_mask(coarse)
    coords = np.argwhere(skeleton > 0)
    if len(coords) == 0:
        return np.zeros_like(skeleton, dtype=np.uint8)
    stride = int(max(1, stride))
    short_len_thr = int(max(1, short_len_thr))
    mean_uncertainty_thr = float(max(0.0, mean_uncertainty_thr))

    anchors = np.zeros_like(skeleton, dtype=np.uint8)
    labels = _component_labels(coarse)
    endpoints = detect_skeleton_endpoints(coarse)
    uncertainty = probability_to_uncertainty(prob_map)
    for label in np.unique(labels):
        if int(label) <= 0:
            continue
        component = labels == int(label)
        component_skeleton = np.logical_and(skeleton > 0, component)
        component_coords = np.argwhere(component_skeleton)
        if len(component_coords) == 0:
            continue
        endpoint_count = int(np.logical_and(endpoints > 0, component).sum())
        mean_uncertainty = float(uncertainty[component_skeleton].mean()) if component_skeleton.any() else 0.0
        is_short_segment = len(component_coords) <= short_len_thr
        is_uncertain_segment = endpoint_count >= 2 and mean_uncertainty >= mean_uncertainty_thr
        if not (is_short_segment or is_uncertain_segment):
            continue
        sampled = component_coords[::stride]
        anchors[sampled[:, 0], sampled[:, 1]] = 1
    return anchors


def build_structure_trigger_map(coarse_mask: np.ndarray, prob_map: np.ndarray, radius: int, patch_size: int) -> np.ndarray:
    coarse = (np.asarray(coarse_mask, dtype=np.uint8) > 0).astype(np.uint8)
    endpoints = detect_skeleton_endpoints(coarse)
    branchpoints = detect_skeleton_branchpoints(coarse)
    anchor_stride = max(6, int(radius) * 2)
    anchors = sample_suspicious_component_anchor_points(
        coarse,
        prob_map,
        stride=anchor_stride,
        short_len_thr=max(20, int(patch_size) // 3),
        mean_uncertainty_thr=0.01,
    )
    seeds = np.logical_or(endpoints > 0, branchpoints > 0)
    seeds = np.logical_or(seeds, anchors > 0).astype(np.uint8)
    if seeds.max() == 0:
        return seeds
    radius = int(max(0, radius))
    if radius <= 0:
        return seeds
    kernel_size = 2 * radius + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    return (cv2.dilate(seeds, kernel) > 0).astype(np.uint8)


def _estimate_endpoint_direction(skeleton: np.ndarray, y: int, x: int) -> np.ndarray | None:
    y0 = max(0, int(y) - 2)
    y1 = min(int(skeleton.shape[0]), int(y) + 3)
    x0 = max(0, int(x) - 2)
    x1 = min(int(skeleton.shape[1]), int(x) + 3)
    patch = skeleton[y0:y1, x0:x1]
    coords = np.argwhere(patch > 0)
    best_vec = None
    best_dist = None
    for yy, xx in coords:
        gy = int(y0 + yy)
        gx = int(x0 + xx)
        if gy == int(y) and gx == int(x):
            continue
        vec = np.array([float(gx - x), float(gy - y)], dtype=np.float32)
        dist = float(np.linalg.norm(vec))
        if dist <= 0.0:
            continue
        if best_dist is None or dist < best_dist:
            best_dist = dist
            best_vec = vec / dist
    return best_vec


def gather_endpoint_directions(coarse_mask: np.ndarray) -> Tuple[np.ndarray, Dict[Tuple[int, int], np.ndarray], np.ndarray]:
    coarse = (np.asarray(coarse_mask, dtype=np.uint8) > 0).astype(np.uint8)
    skeleton = skeletonize_mask(coarse)
    endpoints = detect_skeleton_endpoints(coarse)
    directions: Dict[Tuple[int, int], np.ndarray] = {}
    for y, x in np.argwhere(endpoints > 0):
        direction = _estimate_endpoint_direction(skeleton, int(y), int(x))
        if direction is not None:
            directions[(int(y), int(x))] = direction
    return endpoints, directions, skeleton


def _rotate_direction(direction: np.ndarray, angle_deg: float) -> np.ndarray:
    vec = np.asarray(direction, dtype=np.float32)
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-6:
        return vec
    theta = np.deg2rad(float(angle_deg))
    cos_t = float(np.cos(theta))
    sin_t = float(np.sin(theta))
    x = float(vec[0]) / norm
    y = float(vec[1]) / norm
    return np.asarray(
        [
            x * cos_t - y * sin_t,
            x * sin_t + y * cos_t,
        ],
        dtype=np.float32,
    )


def _compute_prob_aware_ray_candidate(
    *,
    endpoint_x: int,
    endpoint_y: int,
    direction: np.ndarray,
    distance: float,
    patch_size: int,
    prob: np.ndarray,
    uncertainty: np.ndarray,
    coarse: np.ndarray,
    corridor_thickness: int,
) -> Dict[str, object] | None:
    height, width = coarse.shape[:2]
    cx = int(round(float(endpoint_x) + float(distance) * float(direction[0])))
    cy = int(round(float(endpoint_y) + float(distance) * float(direction[1])))
    box = _build_patch_box(cx, cy, patch_size, width, height)
    x1, y1, x2, y2 = [int(v) for v in box]
    patch_prob = prob[y1:y2, x1:x2]
    patch_unc = uncertainty[y1:y2, x1:x2]
    patch_coarse = coarse[y1:y2, x1:x2]
    if patch_prob.size == 0:
        return None

    corridor = _make_line_mask(
        height=height,
        width=width,
        p1=(int(endpoint_x), int(endpoint_y)),
        p2=(int(round(cx)), int(round(cy))),
        thickness=corridor_thickness,
    ).astype(bool)
    if not corridor.any():
        return None

    corridor_prob_values = prob[corridor]
    corridor_unc_values = uncertainty[corridor]
    corridor_coarse_values = coarse[corridor]
    corridor_prob_mean = float(corridor_prob_values.mean())
    corridor_prob_peak = float(corridor_prob_values.max())
    corridor_prob_continuity = float((corridor_prob_values >= 0.18).mean())
    corridor_unc_mean = float(corridor_unc_values.mean())
    corridor_coarse_mean = float(corridor_coarse_values.mean())
    patch_prob_mean = float(patch_prob.mean())
    patch_prob_peak = float(patch_prob.max())
    patch_unc_mean = float(patch_unc.mean())
    patch_coarse_mean = float(patch_coarse.mean())

    signal_peak = max(corridor_prob_peak, patch_prob_peak, corridor_unc_mean, patch_unc_mean)
    if signal_peak < 0.05:
        return None

    score = (
        1.8 * corridor_prob_mean
        + 1.0 * corridor_prob_peak
        + 1.2 * corridor_prob_continuity
        + 0.6 * patch_prob_mean
        + 0.3 * patch_prob_peak
        + 0.35 * corridor_unc_mean
        + 0.15 * patch_unc_mean
        - 1.1 * corridor_coarse_mean
        - 0.55 * patch_coarse_mean
    )
    return {
        "box": [int(v) for v in box],
        "score": float(score),
        "trigger": "dir_ray",
        "patch_prob_mean": patch_prob_mean,
        "patch_prob_peak": patch_prob_peak,
        "patch_uncertainty_mean": patch_unc_mean,
        "patch_coarse_mean": patch_coarse_mean,
        "corridor_prob_mean": corridor_prob_mean,
        "corridor_prob_peak": corridor_prob_peak,
        "corridor_prob_continuity": corridor_prob_continuity,
        "corridor_uncertainty_mean": corridor_unc_mean,
        "corridor_coarse_mean": corridor_coarse_mean,
        "source_endpoint": [int(endpoint_x), int(endpoint_y)],
        "distance": float(distance),
        "direction": [float(direction[0]), float(direction[1])],
    }


def _component_labels(mask: np.ndarray) -> np.ndarray:
    binary = (np.asarray(mask, dtype=np.uint8) > 0).astype(np.uint8)
    _, labels = cv2.connectedComponents(binary, connectivity=8)
    return labels.astype(np.int32)


def _make_line_mask(
    *,
    height: int,
    width: int,
    p1: Tuple[int, int],
    p2: Tuple[int, int],
    thickness: int,
) -> np.ndarray:
    canvas = np.zeros((height, width), dtype=np.uint8)
    cv2.line(canvas, p1, p2, color=1, thickness=max(1, int(thickness)), lineType=cv2.LINE_8)
    return canvas


def _dilate_binary(mask: np.ndarray, radius: int) -> np.ndarray:
    radius = int(max(0, radius))
    binary = (np.asarray(mask, dtype=np.uint8) > 0).astype(np.uint8)
    if radius <= 0:
        return binary
    kernel_size = 2 * radius + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    return (cv2.dilate(binary, kernel) > 0).astype(np.uint8)


def _build_patch_box(xc: int, yc: int, patch_size: int, width: int, height: int) -> Tuple[int, int, int, int]:
    half = patch_size // 2
    x1 = int(xc - half)
    y1 = int(yc - half)
    x2 = int(x1 + patch_size)
    y2 = int(y1 + patch_size)
    if x1 < 0:
        x2 -= x1
        x1 = 0
    if y1 < 0:
        y2 -= y1
        y1 = 0
    if x2 > width:
        x1 -= (x2 - width)
        x2 = width
    if y2 > height:
        y1 -= (y2 - height)
        y2 = height
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(width, max(x1 + 1, x2))
    y2 = min(height, max(y1 + 1, y2))
    return int(x1), int(y1), int(x2), int(y2)


def _box_iou(box_a: Sequence[int], box_b: Sequence[int]) -> float:
    ax1, ay1, ax2, ay2 = [int(v) for v in box_a[:4]]
    bx1, by1, bx2, by2 = [int(v) for v in box_b[:4]]
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter = inter_w * inter_h
    if inter <= 0:
        return 0.0
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    union = area_a + area_b - inter
    return float(inter) / float(max(1, union))


def _box_center(box: Sequence[int]) -> Tuple[float, float]:
    x1, y1, x2, y2 = [float(v) for v in box[:4]]
    return 0.5 * (x1 + x2), 0.5 * (y1 + y2)


def _box_center_distance(box_a: Sequence[int], box_b: Sequence[int]) -> float:
    ax, ay = _box_center(box_a)
    bx, by = _box_center(box_b)
    return float(np.hypot(ax - bx, ay - by))


def non_max_suppression_numpy(
    proposals: Sequence[Dict[str, object]],
    iou_thr: float,
    max_patches: int,
) -> List[Dict[str, object]]:
    kept: List[Dict[str, object]] = []
    for proposal in proposals:
        if len(kept) >= int(max_patches):
            break
        box = proposal["box"]
        if any(_box_iou(box, kept_item["box"]) > float(iou_thr) for kept_item in kept):
            continue
        kept.append(proposal)
    return kept


def _make_patch_proposal(
    *,
    xc: int,
    yc: int,
    trigger: str,
    patch_size: int,
    width: int,
    height: int,
    uncertainty: np.ndarray,
) -> Dict[str, object]:
    box = _build_patch_box(
        xc=int(xc),
        yc=int(yc),
        patch_size=patch_size,
        width=width,
        height=height,
    )
    x1, y1, x2, y2 = box
    patch_uncertainty_mean = float(uncertainty[y1:y2, x1:x2].mean())
    return {
        "box": [int(v) for v in box],
        "score": patch_uncertainty_mean,
        "trigger": str(trigger),
        "patch_uncertainty_mean": patch_uncertainty_mean,
    }


def _iter_branch_candidates(
    coords: np.ndarray,
    *,
    trigger: str,
    patch_size: int,
    width: int,
    height: int,
    uncertainty: np.ndarray,
    uncertainty_min: float = 0.0,
) -> Iterable[Dict[str, object]]:
    box_to_best: Dict[Tuple[int, int, int, int], Dict[str, object]] = {}
    for y, x in coords:
        proposal = _make_patch_proposal(
            xc=int(x),
            yc=int(y),
            trigger=trigger,
            patch_size=patch_size,
            width=width,
            height=height,
            uncertainty=uncertainty,
        )
        patch_uncertainty_mean = float(proposal["patch_uncertainty_mean"])
        if patch_uncertainty_mean < float(uncertainty_min):
            continue
        box = tuple(int(v) for v in proposal["box"])
        prev = box_to_best.get(box)
        if prev is None or float(proposal["score"]) > float(prev["score"]):
            box_to_best[box] = proposal
    return box_to_best.values()


def _select_branch_proposals(
    *,
    coords: np.ndarray,
    trigger: str,
    patch_size: int,
    width: int,
    height: int,
    uncertainty: np.ndarray,
    pre_nms_topk: int,
    max_patches: int,
    uncertainty_min: float = 0.0,
) -> List[Dict[str, object]]:
    proposals = list(
        _iter_branch_candidates(
            coords,
            trigger=trigger,
            patch_size=patch_size,
            width=width,
            height=height,
            uncertainty=uncertainty,
            uncertainty_min=uncertainty_min,
        )
    )
    if not proposals:
        return []
    proposals.sort(key=lambda item: float(item["score"]), reverse=True)
    if int(pre_nms_topk) > 0:
        proposals = proposals[: int(pre_nms_topk)]
    return proposals


def _filter_non_overlapping_proposals(
    proposals: Sequence[Dict[str, object]],
    *,
    existing_proposals: Sequence[Dict[str, object]],
    iou_thr: float,
    max_patches: int,
) -> List[Dict[str, object]]:
    kept: List[Dict[str, object]] = []
    existing_boxes = [proposal["box"] for proposal in existing_proposals]
    for proposal in proposals:
        if len(kept) >= int(max_patches):
            break
        box = proposal["box"]
        if any(_box_iou(box, existing_box) > float(iou_thr) for existing_box in existing_boxes):
            continue
        if any(_box_iou(box, kept_item["box"]) > float(iou_thr) for kept_item in kept):
            continue
        kept.append(proposal)
    return kept


def _filter_dir_ray_against_negative_disagreement(
    dir_ray_proposals: Sequence[Dict[str, object]],
    negative_proposals: Sequence[Dict[str, object]],
    *,
    iou_thr: float,
    center_distance_thr: float,
) -> List[Dict[str, object]]:
    kept: List[Dict[str, object]] = []
    for proposal in dir_ray_proposals:
        box = proposal["box"]
        suppress = False
        for neg in negative_proposals:
            neg_box = neg["box"]
            if _box_iou(box, neg_box) > float(iou_thr):
                suppress = True
                break
            if _box_center_distance(box, neg_box) <= float(center_distance_thr):
                suppress = True
                break
        if not suppress:
            kept.append(proposal)
    return kept


def _limit_proposals_by_trigger(
    proposals: Sequence[Dict[str, object]],
    *,
    max_uncertainty_patches: int,
    max_dir_ray_patches: int,
) -> List[Dict[str, object]]:
    kept: List[Dict[str, object]] = []
    counts = {
        "uncertainty": 0,
        "dir_ray": 0,
    }
    for proposal in proposals:
        trigger = str(proposal.get("trigger", ""))
        if trigger == "uncertainty":
            if int(max_uncertainty_patches) > 0 and counts["uncertainty"] >= int(max_uncertainty_patches):
                continue
            counts["uncertainty"] += 1
        elif trigger == "dir_ray":
            if int(max_dir_ray_patches) > 0 and counts["dir_ray"] >= int(max_dir_ray_patches):
                continue
            counts["dir_ray"] += 1
        kept.append(proposal)
    return kept


def build_directional_ray_proposals(
    *,
    prob_map: np.ndarray,
    coarse_mask: np.ndarray,
    patch_size: int,
    pre_nms_topk: int,
    max_patches: int,
    iou_thr: float,
) -> List[Dict[str, object]]:
    if int(max_patches) <= 0:
        return []
    coarse = (np.asarray(coarse_mask, dtype=np.uint8) > 0).astype(np.uint8)
    prob = np.clip(np.asarray(prob_map, dtype=np.float32), 0.0, 1.0)
    uncertainty = probability_to_uncertainty(prob)
    endpoints, directions, _ = gather_endpoint_directions(coarse)
    height, width = coarse.shape[:2]
    distances = np.linspace(max(10.0, patch_size * 0.45), max(18.0, patch_size * 1.8), num=6)
    corridor_thickness = max(3, int(round(patch_size / 10.0)))
    angle_offsets_deg = (-32.0, -20.0, -10.0, 0.0, 10.0, 20.0, 32.0)
    candidates: List[Dict[str, object]] = []

    for y, x in np.argwhere(endpoints > 0):
        direction = directions.get((int(y), int(x)))
        if direction is None:
            continue
        best = None
        for angle_deg in angle_offsets_deg:
            ray_direction = _rotate_direction(direction, angle_deg)
            for distance in distances:
                proposal = _compute_prob_aware_ray_candidate(
                    endpoint_x=int(x),
                    endpoint_y=int(y),
                    direction=ray_direction,
                    distance=float(distance),
                    patch_size=patch_size,
                    prob=prob,
                    uncertainty=uncertainty,
                    coarse=coarse,
                    corridor_thickness=corridor_thickness,
                )
                if proposal is None:
                    continue
                proposal["angle_offset_deg"] = float(angle_deg)
                if best is None or float(proposal["score"]) > float(best["score"]):
                    best = proposal
        if best is not None:
            candidates.append(best)

    if not candidates:
        return []
    candidates.sort(key=lambda item: float(item["score"]), reverse=True)
    if int(pre_nms_topk) > 0:
        candidates = candidates[: int(pre_nms_topk)]
    return non_max_suppression_numpy(candidates, iou_thr=float(iou_thr), max_patches=int(max_patches))


def _connected_component_masks(mask: np.ndarray) -> Iterable[np.ndarray]:
    binary = (np.asarray(mask, dtype=np.uint8) > 0).astype(np.uint8)
    num_labels, labels, _, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    for label in range(1, int(num_labels)):
        component = (labels == label).astype(np.uint8)
        if component.max() > 0:
            yield component


def _component_patch_proposal(
    component_mask: np.ndarray,
    *,
    trigger: str,
    hard_kind: str,
    score: float,
    patch_size: int,
    width: int,
    height: int,
    uncertainty: np.ndarray,
) -> Dict[str, object]:
    ys, xs = np.where(component_mask > 0)
    xc = int(round(float(xs.min() + xs.max()) / 2.0))
    yc = int(round(float(ys.min() + ys.max()) / 2.0))
    proposal = _make_patch_proposal(
        xc=xc,
        yc=yc,
        trigger=trigger,
        patch_size=patch_size,
        width=width,
        height=height,
        uncertainty=uncertainty,
    )
    proposal["score"] = float(score)
    proposal["hard_kind"] = str(hard_kind)
    return proposal


def _patch_mask_mean(mask: np.ndarray, box: Sequence[int]) -> float:
    x1, y1, x2, y2 = [int(v) for v in box[:4]]
    patch = np.asarray(mask, dtype=np.uint8)[y1:y2, x1:x2]
    if patch.size == 0:
        return 0.0
    return float((patch > 0).mean())


def _sample_component_centers_along_principal_axis(
    component_mask: np.ndarray,
    *,
    patch_size: int,
    max_points: int,
) -> List[Tuple[int, int]]:
    ys, xs = np.where(component_mask > 0)
    if len(xs) == 0:
        return []
    coords = np.stack([xs.astype(np.float32), ys.astype(np.float32)], axis=1)
    center = coords.mean(axis=0)
    if len(coords) == 1:
        return [(int(round(center[0])), int(round(center[1])))]

    centered = coords - center[None, :]
    cov = centered.T @ centered / max(1, len(coords) - 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    principal = eigvecs[:, int(np.argmax(eigvals))]
    norm = float(np.linalg.norm(principal))
    if norm <= 1e-6:
        return [(int(round(center[0])), int(round(center[1])))]
    principal = principal / norm
    projections = centered @ principal
    proj_min = float(projections.min())
    proj_max = float(projections.max())
    extent = proj_max - proj_min
    if extent <= float(patch_size) * 0.6:
        return [(int(round(center[0])), int(round(center[1])))]

    step = max(float(patch_size) * 0.7, 12.0)
    num_points = int(np.ceil(extent / step)) + 1
    num_points = max(2, min(int(max_points), num_points))
    sample_positions = np.linspace(proj_min, proj_max, num=num_points)
    centers: List[Tuple[int, int]] = []
    seen: set[Tuple[int, int]] = set()
    for pos in sample_positions:
        point = center + pos * principal
        item = (int(round(float(point[0]))), int(round(float(point[1]))))
        if item in seen:
            continue
        seen.add(item)
        centers.append(item)
    return centers


def build_positive_disagreement_proposals(
    *,
    prob_map: np.ndarray,
    coarse_mask: np.ndarray,
    patch_size: int,
    max_patches: int,
    iou_thr: float,
    weak_prob_thr: float = 0.015,
    strong_prob_thr: float = 0.03,
    min_component_area: int = 6,
) -> List[Dict[str, object]]:
    if int(max_patches) <= 0:
        return []
    prob = np.clip(np.asarray(prob_map, dtype=np.float32), 0.0, 1.0)
    coarse = (np.asarray(coarse_mask, dtype=np.uint8) > 0).astype(np.uint8)
    uncertainty = probability_to_uncertainty(prob)
    height, width = prob.shape[:2]
    coarse_guard = _dilate_binary(coarse, radius=1)
    positive_mask = np.logical_and(prob >= float(weak_prob_thr), coarse_guard == 0).astype(np.uint8)
    strong_mask = np.logical_and(prob >= float(strong_prob_thr), coarse_guard == 0)

    candidates: List[Dict[str, object]] = []
    for component in _connected_component_masks(positive_mask):
        area = int(component.sum())
        if area < int(min_component_area):
            continue
        ys, xs = np.where(component > 0)
        if len(xs) == 0:
            continue
        w = int(xs.max() - xs.min() + 1)
        h = int(ys.max() - ys.min() + 1)
        major = max(w, h)
        minor = max(1, min(w, h))
        elongation = float(major) / float(minor)
        mean_prob = float(prob[component > 0].mean())
        peak_prob = float(prob[component > 0].max())
        strong_pixels = int(np.logical_and(component > 0, strong_mask).sum())
        if strong_pixels <= 0:
            continue
        if peak_prob < float(strong_prob_thr):
            continue
        if elongation < 1.5 and peak_prob < 0.12:
            continue
        component_score = 1.6 * mean_prob + 0.8 * peak_prob + 0.25 * min(elongation, 8.0)
        centers = _sample_component_centers_along_principal_axis(
            component,
            patch_size=patch_size,
            max_points=max_patches,
        )
        for xc, yc in centers:
            proposal = _make_patch_proposal(
                xc=int(xc),
                yc=int(yc),
                trigger="prob_pos",
                patch_size=patch_size,
                width=width,
                height=height,
                uncertainty=uncertainty,
            )
            x1, y1, x2, y2 = [int(v) for v in proposal["box"]]
            patch_prob_mean = float(prob[y1:y2, x1:x2].mean())
            patch_prob_peak = float(prob[y1:y2, x1:x2].max())
            proposal["score"] = float(component_score + 0.55 * patch_prob_mean + 0.25 * patch_prob_peak)
            proposal["hard_kind"] = "positive_disagreement"
            proposal["component_area"] = area
            proposal["component_elongation"] = float(elongation)
            proposal["component_prob_mean"] = mean_prob
            proposal["component_prob_peak"] = peak_prob
            proposal["patch_prob_mean"] = patch_prob_mean
            proposal["patch_prob_peak"] = patch_prob_peak
            candidates.append(proposal)

    if not candidates:
        return []
    candidates.sort(key=lambda item: float(item["score"]), reverse=True)
    return non_max_suppression_numpy(candidates, iou_thr=float(iou_thr), max_patches=int(max_patches))


def build_negative_disagreement_proposals(
    *,
    prob_map: np.ndarray,
    coarse_mask: np.ndarray,
    patch_size: int,
    max_patches: int,
    iou_thr: float,
    relative_prob_ratio: float = 0.88,
    absolute_prob_thr: float = 0.82,
    min_component_area: int = 8,
) -> List[Dict[str, object]]:
    if int(max_patches) <= 0:
        return []
    prob = np.clip(np.asarray(prob_map, dtype=np.float32), 0.0, 1.0)
    coarse = (np.asarray(coarse_mask, dtype=np.uint8) > 0).astype(np.uint8)
    uncertainty = probability_to_uncertainty(prob)
    height, width = prob.shape[:2]

    components = list(_connected_component_masks(coarse))
    if not components:
        return []
    component_means = [float(prob[component > 0].mean()) for component in components]
    best_mean = max(component_means)
    candidates: List[Dict[str, object]] = []

    for component, mean_prob in zip(components, component_means):
        area = int(component.sum())
        if area < int(min_component_area):
            continue
        peak_prob = float(prob[component > 0].max())
        weakness = max(0.0, float(best_mean) - float(mean_prob))
        if mean_prob >= float(absolute_prob_thr) and mean_prob >= float(best_mean) * float(relative_prob_ratio):
            continue
        score = 1.8 * weakness + 0.6 * (best_mean - peak_prob) + 0.2 * min(area / max(1.0, patch_size), 8.0)
        proposal = _component_patch_proposal(
            component,
            trigger="prob_neg",
            hard_kind="negative_disagreement",
            score=float(score),
            patch_size=patch_size,
            width=width,
            height=height,
            uncertainty=uncertainty,
        )
        proposal["component_area"] = area
        proposal["component_prob_mean"] = mean_prob
        proposal["component_prob_peak"] = peak_prob
        proposal["relative_prob_ratio"] = float(mean_prob / max(best_mean, 1e-6))
        candidates.append(proposal)

    if not candidates:
        return []
    candidates.sort(key=lambda item: float(item["score"]), reverse=True)
    return non_max_suppression_numpy(candidates, iou_thr=float(iou_thr), max_patches=int(max_patches))


def generate_proposed_patch_proposals(
    *,
    prob_map: np.ndarray,
    coarse_mask: np.ndarray,
    patch_size: int,
    uncertainty_prob_min: float,
    uncertainty_prob_max: float,
    pre_nms_topk_per_branch: int,
    global_iou_thr: float,
    max_uncertainty_patches: int,
    max_dir_ray_patches: int,
    max_positive_disagreement_patches: int = 4,
    max_negative_disagreement_patches: int = 4,
) -> List[Dict[str, object]]:
    prob = np.clip(np.asarray(prob_map, dtype=np.float32), 0.0, 1.0)
    coarse = (np.asarray(coarse_mask, dtype=np.uint8) > 0).astype(np.uint8)
    height, width = prob.shape[:2]
    patch_size = int(max(1, min(patch_size, height, width)))
    prob_min = float(np.clip(min(uncertainty_prob_min, uncertainty_prob_max), 0.0, 1.0))
    prob_max = float(np.clip(max(uncertainty_prob_min, uncertainty_prob_max), 0.0, 1.0))
    uncertainty = probability_to_uncertainty(prob)

    dir_ray = build_directional_ray_proposals(
        prob_map=prob,
        coarse_mask=coarse,
        patch_size=patch_size,
        pre_nms_topk=pre_nms_topk_per_branch,
        max_patches=max_dir_ray_patches,
        iou_thr=global_iou_thr,
    )
    prob_pos_candidates = build_positive_disagreement_proposals(
        prob_map=prob,
        coarse_mask=coarse,
        patch_size=patch_size,
        max_patches=max_positive_disagreement_patches * 2,
        iou_thr=global_iou_thr,
    )
    prob_neg_candidates = build_negative_disagreement_proposals(
        prob_map=prob,
        coarse_mask=coarse,
        patch_size=patch_size,
        max_patches=max_negative_disagreement_patches * 2,
        iou_thr=global_iou_thr,
    )
    prob_neg = prob_neg_candidates[: int(max_negative_disagreement_patches)]
    dir_ray = _filter_dir_ray_against_negative_disagreement(
        dir_ray,
        prob_neg,
        iou_thr=max(float(global_iou_thr) * 0.5, 0.05),
        center_distance_thr=max(float(patch_size) * 0.4, 10.0),
    )
    prob_pos = _filter_non_overlapping_proposals(
        prob_pos_candidates,
        existing_proposals=dir_ray + prob_neg,
        iou_thr=global_iou_thr,
        max_patches=max_positive_disagreement_patches,
    )
    uncertainty_coords = np.argwhere(np.logical_and(prob >= prob_min, prob <= prob_max))
    uncertainty_candidates = _select_branch_proposals(
        coords=uncertainty_coords,
        trigger="uncertainty",
        patch_size=patch_size,
        width=width,
        height=height,
        uncertainty=uncertainty,
        pre_nms_topk=pre_nms_topk_per_branch,
        max_patches=max_uncertainty_patches,
        uncertainty_min=0.0,
    )
    uncertainty_props = _filter_non_overlapping_proposals(
        uncertainty_candidates,
        existing_proposals=dir_ray + prob_pos + prob_neg,
        iou_thr=global_iou_thr,
        max_patches=max_uncertainty_patches,
    )
    return dir_ray + prob_neg + prob_pos + uncertainty_props


def build_train_hard_proposals(
    *,
    prob_map: np.ndarray,
    coarse_mask: np.ndarray,
    gt_mask: np.ndarray,
    patch_size: int,
    max_gt_hard_patches: int,
    fn_min_skeleton_len: int,
    suppress_iou_thr: float,
    existing_proposals: Sequence[Dict[str, object]],
) -> List[Dict[str, object]]:
    if int(max_gt_hard_patches) <= 0:
        return []
    prob = np.clip(np.asarray(prob_map, dtype=np.float32), 0.0, 1.0)
    uncertainty = probability_to_uncertainty(prob)
    coarse = (np.asarray(coarse_mask, dtype=np.uint8) > 0).astype(np.uint8)
    gt = (np.asarray(gt_mask, dtype=np.uint8) > 0).astype(np.uint8)
    height, width = prob.shape[:2]
    missed_gt = np.logical_and(gt > 0, _dilate_binary(coarse, radius=1) == 0).astype(np.uint8)
    min_fn_focus_cov = 0.01

    hard_candidates: List[Dict[str, object]] = []

    fn_focus = np.logical_and(make_skeleton_tube(gt, radius=1) > 0, _dilate_binary(coarse, radius=1) == 0).astype(np.uint8)
    for component in _connected_component_masks(fn_focus):
        skeleton_len = int(component.sum())
        if skeleton_len < int(fn_min_skeleton_len):
            continue
        proposal = _component_patch_proposal(
            component,
            trigger="gt_hard",
            hard_kind="fn_long",
            score=float(skeleton_len),
            patch_size=patch_size,
            width=width,
            height=height,
            uncertainty=uncertainty,
        )
        if _patch_mask_mean(missed_gt, proposal["box"]) < min_fn_focus_cov:
            continue
        hard_candidates.append(proposal)

    if not hard_candidates:
        return []

    hard_candidates.sort(key=lambda item: float(item["score"]), reverse=True)
    kept: List[Dict[str, object]] = []
    existing_boxes = [proposal["box"] for proposal in existing_proposals]
    for proposal in hard_candidates:
        box = proposal["box"]
        if any(_box_iou(box, existing_box) > float(suppress_iou_thr) for existing_box in existing_boxes):
            continue
        if any(_box_iou(box, kept_item["box"]) > float(suppress_iou_thr) for kept_item in kept):
            continue
        kept.append(proposal)
        if len(kept) >= int(max_gt_hard_patches):
            break
    return kept


def generate_patch_proposals(
    *,
    prob_map: np.ndarray,
    coarse_mask: np.ndarray,
    patch_size: int,
    uncertainty_prob_min: float,
    uncertainty_prob_max: float,
    pre_nms_topk_per_branch: int,
    global_iou_thr: float,
    max_uncertainty_patches: int,
    max_dir_ray_patches: int,
    gt_mask: np.ndarray | None = None,
    max_gt_hard_patches: int = 0,
    gt_hard_fn_min_skeleton_len: int = 24,
    gt_hard_suppress_iou_thr: float = 0.3,
) -> List[Dict[str, object]]:
    prob = np.clip(np.asarray(prob_map, dtype=np.float32), 0.0, 1.0)
    coarse = (np.asarray(coarse_mask, dtype=np.uint8) > 0).astype(np.uint8)
    height, width = prob.shape[:2]
    patch_size = int(max(1, min(patch_size, height, width)))
    prob_min = float(np.clip(min(uncertainty_prob_min, uncertainty_prob_max), 0.0, 1.0))
    prob_max = float(np.clip(max(uncertainty_prob_min, uncertainty_prob_max), 0.0, 1.0))
    uncertainty = probability_to_uncertainty(prob)
    uncertainty_coords = np.argwhere(np.logical_and(prob >= prob_min, prob <= prob_max))
    dir_ray_proposals = build_directional_ray_proposals(
        prob_map=prob,
        coarse_mask=coarse,
        patch_size=patch_size,
        pre_nms_topk=pre_nms_topk_per_branch,
        max_patches=max_dir_ray_patches,
        iou_thr=global_iou_thr,
    )
    uncertainty_candidates = _select_branch_proposals(
        coords=uncertainty_coords,
        trigger="uncertainty",
        patch_size=patch_size,
        width=width,
        height=height,
        uncertainty=uncertainty,
        pre_nms_topk=pre_nms_topk_per_branch,
        max_patches=max_uncertainty_patches,
        uncertainty_min=0.0,
    )
    uncertainty_proposals = _filter_non_overlapping_proposals(
        uncertainty_candidates,
        existing_proposals=dir_ray_proposals,
        iou_thr=global_iou_thr,
        max_patches=max_uncertainty_patches,
    )
    merged_proposals = dir_ray_proposals + uncertainty_proposals
    if not merged_proposals:
        return []
    final_proposals = _limit_proposals_by_trigger(
        merged_proposals,
        max_uncertainty_patches=max_uncertainty_patches,
        max_dir_ray_patches=max_dir_ray_patches,
    )
    if gt_mask is None or int(max_gt_hard_patches) <= 0:
        return final_proposals
    gt_hard = build_train_hard_proposals(
        prob_map=prob,
        coarse_mask=coarse,
        gt_mask=gt_mask,
        patch_size=patch_size,
        max_gt_hard_patches=max_gt_hard_patches,
        fn_min_skeleton_len=gt_hard_fn_min_skeleton_len,
        suppress_iou_thr=gt_hard_suppress_iou_thr,
        existing_proposals=final_proposals,
    )
    return final_proposals + gt_hard
