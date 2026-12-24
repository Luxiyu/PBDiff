from typing import Optional, Tuple, Union

import cv2
import numpy as np
import pygeoops
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon
from shapely.ops import unary_union


def to_binary_u8(mask: np.ndarray) -> np.ndarray:
    mask_u8 = np.asarray(mask, dtype=np.uint8)
    return (mask_u8 > 0).astype(np.uint8)


def _mask_to_polygon(mask: np.ndarray) -> Optional[Union[Polygon, MultiPolygon]]:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    polygons = []
    for contour in contours:
        if contour.shape[0] < 3:
            continue
        polygon = Polygon(contour[:, 0, :])
        if polygon.is_empty or polygon.area <= 0:
            continue
        polygons.append(polygon.buffer(0))
    if not polygons:
        return None

    merged = unary_union(polygons)
    if isinstance(merged, GeometryCollection):
        polys = [geom for geom in merged.geoms if isinstance(geom, (Polygon, MultiPolygon)) and not geom.is_empty]
        if not polys:
            return None
        merged = unary_union(polys)
    if isinstance(merged, (Polygon, MultiPolygon)):
        return merged
    return None


def _rasterize_line_geometry(geometry, shape: Tuple[int, int]) -> np.ndarray:
    canvas = np.zeros(shape, dtype=np.uint8)
    if geometry is None or geometry.is_empty:
        return canvas

    def draw_coords(coords) -> None:
        pts = np.round(np.asarray(coords, dtype=np.float32)).astype(np.int32)
        if pts.shape[0] < 2:
            return
        pts[:, 0] = np.clip(pts[:, 0], 0, shape[1] - 1)
        pts[:, 1] = np.clip(pts[:, 1], 0, shape[0] - 1)
        cv2.polylines(canvas, [pts.reshape(-1, 1, 2)], isClosed=False, color=1, thickness=1, lineType=cv2.LINE_8)

    geom_type = geometry.geom_type
    if geom_type == "LineString":
        draw_coords(geometry.coords)
    elif geom_type == "MultiLineString":
        for line in geometry.geoms:
            draw_coords(line.coords)
    elif geom_type == "GeometryCollection":
        for geom in geometry.geoms:
            if geom.geom_type == "LineString":
                draw_coords(geom.coords)
            elif geom.geom_type == "MultiLineString":
                for line in geom.geoms:
                    draw_coords(line.coords)
    return canvas


def _max_half_width(mask: np.ndarray) -> float:
    if not np.any(mask):
        return 0.0
    dist = cv2.distanceTransform(mask.astype(np.uint8) * 255, cv2.DIST_L2, 3)
    return float(dist.max()) if dist.size > 0 else 0.0


def hard_skeletonize_mask(mask: np.ndarray, output_dtype: Union[np.dtype, type] = np.uint8) -> np.ndarray:
    """Adaptive hard skeletonization for slender power-line masks."""
    mask_u8 = to_binary_u8(mask)
    if not np.any(mask_u8):
        return mask_u8.astype(output_dtype)

    num_labels, labels = cv2.connectedComponents(mask_u8)
    skeleton = np.zeros_like(mask_u8, dtype=np.uint8)

    for label in range(1, num_labels):
        component = (labels == label).astype(np.uint8)
        if not np.any(component):
            continue

        if _max_half_width(component) <= 2.0:
            skeleton = np.maximum(skeleton, component)
            continue

        polygon = _mask_to_polygon(component)
        if polygon is None:
            continue
        centerline = pygeoops.centerline(polygon)
        component_skeleton = _rasterize_line_geometry(centerline, mask_u8.shape)
        skeleton = np.maximum(skeleton, component_skeleton)

    return skeleton.astype(output_dtype)


def skeletonize_mask(mask: np.ndarray, output_dtype: Union[np.dtype, type] = np.uint8) -> np.ndarray:
    return hard_skeletonize_mask(mask, output_dtype=output_dtype)
