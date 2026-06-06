import argparse
import glob
import os
from typing import List, Tuple

import cv2
import numpy as np

Box = Tuple[int, int, int, int]
LEAF_HSV_SAT_THRESH = 30
LEAF_HSV_VAL_THRESH = 25
LEAF_MIN_GREEN_RATIO = 0.08
LEAF_MIN_STD = 12.0
LEAF_MIN_SAT_MEAN = 18.0


def imread_unicode(path: str) -> np.ndarray:
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_unicode(path: str, image: np.ndarray) -> bool:
    ext = os.path.splitext(path)[1]
    if not ext:
        ext = ".jpg"
    ok, buf = cv2.imencode(ext, image)
    if not ok:
        return False
    buf.tofile(path)
    return True


def clip_box(box: Box, img_w: int, img_h: int) -> Box:
    x, y, w, h = box
    x = max(0, min(x, img_w - 1))
    y = max(0, min(y, img_h - 1))
    w = max(1, min(w, img_w - x))
    h = max(1, min(h, img_h - y))
    return (x, y, w, h)


def compute_iou(box_a: Box, box_b: Box) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[0] + box_a[2], box_b[0] + box_b[2])
    y2 = min(box_a[1] + box_a[3], box_b[1] + box_b[3])

    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter <= 0:
        return 0.0

    area_a = box_a[2] * box_a[3]
    area_b = box_b[2] * box_b[3]
    return inter / float(area_a + area_b - inter)


def merge_boxes(boxes_a: List[Box], boxes_b: List[Box], iou_thresh: float = 0.3) -> List[Box]:
    merged = list(boxes_a)
    for b in boxes_b:
        dup = False
        for a in boxes_a:
            if compute_iou(a, b) > iou_thresh:
                dup = True
                break
        if not dup:
            merged.append(b)
    return merged


def detect_by_edges(image: np.ndarray, min_area: float) -> List[Box]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray_eq = clahe.apply(gray)
    blur = cv2.GaussianBlur(gray_eq, (7, 7), 0)

    edged = cv2.Canny(blur, 20, 100)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    edged = cv2.dilate(edged, kernel, iterations=2)
    edged = cv2.erode(edged, kernel, iterations=1)

    cnts, _ = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in cnts:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(c)
        ar = w / float(h)
        if 0.5 <= ar <= 1.6:
            boxes.append((x, y, w, h))
    return boxes


def detect_by_color(image: np.ndarray, min_area: float) -> List[Box]:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]

    mask = (s_ch >= 30) & (v_ch >= 30)
    binary = (mask.astype(np.uint8)) * 255

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)

    cnts, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in cnts:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(c)
        ar = w / float(h)
        if 0.35 <= ar <= 2.8:
            boxes.append((x, y, w, h))
    return boxes


def detect_dish_boxes(image: np.ndarray) -> Tuple[List[Box], List[Box], List[Box]]:
    img_h, img_w = image.shape[:2]
    min_area = (img_w * img_h) * 0.0025

    boxes_edge = detect_by_edges(image, min_area)
    boxes_color = detect_by_color(image, min_area)
    boxes_all = merge_boxes(boxes_edge, boxes_color, iou_thresh=0.3)

    return boxes_edge, boxes_color, boxes_all


def cluster_1d(values: List[float], tol: float) -> List[int]:
    if not values:
        return []
    vals = sorted(values)
    clusters = [[vals[0]]]
    for v in vals[1:]:
        if abs(v - np.mean(clusters[-1])) <= tol:
            clusters[-1].append(v)
        else:
            clusters.append([v])
    return [int(round(np.mean(c))) for c in clusters]


def median_diff(values: List[int]) -> float:
    if len(values) < 2:
        return 0.0
    diffs = [values[i + 1] - values[i] for i in range(len(values) - 1)]
    return float(np.median(diffs))


def build_grid_from_boxes(boxes: List[Box], img_w: int, img_h: int) -> List[List[Box]]:
    if not boxes:
        return []

    centers_x = [x + w * 0.5 for x, y, w, h in boxes]
    centers_y = [y + h * 0.5 for x, y, w, h in boxes]
    widths = [w for x, y, w, h in boxes]
    heights = [h for x, y, w, h in boxes]

    med_w = float(np.median(widths))
    med_h = float(np.median(heights))

    row_tol = max(med_h * 0.6, 12.0)
    col_tol = max(med_w * 0.6, 12.0)

    row_centers = cluster_1d(centers_y, row_tol)
    col_centers = cluster_1d(centers_x, col_tol)

    row_centers.sort()
    col_centers.sort()

    dx = median_diff(col_centers)
    dy = median_diff(row_centers)

    if dx <= 0:
        roi_w = med_w * 1.1
    else:
        max_w = dx * 0.9
        roi_w = min(med_w * 0.95, max_w)
        roi_w = max(roi_w, med_w * 0.75)

    if dy <= 0:
        roi_h = med_h * 1.1
    else:
        max_h = dy * 0.9
        roi_h = min(med_h * 0.95, max_h)
        roi_h = max(roi_h, med_h * 0.75)

    grid: List[List[Box]] = []
    for cy in row_centers:
        row_boxes: List[Box] = []
        for cx in col_centers:
            bx = int(round(cx - roi_w / 2.0))
            by = int(round(cy - roi_h / 2.0))
            bw = int(round(roi_w))
            bh = int(round(roi_h))
            row_boxes.append(clip_box((bx, by, bw, bh), img_w, img_h))
        grid.append(row_boxes)

    return grid


def has_leaf(roi: np.ndarray,
             hsv_sat_thresh: int = LEAF_HSV_SAT_THRESH,
             hsv_val_thresh: int = LEAF_HSV_VAL_THRESH,
             min_green_ratio: float = LEAF_MIN_GREEN_RATIO,
             min_std: float = LEAF_MIN_STD,
             min_sat_mean: float = LEAF_MIN_SAT_MEAN,
             strict: bool = True) -> Tuple[bool, dict]:
    h, w = roi.shape[:2]
    if h < 10 or w < 10:
        return False, {"green_ratio": 0.0, "std": 0.0, "sat_mean": 0.0}

    h_margin = int(h * 0.25)
    w_margin = int(w * 0.25)
    center = roi[h_margin:h - h_margin, w_margin:w - w_margin]
    if center.size == 0:
        return False, {"green_ratio": 0.0, "std": 0.0, "sat_mean": 0.0}

    blur = cv2.GaussianBlur(center, (5, 5), 0)
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)

    h_ch = hsv[:, :, 0]
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]

    # Green + yellow/brown leaf hues (OpenCV H: 0-179)
    green_mask = ((h_ch >= 12) & (h_ch <= 95) & (s_ch >= hsv_sat_thresh) & (v_ch >= hsv_val_thresh))
    green_ratio = float(np.mean(green_mask))

    gray = cv2.cvtColor(blur, cv2.COLOR_BGR2GRAY)
    gray_med = cv2.medianBlur(gray, 9)
    std_score = float(np.std(gray_med))
    sat_mean = float(np.mean(s_ch))

    keep_by_color = green_ratio >= min_green_ratio
    keep_by_texture = (std_score >= min_std) and (sat_mean >= min_sat_mean)
    force_keep = green_ratio >= 0.9
    if strict:
        # Strict: require both color and texture to pass.
        keep = (keep_by_color and keep_by_texture) or force_keep
    else:
        # Lenient: either condition is enough for grid estimation.
        keep = keep_by_color or keep_by_texture or force_keep

    return keep, {
        "green_ratio": green_ratio,
        "std": std_score,
        "sat_mean": sat_mean,
    }


def is_split_artifact(roi: np.ndarray,
                      edge_band_ratio: float = 0.2,
                      center_band_ratio: float = 0.4,
                      hsv_sat_thresh: int = 25,
                      hsv_val_thresh: int = 20,
                      min_edge_ratio: float = 0.04,
                      max_center_ratio: float = 0.30) -> Tuple[bool, dict]:
    h, w = roi.shape[:2]
    if h < 20 or w < 20:
        return False, {"min_edge_ratio": 0.0, "max_center_ratio": 0.0}

    blur = cv2.GaussianBlur(roi, (5, 5), 0)
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)

    h_ch = hsv[:, :, 0]
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]

    green_mask = ((h_ch >= 12) & (h_ch <= 95) & (s_ch >= hsv_sat_thresh) & (v_ch >= hsv_val_thresh))

    bw = max(2, int(w * edge_band_ratio))
    bh = max(2, int(h * edge_band_ratio))

    left = green_mask[:, :bw]
    right = green_mask[:, w - bw:]
    top = green_mask[:bh, :]
    bottom = green_mask[h - bh:, :]

    cx1 = int(w * (0.5 - center_band_ratio / 2.0))
    cx2 = int(w * (0.5 + center_band_ratio / 2.0))
    cy1 = int(h * (0.5 - center_band_ratio / 2.0))
    cy2 = int(h * (0.5 + center_band_ratio / 2.0))
    center = green_mask[cy1:cy2, cx1:cx2]

    left_ratio = float(np.mean(left)) if left.size else 0.0
    right_ratio = float(np.mean(right)) if right.size else 0.0
    top_ratio = float(np.mean(top)) if top.size else 0.0
    bottom_ratio = float(np.mean(bottom)) if bottom.size else 0.0
    center_ratio = float(np.mean(center)) if center.size else 0.0

    lr_min = min(left_ratio, right_ratio)
    tb_min = min(top_ratio, bottom_ratio)
    edge_min = max(lr_min, tb_min)
    is_split = center_ratio < max_center_ratio

    return is_split, {
        "min_edge_ratio": edge_min,
        "max_center_ratio": center_ratio,
    }


def filter_boxes_by_leaf(image: np.ndarray, boxes: List[Box]) -> List[Box]:
    if not boxes:
        return []

    filtered: List[Box] = []
    img_h, img_w = image.shape[:2]

    for box in boxes:
        x, y, w, h = clip_box(box, img_w, img_h)
        roi = image[y:y + h, x:x + w]
        if roi.size == 0:
            continue

        keep, _ = has_leaf(
            roi,
            hsv_sat_thresh=25,
            hsv_val_thresh=20,
            min_green_ratio=0.006,
            min_std=8.0,
            min_sat_mean=15.0,
            strict=False,
        )
        if keep:
            filtered.append((x, y, w, h))

    return filtered


def crop_and_save(image: np.ndarray,
                  boxes_grid: List[List[Box]],
                  image_id: str,
                  ext: str,
                  output_dir: str,
                  debug_image: np.ndarray) -> Tuple[int, int]:
    os.makedirs(output_dir, exist_ok=True)
    empty_dir = os.path.join(output_dir, "empty_dishes")
    os.makedirs(empty_dir, exist_ok=True)

    img_h, img_w = image.shape[:2]
    def draw_metrics(x: int, y: int, bw: int, bh: int, metrics: dict) -> None:
        text_1 = f"green_ratio:{metrics['green_ratio']:.3f}"
        text_2 = f"std:{metrics['std']:.1f} sat_mean:{metrics['sat_mean']:.1f}"
        tx = max(2, x + 2)
        ty2 = min(y + bh - 6, img_h - 6)
        ty2 = max(ty2, y + 16)
        ty1 = max(ty2 - 18, y + 4)
        cv2.putText(debug_image, text_1, (tx, ty1),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
        cv2.putText(debug_image, text_2, (tx, ty2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)

    def draw_split_metrics(x: int, y: int, bw: int, bh: int, split_metrics: dict) -> None:
        text_1 = f"min_edge_ratio:{split_metrics['min_edge_ratio']:.3f}"
        text_2 = f"max_center_ratio:{split_metrics['max_center_ratio']:.3f}"

        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.6
        thickness = 2
        spacing = 6

        (w1, h1), _ = cv2.getTextSize(text_1, font, scale, thickness)
        (w2, h2), _ = cv2.getTextSize(text_2, font, scale, thickness)

        cx = x + bw // 2
        cy = y + bh // 2
        total_h = h1 + spacing + h2

        x1 = max(2, min(cx - w1 // 2, img_w - w1 - 2))
        x2 = max(2, min(cx - w2 // 2, img_w - w2 - 2))
        y1 = max(h1 + 2, min(cy - total_h // 2 + h1, img_h - 2))
        y2 = max(h2 + 2, min(y1 + spacing + h2, img_h - 2))

        cv2.putText(debug_image, text_1, (x1, y1),
                    font, scale, (0, 0, 255), thickness)
        cv2.putText(debug_image, text_2, (x2, y2),
                    font, scale, (0, 0, 255), thickness)

    keep_count = 0
    empty_count = 0

    for r, row in enumerate(boxes_grid, start=1):
        for c, box in enumerate(row, start=1):
            x, y, bw, bh = box
            roi = image[y:y + bh, x:x + bw]
            if roi.size == 0:
                continue

            keep, metrics = has_leaf(roi, strict=True)
            split_artifact, split_metrics = is_split_artifact(roi)
            out_name = f"{image_id}_{r:02d}{c:02d}{ext}"
            metric_text = f"G:{metrics['green_ratio']:.3f} S:{metrics['std']:.1f} C:{metrics['sat_mean']:.1f}"

            if keep and not split_artifact:
                imwrite_unicode(os.path.join(output_dir, out_name), roi)
                cv2.rectangle(debug_image, (x, y), (x + bw, y + bh), (0, 255, 0), 2)
                cv2.putText(debug_image, f"{r:02d},{c:02d}", (x, max(20, y - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                cv2.putText(debug_image, metric_text, (x, y + bh // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 0), 1)
                draw_metrics(x, y, bw, bh, metrics)
                draw_split_metrics(x, y, bw, bh, split_metrics)
                keep_count += 1
            else:
                imwrite_unicode(os.path.join(empty_dir, out_name), roi)
                cv2.rectangle(debug_image, (x, y), (x + bw, y + bh), (130, 130, 130), 2)
                label = "Split" if split_artifact else "Skip"
                cv2.putText(debug_image, label, (x, y + bh // 2 - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (130, 130, 130), 2)
                cv2.putText(debug_image, metric_text, (x, y + bh // 2 + 14),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (130, 130, 130), 1)
                draw_metrics(x, y, bw, bh, metrics)
                draw_split_metrics(x, y, bw, bh, split_metrics)
                empty_count += 1

    return keep_count, empty_count


def process_image(image_path: str, output_dir: str) -> None:
    filename = os.path.basename(image_path)
    name_no_ext, ext = os.path.splitext(filename)
    img_id = name_no_ext.replace("IMG_", "")

    print(f"\n正在处理: {filename}")
    image = imread_unicode(image_path)
    if image is None:
        print(f"  错误: 无法读取图像 {image_path}")
        return

    boxes_edge, boxes_color, boxes = detect_dish_boxes(image)
    print(f"  [边缘检测] {len(boxes_edge)}  [颜色检测] {len(boxes_color)}  [合并] {len(boxes)}")

    if not boxes:
        print("  未检测到目标，跳过")
        return

    ih, iw = image.shape[:2]
    leaf_boxes = filter_boxes_by_leaf(image, boxes)
    print(f"  [叶片候选] {len(leaf_boxes)} / {len(boxes)}")

    min_required = max(4, int(len(boxes) * 0.4))
    if len(leaf_boxes) >= min_required:
        boxes_for_grid = leaf_boxes
    else:
        print("  [提示] 叶片候选过少，退回使用全部候选进行网格估计")
        boxes_for_grid = boxes

    grid = build_grid_from_boxes(boxes_for_grid, iw, ih)

    row_counts = [len(r) for r in grid]
    print(f"  网格行数: {len(grid)}, 每行数量: {row_counts}")

    debug = image.copy()
    for x, y, w, h in boxes_edge:
        cv2.rectangle(debug, (x, y), (x + w, y + h), (0, 255, 0), 1)
    for x, y, w, h in boxes_color:
        cv2.rectangle(debug, (x + 2, y + 2), (x + w - 4, y + h - 4), (0, 255, 255), 1)

    keep, empty = crop_and_save(image, grid, img_id, ext, output_dir, debug)

    debug_path = os.path.join(output_dir, f"debug_{filename}")
    imwrite_unicode(debug_path, debug)

    print(f"  完成。保留: {keep}，剔除: {empty}。")
    print(f"  调试图: {debug_path}")


def main() -> None:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_input = os.path.join(script_dir, "origin_data")
    default_output = os.path.join(script_dir, "output_test")

    parser = argparse.ArgumentParser(description="叶片阵列图分割（稳定版）")
    parser.add_argument("--input_dir", type=str, default=default_input, help="输入图片目录")
    parser.add_argument("--output_dir", type=str, default=default_output, help="输出目录")
    parser.add_argument("--pattern", type=str, default="*.[jJ][pP][gG]", help="文件匹配模式")
    args = parser.parse_args()

    image_files = sorted(glob.glob(os.path.join(args.input_dir, args.pattern)))
    if not image_files:
        print(f"在 {args.input_dir} 下未找到匹配 {args.pattern} 的图片")
        return

    print(f"找到 {len(image_files)} 张图片，开始处理...")
    for p in image_files:
        process_image(p, args.output_dir)

    print("\n所有任务完成。")


if __name__ == "__main__":
    main()
