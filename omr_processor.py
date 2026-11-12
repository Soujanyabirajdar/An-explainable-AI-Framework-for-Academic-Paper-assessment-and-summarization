"""
omr_processor.py
------------------
Optical Mark Recognition (OMR) for bubble-sheet ("Scantron-style") MCQ
answer sheets, using OpenCV. This is different from ocr_processor.py (which
reads *text*, e.g. "1. A") -- this module looks at a photographed/scanned
sheet and detects which *bubble is physically filled in*.

Pipeline:
    1. Find the sheet's outer rectangle and perspective-warp it to a flat,
       top-down view (corrects photos taken at an angle).
    2. Threshold the image and find bubble-shaped contours (roughly
       circular, within an expected size range).
    3. Group bubbles into question rows by y-position (and into column
       blocks by x-position first, if the sheet has multiple side-by-side
       question columns).
    4. Within each row, sort bubbles left-to-right (-> A, B, C, D...) and
       measure how "filled" each one is (fraction of dark pixels inside its
       contour). The clearly-darkest bubble is the marked answer; otherwise
       the question is flagged unanswered/ambiguous for manual review.

This is a general-purpose detector, not tuned to one commercial template.
It works best on a fairly clean, well-lit, evenly-spaced bubble grid.
Always review flagged/uncertain questions before grading -- the UI shows
an annotated debug image and a list of flags for exactly this reason.
"""

import cv2
import numpy as np


def _order_points(pts: np.ndarray) -> np.ndarray:
    """Orders 4 points as top-left, top-right, bottom-right, bottom-left."""
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def _warp_to_sheet(image: np.ndarray) -> np.ndarray:
    """Finds the largest 4-sided contour (the sheet) and warps it to a flat
    top-down view. Falls back to the original image if no confident
    quadrilateral is found (e.g. the sheet already fills the frame)."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blurred, 50, 150)
    contours, _ = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]

    sheet_contour = None
    for c in contours:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4 and cv2.contourArea(approx) > 0.3 * image.shape[0] * image.shape[1]:
            sheet_contour = approx
            break

    if sheet_contour is None:
        return image

    pts = sheet_contour.reshape(4, 2).astype("float32")
    rect = _order_points(pts)
    (tl, tr, br, bl) = rect

    max_width = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    max_height = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    if max_width < 10 or max_height < 10:
        return image

    dst = np.array([[0, 0], [max_width - 1, 0], [max_width - 1, max_height - 1],
                     [0, max_height - 1]], dtype="float32")
    M = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image, M, (max_width, max_height))


def _find_bubble_contours(thresh_image: np.ndarray) -> list:
    """Finds near-circular contours within a plausible bubble size range.
    Uses RETR_EXTERNAL (outer contours only) to avoid double-counting each
    bubble via its nested inner/outer edge contours."""
    contours, _ = cv2.findContours(thresh_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bubbles = []
    img_area = thresh_image.shape[0] * thresh_image.shape[1]
    for c in contours:
        area = cv2.contourArea(c)
        if area < img_area * 0.0002 or area > img_area * 0.01:
            continue
        x, y, w, h = cv2.boundingRect(c)
        aspect_ratio = w / float(h) if h else 0
        if 0.6 <= aspect_ratio <= 1.4:
            bubbles.append({"contour": c, "x": x, "y": y, "w": w, "h": h,
                             "cx": x + w / 2.0, "cy": y + h / 2.0})
    return bubbles


def _cluster_1d(values: list, min_gap: float) -> list:
    """Groups sorted 1D positions into clusters, starting a new cluster
    whenever consecutive values differ by more than min_gap (an absolute
    pixel distance, not a ratio -- values within one row/column typically
    share the *same* coordinate, which breaks ratio/median-based gap
    detection when many diffs are exactly zero)."""
    if not values:
        return []
    values = sorted(values)
    clusters = [[values[0]]]
    for i in range(1, len(values)):
        if values[i] - values[i - 1] > min_gap:
            clusters.append([])
        clusters[-1].append(values[i])
    return clusters


def detect_bubble_answers(image_bytes: bytes, num_questions: int, num_choices: int = 4,
                           num_columns: int = 1, fill_threshold: float = 0.35,
                           ambiguity_margin: float = 0.12) -> dict:
    """
    Detects marked answers on a bubble sheet.

    Returns:
        {
          "answers": {question_number: "A"/"B"/... or None},
          "flags": {question_number: "unanswered"|"ambiguous"|"row_mismatch"},
          "num_detected_rows": int,
          "debug_image": np.ndarray (BGR, annotated with detected marks),
        }
    """
    file_arr = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(file_arr, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode image.")

    warped = _warp_to_sheet(image)
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY_INV, 25, 10)

    bubbles = _find_bubble_contours(thresh)
    debug_image = warped.copy()

    if not bubbles:
        return {"answers": {}, "flags": {}, "num_detected_rows": 0, "debug_image": debug_image}

    # Derive an absolute clustering gap from the actual detected bubble size,
    # so this adapts to any photo resolution.
    avg_bubble_size = float(np.mean([max(b["w"], b["h"]) for b in bubbles]))
    row_gap = avg_bubble_size * 1.5      # gap that separates one question row from the next
    fine_col_gap = avg_bubble_size * 0.8  # gap that separates individual A/B/C/D bubble columns

    # --- Two-level column detection ---
    # Level 1: find each individual bubble-column's x position (e.g. all the
    # "A" bubbles share one column, all "B" bubbles another, etc.) -- this
    # naturally yields num_columns * num_choices fine columns.
    xs_sorted = sorted(b["cx"] for b in bubbles)
    fine_clusters = _cluster_1d(xs_sorted, fine_col_gap)
    fine_centers = [float(np.mean(c)) for c in fine_clusters]

    def nearest_fine_idx(cx):
        return min(range(len(fine_centers)), key=lambda i: abs(fine_centers[i] - cx))

    # Level 2: group those fine columns into num_columns question-blocks by
    # finding the (num_columns - 1) largest gaps *between* fine columns --
    # much bigger than the small gaps between choices within one block.
    if num_columns > 1 and len(fine_centers) > num_columns:
        gaps = [fine_centers[i + 1] - fine_centers[i] for i in range(len(fine_centers) - 1)]
        boundary_gap_idxs = sorted(sorted(range(len(gaps)), key=lambda i: gaps[i], reverse=True)[:num_columns - 1])
        blocks, start = [], 0
        for bi in boundary_gap_idxs:
            blocks.append(list(range(start, bi + 1)))
            start = bi + 1
        blocks.append(list(range(start, len(fine_centers))))
    else:
        blocks = [list(range(len(fine_centers)))]

    fine_to_block = {fi: block_i for block_i, fine_idxs in enumerate(blocks) for fi in fine_idxs}
    fine_to_choice = {fi: choice_i for fine_idxs in blocks for choice_i, fi in enumerate(fine_idxs)}

    for b in bubbles:
        fi = nearest_fine_idx(b["cx"])
        b["block_idx"] = fine_to_block.get(fi, 0)
        b["choice_idx"] = fine_to_choice.get(fi, 0)

    columns = {i: [] for i in range(len(blocks))}
    for b in bubbles:
        columns[b["block_idx"]].append(b)

    answers, flags = {}, {}
    q_counter = 1
    total_rows_detected = 0

    for col_i in sorted(columns.keys()):
        col_bubbles = columns[col_i]
        if not col_bubbles:
            continue
        ys = sorted(b["cy"] for b in col_bubbles)
        row_clusters_y = _cluster_1d(ys, row_gap)
        row_clusters_y.sort(key=lambda c: min(c))
        total_rows_detected += len(row_clusters_y)

        for row_ys in row_clusters_y:
            if q_counter > num_questions:
                break
            row_bubbles = [b for b in col_bubbles if b["cy"] in row_ys]
            row_bubbles.sort(key=lambda b: b["choice_idx"])

            if len(row_bubbles) != num_choices:
                flags[q_counter] = "row_mismatch"

            fill_fractions = []
            for b in row_bubbles:
                mask = np.zeros(thresh.shape, dtype=np.uint8)
                cv2.drawContours(mask, [b["contour"]], -1, 255, -1)
                # Erode slightly so a bubble's own outline stroke (present even
                # when empty) isn't miscounted as "fill" -- only the interior
                # of the bubble should count.
                kernel = np.ones((3, 3), np.uint8)
                mask = cv2.erode(mask, kernel, iterations=2)
                filled_pixels = cv2.countNonZero(cv2.bitwise_and(thresh, thresh, mask=mask))
                total_pixels = cv2.countNonZero(mask)
                fill_fractions.append(filled_pixels / total_pixels if total_pixels else 0.0)

            if not fill_fractions or max(fill_fractions) < fill_threshold:
                answers[q_counter] = None
                flags[q_counter] = "unanswered"
            else:
                sorted_fracs = sorted(fill_fractions, reverse=True)
                if len(sorted_fracs) > 1 and (sorted_fracs[0] - sorted_fracs[1]) < ambiguity_margin:
                    flags[q_counter] = "ambiguous"
                best_idx = fill_fractions.index(max(fill_fractions))
                answers[q_counter] = chr(ord("A") + best_idx)
                cv2.drawContours(debug_image, [row_bubbles[best_idx]["contour"]], -1, (0, 255, 0), 3)

            q_counter += 1

    return {
        "answers": answers,
        "flags": flags,
        "num_detected_rows": total_rows_detected,
        "debug_image": debug_image,
    }


def answers_to_text(answers: dict) -> str:
    """Converts {question: answer} into 'N. X' lines -- the same format
    mcq_grader.parse_answers expects, so OMR output flows straight into
    the existing grading pipeline."""
    lines = []
    for q in sorted(answers.keys()):
        ans = answers[q]
        if ans:
            lines.append(f"{q}. {ans}")
    return "\n".join(lines)
