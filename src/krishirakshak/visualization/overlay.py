"""OpenCV overlay: masks, boxes, labels, centroids, sizes, spray zone, HUD."""
from __future__ import annotations

import cv2
import numpy as np

# BGR colours per visual state
COLORS = {
    "weed": (0, 0, 255),          # confirmed weed (red)
    "spray": (255, 0, 255),       # active simulated spray target (magenta)
    "crop": (0, 200, 0),          # crop / non-target (green)
    "uncertain": (0, 215, 255),   # uncertain / pending (yellow)
    "other": (200, 200, 200),
}


def state_of(role: str, species: str, decision: str | None, spraying: bool) -> str:
    if spraying:
        return "spray"
    if role == "crop":
        return "crop"
    if decision == "NO_SPRAY" and species not in (None, "UNCERTAIN"):
        return "other"
    if species in (None, "UNCERTAIN") or decision is None:
        return "uncertain"
    return "weed"


def draw_frame(frame, items: list[dict], hud: dict, zone_px=None, mask_alpha=0.4):
    out = frame.copy()
    overlay = out.copy()
    for it in items:
        col = COLORS[it["state"]]
        overlay[it["mask"]] = col
    cv2.addWeighted(overlay, mask_alpha, out, 1 - mask_alpha, 0, out)
    if zone_px is not None and len(zone_px) >= 3:
        cv2.polylines(out, [np.round(zone_px).astype(np.int32)], True, (255, 255, 0), 2, cv2.LINE_AA)
        p = np.round(zone_px[0]).astype(int)
        cv2.putText(out, "SPRAY ZONE", (int(p[0]) + 4, int(p[1]) + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 0), 1, cv2.LINE_AA)
    for it in items:
        col = COLORS[it["state"]]
        x1, y1, x2, y2 = [int(v) for v in it["box"]]
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 3 if it["state"] == "spray" else 2)
        cx, cy = [int(v) for v in it["centroid"]]
        cv2.drawMarker(out, (cx, cy), col, cv2.MARKER_CROSS, 14, 2)
        lines = [f"#{it['tid']} {it['label']} {it['conf']:.2f}"]
        if it.get("size"):
            lines.append(it["size"])
        if it.get("status"):
            lines.append(it["status"])
        y = max(y1 - 6 - 18 * (len(lines) - 1), 14)
        for ln in lines:
            (tw, th), _ = cv2.getTextSize(ln, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(out, (x1, y - th - 4), (x1 + tw + 4, y + 3), (0, 0, 0), -1)
            cv2.putText(out, ln, (x1 + 2, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
            y += 18
    # HUD
    hud_lines = [f"FPS {hud.get('fps', 0):.1f} | seg {hud.get('seg_ms', 0):.0f} ms | cls {hud.get('cls_ms', 0):.0f} ms"
                 f" | e2e {hud.get('e2e_ms', 0):.0f} ms",
                 f"plants {hud.get('n_plants', 0)} | valid targets {hud.get('n_targets', 0)} | "
                 f"sprays {hud.get('n_sprays', 0)}",
                 f"SPRAY SIM: {'ON' if hud.get('spray_enabled') else 'OFF'} | "
                 f"{'CALIBRATED (' + hud.get('loc_mode', '') + ')' if hud.get('calibrated') else 'UNCALIBRATED (pixels)'}"
                 f"{' | PAUSED' if hud.get('paused') else ''}{' | REC' if hud.get('recording') else ''}"]
    if hud.get("warning"):
        hud_lines.append("! " + hud["warning"])
    y = 22
    for ln in hud_lines:
        (tw, th), _ = cv2.getTextSize(ln, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(out, (6, y - th - 6), (14 + tw, y + 6), (0, 0, 0), -1)
        cv2.putText(out, ln, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        y += 26
    legend = [("weed", "weed"), ("spray", "SPRAYING"), ("crop", "crop/non-target"), ("uncertain", "uncertain"),
              ("other", "not targeted")]
    x = 10
    yb = out.shape[0] - 12
    for key, txt in legend:
        cv2.rectangle(out, (x, yb - 12), (x + 14, yb + 2), COLORS[key], -1)
        cv2.putText(out, txt, (x + 18, yb), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        x += 30 + cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0]
    cv2.putText(out, "keys: [p]ause [s]pray-sim [c]apture [r]ecord [q]uit", (out.shape[1] - 440, out.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out
