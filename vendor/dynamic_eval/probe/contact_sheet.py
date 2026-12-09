from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image, ImageDraw, ImageFont


_FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
]


def font(sz: int = 12):
    for path in _FONT_CANDIDATES:
        if os.path.isfile(path):
            try:
                return ImageFont.truetype(path, sz)
            except Exception:
                continue
    return ImageFont.load_default()


def save_contact_sheet(
    out_dir: Path,
    thumbs: List[Image.Image],
    series: List[Dict[str, Any]],
    energies: List[float],
    *,
    phase: str,
    fps: Dict[str, Any],
    text_stability: Dict[str, Any],
    filename: str = "contact_sheet.png",
    subtitle: str = "No-interaction timeline (left to right): launch/settle/sustained motion + text stability",
) -> None:
    if not thumbs:
        return
    tw, th = thumbs[0].size
    cols = 7
    rows = (len(thumbs) + cols - 1) // cols
    pad, top = 10, 64
    width = cols * (tw + pad) + pad
    height = top + rows * (th + 24) + 110
    img = Image.new("RGB", (width, height), (16, 18, 22))
    d = ImageDraw.Draw(img)
    d.text(
        (pad, 10),
        f"phase={phase}  fps={fps.get('fps')}  text_stable={text_stability.get('text_stable')}  "
        f"jitter_elems={text_stability.get('n_jittering')}  "
        f"max_jit={text_stability.get('max_jitter_px')}px  CLS={text_stability.get('layout_shift_cls')}",
        font=font(14),
        fill=(230, 235, 240),
    )
    d.text(
        (pad, 34),
        subtitle,
        font=font(12),
        fill=(150, 160, 170),
    )
    for i, thumb in enumerate(thumbs):
        r, c = divmod(i, cols)
        x = pad + c * (tw + pad)
        y = top + r * (th + 24)
        img.paste(thumb, (x, y))
        d.text(
            (x, y + th + 2),
            f"{round(series[i].get('t', 0))}ms len={series[i].get('textLen', 0)}",
            font=font(10),
            fill=(140, 150, 160),
        )
    cy = top + rows * (th + 24)
    d.text((pad, cy), "motion energy:", font=font(12), fill=(150, 160, 170))
    if energies:
        emax = max(max(energies), 1e-4)
        n = len(energies)
        px = (width - 2 * pad) / max(n - 1, 1)
        pts = [
            (pad + i * px, cy + 90 - 8 - (energies[i] / emax) * 70)
            for i in range(n)
        ]
        d.line(pts, fill=(90, 180, 255), width=2)
        d.text((width - 120, cy), f"max={emax:.4f}", font=font(10), fill=(150, 160, 170))
    img.save(out_dir / filename)
