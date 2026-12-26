"""quads.py <pictures>: 2x2 quads that differ from everything around them, which
is how lost depth tests (HW-2806) look. Run with `uv run --with numpy --with pillow`."""
import sys
import numpy as np
from PIL import Image

for name in sys.argv[1:]:
    p = np.asarray(Image.open(name).convert("RGB")).astype(int)
    h, w = (n // 2 for n in p.shape[:2])
    q = p[: h * 2, : w * 2].reshape(h, 2, w, 2, 3)
    mean, flat = q.mean((1, 3)), np.ptp(q, axis=(1, 3)).max(-1) < 14
    around = np.stack([np.roll(mean, s, a) for a in (0, 1) for s in (1, -1)])
    apart = np.abs(around - mean).max(-1).min(0) > 18
    alike = np.ptp(around, axis=0).max(-1) < 16
    y, x = np.nonzero(flat & apart & alike)
    print(name, len(x), [(int(a) * 2, int(b) * 2) for a, b in zip(x, y)][:8])
