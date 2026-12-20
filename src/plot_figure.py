"""Figure for the toy demo (toy illustration on synthetic data).

Inspired by Gou et al., RemoteANN (arXiv:2610.25172). Uses matplotlib with
the Agg backend when it is installed. If it is missing or fails, a small
standard-library PNG writer draws the same two panels in black and white, so
the demo never stops on a missing package. Output is 900 x 600 px.
"""
import math
import struct
import zlib

# 5x7 bitmap font for the fallback renderer (each row is 5 bits).
FONT = {
    "A": (0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11), "B": (0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E),
    "C": (0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E), "D": (0x1E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1E),
    "E": (0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F), "F": (0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10),
    "G": (0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F), "H": (0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11),
    "I": (0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E), "J": (0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C),
    "K": (0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11), "L": (0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F),
    "M": (0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11), "N": (0x11, 0x11, 0x19, 0x15, 0x13, 0x11, 0x11),
    "O": (0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E), "P": (0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10),
    "Q": (0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D), "R": (0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11),
    "S": (0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E), "T": (0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04),
    "U": (0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E), "V": (0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04),
    "W": (0x11, 0x11, 0x11, 0x15, 0x15, 0x15, 0x0A), "X": (0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11),
    "Y": (0x11, 0x11, 0x11, 0x0A, 0x04, 0x04, 0x04), "Z": (0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F),
    "0": (0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E), "1": (0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E),
    "2": (0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F), "3": (0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E),
    "4": (0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02), "5": (0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E),
    "6": (0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E), "7": (0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08),
    "8": (0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E), "9": (0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C),
    " ": (0, 0, 0, 0, 0, 0, 0), "-": (0, 0, 0, 0x1F, 0, 0, 0), "=": (0, 0, 0x1F, 0, 0x1F, 0, 0),
    ".": (0, 0, 0, 0, 0, 0x0C, 0x0C), ",": (0, 0, 0, 0, 0x0C, 0x04, 0x08),
    "(": (0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02), ")": (0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08),
    "/": (0, 0x01, 0x02, 0x04, 0x08, 0x10, 0),
}


def _tw(s, scale=1):
    """Pixel width of a string in the bitmap font."""
    return max(len(s) * 6 * scale - scale, 0)


class _Canvas:
    """Grayscale pixel buffer with lines, markers and bitmap text."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.px = bytearray([255]) * (w * h)

    def dot(self, x, y, v=0):
        if 0 <= x < self.w and 0 <= y < self.h:
            self.px[y * self.w + x] = v

    def line(self, x0, y0, x1, y1, v=0, dash=0, width=1):
        n = int(max(abs(x1 - x0), abs(y1 - y0), 1))
        for t in range(n + 1):
            if dash and (t // dash) % 2 == 1:
                continue
            xi = int(round(x0 + (x1 - x0) * t / n))
            yi = int(round(y0 + (y1 - y0) * t / n))
            for k in range(width):
                self.dot(xi, yi + k, v)

    def marker(self, x, y, kind):
        x, y = int(round(x)), int(round(y))
        for a in range(-3, 4):
            for b in range(-3, 4):
                edge = abs(a) == 3 or abs(b) == 3
                if kind == "dot" or edge:
                    self.dot(x + a, y + b, 0)
                else:
                    self.dot(x + a, y + b, 255)

    def text(self, x, y, s, scale=1, v=0, vertical=False):
        """Draw text. vertical=True runs upward from (x, y)."""
        for n, ch in enumerate(s.upper()):
            rows = FONT.get(ch, FONT[" "])
            for r, bits in enumerate(rows):
                for c in range(5):
                    if (bits >> (4 - c)) & 1:
                        for a in range(scale):
                            for b in range(scale):
                                gx = n * 6 * scale + c * scale + a
                                gy = r * scale + b
                                if vertical:
                                    self.dot(x + gy, y - gx, v)
                                else:
                                    self.dot(x + gx, y + gy, v)

    def text_center(self, cx, y, s, scale=1):
        self.text(int(cx - _tw(s, scale) / 2), y, s, scale)


def _write_png(path, w, h, px):
    """Write an 8-bit grayscale PNG with zlib and struct only."""
    raw = bytearray()
    for y in range(h):
        raw.append(0)
        raw.extend(px[y * w:(y + 1) * w])

    def chunk(tag, data):
        body = struct.pack(">I", len(data)) + tag + data
        return body + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
                + chunk(b"IDAT", zlib.compress(bytes(raw), 9)) + chunk(b"IEND", b""))


def _nice_step(maxv):
    """Tick step of 1, 2 or 5 times a power of ten, about 5 ticks."""
    if maxv <= 0:
        return 1.0
    raw = maxv / 5.0
    mag = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 5, 10):
        if m * mag >= raw:
            return m * mag
    return 10 * mag


def _fmt(v):
    return str(int(round(v))) if abs(v - round(v)) < 1e-9 else "%.1f" % v


def _fallback(path, gaps, series, whole, title):
    """Two panels (requests, KB) drawn without matplotlib."""
    cv = _Canvas(900, 600)
    cv.text_center(450, 18, title, 2)
    styles = [(0, "dot"), (6, "box")]
    labels = ["REQUESTS PER QUERY", "KB FETCHED PER QUERY"]
    for idx in (0, 1):
        x0, y0, pw, ph = 100 + idx * 450, 70, 320, 410
        ref = whole[idx]
        vmax = max([v for s in series.values() for v in s[idx]] + [ref])
        step = _nice_step(vmax)
        top = step * math.ceil(vmax * 1.05 / step)

        def px_x(i):
            return x0 + pw * (i + 0.5) / len(gaps)

        def px_y(v):
            return y0 + ph - ph * v / top

        cv.line(x0, y0, x0, y0 + ph)
        cv.line(x0, y0 + ph, x0 + pw, y0 + ph)
        for k in range(int(round(top / step)) + 1):
            yy = px_y(k * step)
            cv.line(x0 - 4, yy, x0, yy)
            lab = _fmt(k * step)
            cv.text(x0 - 8 - _tw(lab), int(yy) - 3, lab)
        for i, g in enumerate(gaps):
            xx = px_x(i)
            cv.line(xx, y0 + ph, xx, y0 + ph + 4)
            cv.text(int(xx - _tw(str(g)) / 2), y0 + ph + 8, str(g))
        cv.text_center(x0 + pw // 2, y0 + ph + 24, "MERGE GAP (RECORDS)")
        cv.text(x0 - 62, int(y0 + ph / 2 + _tw(labels[idx]) / 2), labels[idx], vertical=True)
        cv.line(x0, px_y(ref), x0 + pw, px_y(ref), v=120, dash=2)
        for (_, s), (dash, mk) in zip(series.items(), styles):
            pts = [(px_x(i), px_y(v)) for i, v in enumerate(s[idx])]
            for a, b in zip(pts, pts[1:]):
                cv.line(a[0], a[1], b[0], b[1], dash=dash, width=2)
            for p in pts:
                cv.marker(p[0], p[1], mk)
    lx = 100
    for (label, _), (dash, mk) in zip(series.items(), styles):
        cv.line(lx, 563, lx + 30, 563, dash=dash, width=2)
        cv.marker(lx + 15, 563, mk)
        cv.text(lx + 40, 560, label)
        lx += 230
    cv.line(lx, 563, lx + 30, 563, v=120, dash=2)
    cv.text(lx + 40, 560, "WHOLE PROBED LISTS")
    _write_png(path, cv.w, cv.h, cv.px)


def _with_matplotlib(path, gaps, series, whole, title):
    """Same two panels with matplotlib (Agg backend)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = list(range(len(gaps)))
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 5.0), dpi=120)
    styles = [("-", "o", "black"), ("--", "s", "white")]
    for (label, s), (ls, mk, face) in zip(series.items(), styles):
        for idx in (0, 1):
            axes[idx].plot(x, s[idx], color="black", linestyle=ls, marker=mk,
                           markerfacecolor=face, label=label)
    ylabels = ["requests per query", "KB fetched per query"]
    for idx in (0, 1):
        ax = axes[idx]
        ax.axhline(whole[idx], color="gray", linestyle=":", label="whole probed lists")
        ax.set_xticks(x)
        ax.set_xticklabels([str(g) for g in gaps])
        ax.set_xlabel("merge gap (records)")
        ax.set_ylabel(ylabels[idx])
        ax.set_ylim(bottom=0)
    axes[0].legend(fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_figure(path, gaps, series, whole, title):
    """Draw the figure. Returns which renderer was used."""
    try:
        _with_matplotlib(path, gaps, series, whole, title)
        return "matplotlib"
    except Exception:
        _fallback(path, gaps, series, whole, title)
        return "the built-in PNG writer"
