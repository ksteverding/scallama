#!/usr/bin/env python3
# charts.py : draws the README's card chart, for a light and a dark page, into
#   docs/images/cards-{light,dark}.svg, and prints the sentence the README says of it,
#   from CARDS. Change the figures here when they change in docs/tested.md, then run
#   from the repository's root:
#   python3 tools/measure/charts.py
from pathlib import Path

# llama3.2:1b on a card that has worked for 45 s, tokens a second in total with one and with
# four requests: (card, wave, one, four). One host of each card, the newest wave that measured
# it, the mean of its two rounds. scallama's own figures: they stand whatever Ollama did there.
CARDS = [
    ("Quadro P2000", "5b", 77.0, 186.4),
    ("GTX 1660", "5c", 110.8, 409.0),
    ("GTX 1650", "5c", 113.3, 277.9),
    ("Quadro P4000", "5", 115.0, 250.2),
    ("GTX 1070", "5b", 127.9, 328.8),
    ("Tesla T4", "5c", 138.1, 383.6),
    ("GTX 1660 Super", "5", 141.8, 393.1),
    ("RTX A2000", "5c", 167.6, 550.0),
    ("RTX 2060", "5", 169.1, 590.0),
    ("RTX 4060", "5b", 169.7, 620.0),
    ("RTX 3060 Ti", "5", 171.0, 616.0),
    ("L4", "5b", 172.6, 568.2),
    ("Tesla P100", "5", 178.7, 546.7),
    ("RTX 4060 Ti", "5", 178.8, 647.0),
    ("GTX 1080 Ti", "5", 190.8, 544.0),
    ("RTX 2060 Super", "5", 211.8, 585.9),
    ("RTX 3060", "5b", 218.9, 732.7),
    ("RTX A4000", "5b", 219.4, 726.7),
    ("RTX 2070", "5b", 220.6, 615.7),
    ("RTX 3070", "5", 241.1, 656.7),
    ("RTX 2080 Ti", "5b", 243.8, 710.3),
    ("RTX 5060", "5b", 255.7, 903.4),
    ("RTX 5060 Ti", "5b", 265.9, 919.2),
    ("A10", "5", 283.4, 829.7),
    ("RTX 4070", "5b", 297.6, 1011.8),
    ("TITAN RTX", "5", 314.2, 966.2),
    ("Tesla V100", "5b", 336.7, 984.6),
    ("RTX A5000", "5c", 379.9, 1085.6),
    ("RTX 5070", "5", 386.5, 1350.9),
    ("RTX 3080 Ti", "5c", 400.7, 1226.1),
    ("RTX 3080", "5c", 407.8, 1310.9),
    ("RTX 4080", "5c", 409.5, 1454.8),
    ("RTX 3090", "5", 454.4, 1427.6),
    ("RTX 5070 Ti", "5b", 501.1, 1804.5),
    ("RTX 5080", "5c", 504.5, 1744.8),
    ("RTX 4090", "5b", 544.6, 1893.6),
    ("RTX 5090", "5", 799.3, 2777.6),
]

THEMES = {
    "light": dict(ink="#0b0b0b", soft="#52514e", grid="#e4e3df", page="#ffffff", ours="#eb6834", tint="#f7c9b6"),
    "dark": dict(ink="#f0efec", soft="#c3c2b7", grid="#3a3a37", page="#0d1117", ours="#d95926", tint="#6e3520"),
}
FONT = "system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"


def text(x, y, s, fill, size=13, anchor="start", weight="400"):
    return f'<text x="{x:.1f}" y="{y:.1f}" fill="{fill}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{s}</text>'


def legend(t, x, y, entries):
    out = []
    for colour, label in entries:
        out.append(f'<rect x="{x}" y="{y - 10}" width="12" height="12" rx="3" fill="{colour}"/>')
        out.append(text(x + 18, y, label, t["ink"]))
        x += 34 + 7.2 * len(label)
    return "".join(out)


def bar(x, y, w, h, colour):
    """A bar from x to the right (w > 0) or to the left, its far end rounded."""
    r, d = min(4, abs(w)), 1 if w > 0 else -1
    return (f'<path d="M{x:.1f},{y} h{w - d * r:.1f} a{r},{r} 0 0 {1 if d > 0 else 0} {d * r},{r} v{h - 2 * r} '
            f'a{r},{r} 0 0 {1 if d > 0 else 0} {-d * r},{r} h{-(w - d * r):.1f} z" fill="{colour}"/>')


def svg(width, height, label, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" '
            f'height="{height}" font-family="{FONT}" role="img" aria-label="{label}">{body}</svg>\n')


def cards(t):
    left, right, top, pitch, high, most = 124, 610, 44, 22, 13, 3000
    scale = (right - left) / most
    bottom = top + pitch * len(CARDS)
    out = [legend(t, left, 18, [(t["ours"], "one request"), (t["tint"], "four requests at once, in total")])]
    for tick in range(0, most + 1, 500):
        x = left + tick * scale
        out.append(f'<line x1="{x:.1f}" y1="{top - 8}" x2="{x:.1f}" y2="{bottom - 4}" stroke="{t["grid"]}"/>')
        out.append(text(x, bottom + 12, f"{tick:,}", t["soft"], 12, "middle"))
    out.append(text(right, bottom + 32, "llama3.2:1b, tokens a second, on a rented card at work (22 and 23 November 2026)", t["soft"], 12, "end"))
    for row, (card, _, one, four) in enumerate(CARDS):
        y = top + row * pitch
        out.append(text(left - 10, y + high - 2, card, t["ink"], 13, "end"))
        out.append(bar(left, y, four * scale, high, t["tint"]))
        out.append(bar(left, y, one * scale, high, t["ours"]))
        out.append(text(left + four * scale + 6, y + high - 2, f"{one:.0f} · {four:,.0f}", t["soft"], 12))
    return svg(720, bottom + 42, cards_sentence(), "".join(out))


def cards_sentence():
    one = sorted(CARDS, key=lambda c: c[2])
    return (f"llama3.2:1b on {len(CARDS)} cards, from {one[0][2]:.0f} tokens a second on a {one[0][0]} to "
            f"{one[-1][2]:.0f} on an {one[-1][0]} with one request")


if __name__ == "__main__":
    images = Path("docs/images")
    images.mkdir(parents=True, exist_ok=True)
    for name, theme in THEMES.items():
        (images / f"cards-{name}.svg").write_text(cards(theme))
    print(cards_sentence())
