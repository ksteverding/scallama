#!/usr/bin/env python3
# charts.py : draws the README's card chart, for a light and a dark page, into
#   docs/images/cards-{light,dark}.svg, and prints the sentence the README says of it,
#   from CARDS. Change the figures here when they change in docs/tested.md, then run
#   from the repository's root:
#   python3 tools/measure/charts.py
from pathlib import Path

# llama3.2:1b on a card that has worked for 45 s, tokens a second in total with one and with
# four requests: (card, one, four), the mean of two rounds on one rented host, as in the card
# table of docs/tested.md (21 December 2026, release candidate 16). A fourth entry names the
# power limit of a host that ran the card below its own: no host at the full limit was on offer.
CARDS = [
    ("Quadro P2000", 80.5, 192.2),
    ("GTX 1660", 116.0, 427.5),
    ("Quadro P4000", 127.3, 310.0),
    ("GTX 1070", 130.3, 339.9, "130 W of 150"),
    ("Tesla T4", 154.9, 412.6),
    ("L4", 167.7, 581.0),
    ("GTX 1660 Ti", 168.6, 511.3),
    ("RTX 4060", 169.9, 599.4),
    ("RTX A2000", 176.0, 577.6),
    ("GTX 1660 Super", 184.0, 488.5),
    ("RTX 4060 Ti", 189.8, 683.8),
    ("RTX 2060", 200.9, 604.8, "130 W of 160"),
    ("GTX 1080 Ti", 203.0, 554.1),
    ("RTX 3060", 219.8, 735.5),
    ("Tesla P100", 223.2, 575.7),
    ("RTX 2060 Super", 245.3, 641.0),
    ("RTX 2070", 249.2, 682.8),
    ("RTX A4000", 251.9, 759.4),
    ("RTX 3060 Ti", 255.3, 833.0),
    ("RTX 5060", 264.1, 911.1),
    ("RTX 3070", 272.3, 928.1),
    ("RTX 5060 Ti", 277.8, 892.2),
    ("A10", 292.2, 881.2),
    ("RTX 4070", 296.8, 969.5),
    ("RTX 2080 Ti", 317.7, 985.2),
    ("TITAN RTX", 318.6, 927.8, "180 W of 280"),
    ("RTX A5000", 362.6, 1148.9),
    ("Tesla V100", 385.9, 1121.6),
    ("RTX 3080", 395.2, 1161.1),
    ("RTX 5070", 408.9, 1448.9),
    ("RTX 4080", 419.3, 1436.3),
    ("RTX 3090", 449.2, 1365.5),
    ("RTX 3080 Ti", 481.6, 1472.2),
    ("RTX 5070 Ti", 516.1, 1826.9),
    ("RTX 5080", 534.2, 1801.7),
    ("A100", 539.0, 1328.2),
    ("RTX 4090", 561.7, 1671.9),
    ("RTX 5090", 818.1, 2846.9),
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
    left, right, top, pitch, high = 124, 610, 44, 22, 13
    most = max(3000, -(-int(max(card[2] for card in CARDS)) // 500) * 500)
    scale = (right - left) / most
    bottom = top + pitch * len(CARDS)
    out = [legend(t, left, 18, [(t["ours"], "one request"), (t["tint"], "four requests at once, in total")])]
    for tick in range(0, most + 1, 500):
        x = left + tick * scale
        out.append(f'<line x1="{x:.1f}" y1="{top - 8}" x2="{x:.1f}" y2="{bottom - 4}" stroke="{t["grid"]}"/>')
        out.append(text(x, bottom + 12, f"{tick:,}", t["soft"], 12, "middle"))
    out.append(text(right, bottom + 32, "llama3.2:1b, tokens a second, on a rented card at work (21 December 2026)", t["soft"], 12, "end"))
    limited = any(len(card) > 3 for card in CARDS)
    if limited:
        out.append(text(right, bottom + 50, "* the host ran the card below its own power limit (docs/tested.md names it)", t["soft"], 12, "end"))
    for row, (card, one, four, *limit) in enumerate(CARDS):
        y = top + row * pitch
        out.append(text(left - 10, y + high - 2, card + (" *" if limit else ""), t["ink"], 13, "end"))
        out.append(bar(left, y, four * scale, high, t["tint"]))
        out.append(bar(left, y, one * scale, high, t["ours"]))
        out.append(text(left + four * scale + 6, y + high - 2, f"{one:.0f} · {four:,.0f}", t["soft"], 12))
    return svg(720, bottom + (60 if limited else 42), cards_sentence(), "".join(out))


def article(name):
    """'an' before a name that is spoken letter by letter from a vowel sound (RTX, A100, L4)."""
    return "an" if name.split()[0] in ("RTX", "A10", "A100", "L4") else "a"


def cards_sentence():
    one = sorted(CARDS, key=lambda c: c[1])
    slow, fast = one[0], one[-1]
    return (f"llama3.2:1b on {len(CARDS)} cards, from {slow[1]:.0f} tokens a second on {article(slow[0])} {slow[0]} to "
            f"{fast[1]:.0f} on {article(fast[0])} {fast[0]} with one request")


if __name__ == "__main__":
    images = Path("docs/images")
    images.mkdir(parents=True, exist_ok=True)
    for name, theme in THEMES.items():
        (images / f"cards-{name}.svg").write_text(cards(theme))
    print(cards_sentence())
