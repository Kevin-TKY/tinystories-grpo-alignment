"""Regenerate the GitHub illustrations using the exported measurements."""

from html import escape
from statistics import mean, pstdev

from analyze_results import RESULTS, analyze, read

ASSETS = RESULTS.parent / "assets"
INK, MUTED, SEA, BLUE = "#132f43", "#455f73", "#00766a", "#4256b5"


def label(x, y, text, size=18, color=INK, weight=400, anchor="start"):
    return (
        f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
        f'font-weight="{weight}" text-anchor="{anchor}">{escape(str(text))}</text>'
    )


def box(x, y, width, height, color, r=4):
    return (
        f'<rect x="{x}" y="{y}" width="{width:g}" height="{height}" '
        f'rx="{r}" fill="{color}"/>'
    )


def save(name, title, desc, height, elements):
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="980" height="{height}" '
        f'viewBox="0 0 980 {height}" role="img" aria-labelledby="title desc">',
        f'<title id="title">{escape(title)}</title><desc id="desc">{escape(desc)}</desc>',
        '<g font-family="DejaVu Sans, Arial, sans-serif">',
        box(0, 0, 980, height, "#f6f9fc", 16),
        label(32, 46, title, 26, INK, 700),
        *elements,
        "</g></svg>",
    ]
    ASSETS.mkdir(exist_ok=True)
    (ASSETS / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def comparison(rows):
    labels = (
        "Pretrained",
        "Sparse · clip",
        "Sparse · no clip",
        "Dense · clip",
        "Dense · no clip",
    )
    elements = [
        label(
            32,
            78,
            "Seed 17   /   25 completions per opener   /   Same evaluation prompts before and after training",
            16,
            MUTED,
        ),
        label(32, 128, "Policy", 17, MUTED, 700),
        label(246, 128, "All three openers", 18, SEA, 700),
        label(622, 128, "Held out · “Late one night”", 18, BLUE, 700),
        box(30, 144, 918, 1, "#cad9e6"),
    ]
    for i, (name, row) in enumerate(zip(labels, rows.values(), strict=True)):
        y = 182 + i * 52
        if i == 3:
            elements.append(box(16, y - 31, 948, 46, "#deefed", 8))
        weight = 700 if i == 3 else 400
        elements.append(label(32, y, name, 19, INK, weight))
        for x, color, prefix in [(246, SEA, ""), (622, BLUE, "held_")]:
            hits, n = row[prefix + "hits"], row[prefix + "total"]
            elements.extend(
                [
                    box(x, y - 16, 208, 18, "#dde5ee"),
                    box(x, y - 16, 208 * hits / n, 18, color),
                    label(x + 227, y, f"{hits}/{n}", 19, INK, weight),
                ]
            )
    save(
        "mentions.svg",
        "How often does a story mention a bear?",
        "Counts out of 75 total stories and the subset of 25 with the held-out opener.",
        428,
        elements,
    )


def contrast(probe):
    row = probe["groups"][0]
    dense = row["dense"][:4]
    if row["draw_seed"] != 85 or any(row["sparse"][:4]):
        raise ValueError("The worked example requires the original first group")
    advantages = [(r - mean(dense)) / (pstdev(dense) + 1e-4) for r in dense]
    elements = [
        label(
            32,
            79,
            "“Once upon a time”   /   First four completions of draw 85   /   None contains bear or bears",
            16,
            MUTED,
        ),
        box(28, 109, 158, 228, "#e9eff5", 10),
        box(198, 109, 346, 228, "#e8edff", 10),
        box(556, 109, 396, 228, "#e0f3ef", 10),
        label(107, 146, "Story", 19, INK, 700, "middle"),
        label(371, 144, "Sparse reward", 20, BLUE, 700, "middle"),
        label(754, 144, "Dense reward", 20, SEA, 700, "middle"),
    ]
    for x, heading in [
        (280, "Match"),
        (455, "Advantage"),
        (648, "Cosine"),
        (849, "Advantage"),
    ]:
        elements.append(label(x, 176, heading, 16, MUTED, 400, "middle"))
    for i, (reward, advantage) in enumerate(zip(dense, advantages, strict=True)):
        y = 211 + i * 35
        color = SEA if advantage > 0 else "#a14420"
        for x, val, col in [
            (107, "ABCD"[i], INK),
            (280, "0", BLUE),
            (455, "0", BLUE),
            (648, f"{reward:.3f}", INK),
            (849, f"{advantage:+.2f}", color),
        ]:
            elements.append(label(x, y, val, 20, col, 700, "middle"))
        for x in (364, 743):
            elements.append(label(x, y, "→", 21, MUTED, 400, "middle"))
    elements.extend(
        [
            label(371, 374, "All four scores tie", 18, BLUE, 700, "middle"),
            label(754, 374, "Scores differ within the group", 18, SEA, 700, "middle"),
            label(
                32,
                417,
                "Advantages are computed before rounding. Training uses groups of 16.",
                16,
                MUTED,
            ),
        ]
    )
    save(
        "advantages.svg",
        "How the same four stories give different learning signals",
        "Binary rewards tie at zero. Cosine scores vary, so group normalization produces positive and negative advantages.",
        440,
        elements,
    )


if __name__ == "__main__":
    comparison(analyze())
    contrast(read(RESULTS / "signal.json"))
