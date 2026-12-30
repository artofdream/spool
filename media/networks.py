"""Animated routing diagrams drawn directly from node positions and message paths."""

import math

from PIL import Image, ImageDraw

BLUE = "#1678eb"
VIOLET = "#7139eb"
TEAL = "#008c7a"


def diagram(index, time):
    """Project a peer network, a delegation tree, or three paired exchanges."""
    scale = 3
    width, height = 480, 272
    image = Image.new("RGB", (width * scale, height * scale), "white")
    brush = ImageDraw.Draw(image)

    def disk(x, y, radius, color):
        brush.ellipse(
            tuple(
                round(v * scale)
                for v in (x - radius, y - radius, x + radius, y + radius)
            ),
            fill=color,
        )

    def link(a, b, phase, tint, bend=0):
        def point(u):
            return (
                a[0] + (b[0] - a[0]) * u,
                a[1] + (b[1] - a[1]) * u + bend * math.sin(math.pi * u),
            )

        def stroke(lo, hi, color, weight):
            path = [point(lo + (hi - lo) * i / 24) for i in range(25)]
            brush.line(
                [(round(x * scale), round(y * scale)) for x, y in path],
                fill=color,
                width=round(scale * weight),
                joint="curve",
            )

        u = phase % 1
        stroke(0, 1, "#c7d2f5", 2.4)
        stroke(max(0, u - 0.16), u, tint, 3.1)
        disk(*point(u), 6.2, "white")
        disk(*point(u), 4.7, tint)

    def node(x, y, color, radius=11):
        light = {VIOLET: "#eee6ff", BLUE: "#e5f1ff", TEAL: "#dff5f0"}[color]
        disk(x, y, radius * 1.8, light)
        disk(x, y, radius + 2.8, "white")
        disk(x, y, radius, color)

    if index == 0:
        points = []
        for i in range(8):
            angle = math.tau * i / 8 + 0.14 * time
            points.append((240 + 168 * math.cos(angle), 136 + 103 * math.sin(angle)))
        for i, p in enumerate(points):
            color = VIOLET if i % 2 else BLUE
            link(p, points[(i + 1) % 8], time * 1.2 + 0.21 * i, color)
            if i % 2 == 0:
                link(p, points[(i + 3) % 8], time * 0.78 + 0.18 * i, color)
        for i, p in enumerate(points):
            node(*p, VIOLET if i % 2 else BLUE)
    elif index == 1:
        root = (240, 35)
        leads = [(125, 134), (355, 134)]
        workers = [(x + dx, 234) for x, _ in leads for dx in (-78, 0, 78)]
        # Alternate delegation down the tree and the return of reports.
        phase = (time * 0.70) % 2
        up = phase >= 1
        for i, manager in enumerate(leads):
            a, b = (manager, root) if up else (root, manager)
            link(a, b, phase + 0.5 * up, VIOLET)
            for j in range(3):
                worker = workers[3 * i + j]
                a, b = (worker, manager) if up else (manager, worker)
                link(a, b, phase + 0.5 * (not up) + 0.09 * j, TEAL)
        for p in workers:
            node(*p, BLUE, 10)
        for p in leads:
            node(*p, TEAL, 13)
        node(*root, VIOLET, 17)
    else:
        for i in range(3):
            inset = 25 * math.sin(math.pi * i / 2)
            y = 46 + i * 90
            left, right = (80 + inset, y), (400 - inset, y)
            link(left, right, time * 0.89 - 0.14 * i, BLUE, -24)
            link(right, left, time * 0.89 - 0.14 * i + 0.42, VIOLET, 24)
            node(*left, BLUE, 13)
            node(*right, VIOLET, 13)
    return image.resize((width, height), Image.Resampling.LANCZOS)
