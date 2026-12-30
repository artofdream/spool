"""Render Spool's silent launch film with the recorded NVIDIA results and FFmpeg."""

import argparse
import csv
import ctypes
import io
import json
import math
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

from fontTools.ttLib import TTFont
from PIL import Image, ImageColor, ImageDraw, ImageFont

from media.networks import diagram
from spool.harness import ROOT

MEDIA = ROOT / "media"
W, H, FPS, SECONDS = 1920, 1080, 24, 24
PROTOCOL_START = 2.18
PROTOCOL_DURATION = 4
INK = "#11101e"
VIOLET = "#6734df"
CYAN = "#0469c7"
GREY = "#555d72"


def ease(t, a, b):
    f = min(max((t - a) / (b - a), 0.0), 1.0)
    return f * f * (3 - 2 * f)


def window(t, start, stop, duration=0.55):
    return ease(t, start, start + duration) * (1 - ease(t, stop - duration, stop))


@lru_cache
def font(size, weight=500):
    face = TTFont(ROOT / "web/geist.woff2")
    face.flavor = None
    stream = io.BytesIO()
    face.save(stream)
    stream.seek(0)
    result = ImageFont.truetype(stream, size)
    result.set_variation_by_axes([weight])
    return result


def layer(width, height):
    return Image.new("RGBA", (width, height))


def text(canvas, xy, value, size, weight=500, color=INK, *, tracking=0, center=False):
    draw = ImageDraw.Draw(canvas)
    f = font(size, weight)
    x, y = xy
    if not tracking:
        draw.text(xy, value, font=f, fill=color, anchor="ms" if center else "ls")
        return
    widths = [f.getlength(ch) + tracking for ch in value]
    if center:
        x -= (sum(widths) - tracking) / 2
    for ch, width in zip(value, widths):
        draw.text((round(x), y), ch, font=f, fill=color, anchor="ls")
        x += width


def place(frame, image, x, y, opacity=1):
    if opacity <= 0:
        return
    mask = image.getchannel("A")
    if opacity < 1:
        mask = mask.point(lambda a: a * opacity)
    frame.paste(image, (round(x), round(y)), mask)


@lru_cache
def logo(size):
    # Same three paths and layer order as web/logo.svg, drawn at 4x resolution.
    s = size / 10
    mark = layer(4 * size, 4 * size)
    draw = ImageDraw.Draw(mark)
    for y, color in [(27, "#9065fc"), (20, "#ad8bff"), (13, "#c7adff")]:
        draw.ellipse(
            (3.25 * s, (y - 8.25) * s, 36.75 * s, (y + 8.25) * s),
            outline=color,
            width=round(s * 3.3),
        )
    return mark.rotate(24, resample=Image.Resampling.BICUBIC).resize(
        (size, size), Image.Resampling.LANCZOS
    )


def brand(size):
    im = layer(round(size * 3.65), round(size * 1.25))
    im.alpha_composite(logo(size), (0, 0))
    text(
        im,
        (round(size * 1.09), round(size * 0.785)),
        "Spool",
        round(size * 0.9),
        660,
        tracking=-0.04 * size,
    )
    return im


TEAL = "#007c68"
LIGHT = "#dfe1ea"
HOSTS = (
    ("rtx-pro-6000", "1 × RTX PRO 6000 WS"),
    ("h100", "1 × H100 SXM"),
    ("8xh200", "8 × H200"),
)
MODELS = (("0.6B", CYAN), ("2B", TEAL), ("9B", VIOLET))


def right(im, end, y, value, size, weight=500, color=INK):
    text(im, (end - font(size, weight).getlength(value), y), value, size, weight, color)


def stamp(label):
    im = layer(1040, 76)
    right(im, 1038, 50, label, 29, 580, GREY)
    return im


def pulse_line(frame, x, y, length, color, progress, opacity=1):
    if progress <= 0:
        return
    draw = ImageDraw.Draw(frame)
    color = tuple(round(255 - (255 - v) * opacity) for v in ImageColor.getrgb(color))
    end = x + round(length * progress)
    draw.line((x, y, end, y), fill=color, width=5)
    if progress < 1:
        draw.ellipse((end - 7, y - 7, end + 7, y + 7), fill=color)


def runtime(study):
    minutes, seconds = divmod(study["seconds"], 60)
    return f"{int(minutes)} min {seconds:.1f} s"


def cost(study):
    return f"${study['seconds'] * study['host_usd_per_hour'] / 3600:.2f}"


def metrics(study):
    title, stats, equipment = layer(815, 330), layer(715, 236), layer(748, 74)
    text(title, (0, 177), f"{study['agents']:,}", 186, 595, tracking=-8.4)
    text(
        title,
        (8, 276),
        study["model"].split("/")[-1] + " agents",
        61,
        535,
        VIOLET,
        tracking=-1.75,
    )
    ImageDraw.Draw(equipment).ellipse((2, 29, 19, 46), fill=TEAL)
    text(
        equipment,
        (38, 49),
        f"Peer-to-peer    /    {study['gpus']} × RTX PRO 6000 WS",
        34,
        525,
    )
    ImageDraw.Draw(stats).line((3, 0, 653, 0), fill=LIGHT, width=3)
    for x, value, caption in [
        (0, runtime(study), "Run time"),
        (415, cost(study), "Machine cost"),
    ]:
        text(stats, (x, 78), value, 56, 610, tracking=-1.7)
        text(stats, (x, 132), caption, 35, 470, GREY)
    text(
        stats,
        (0, 208),
        "Prorated host time, excluding setup and transfers.",
        29,
        460,
        GREY,
        tracking=-0.35,
    )
    return title, stats, equipment


def prompt(question):
    heading = layer(1110, 235)
    text(heading, (0, 145), "Ask the", 110, 585, tracking=-4.6)
    text(heading, (406, 145), "swarm.", 110, 585, VIOLET, tracking=-4.6)
    card = layer(956, 294)
    draw = ImageDraw.Draw(card)
    draw.rounded_rectangle(
        (2, 2, 952, 290), radius=32, outline="#c6b2fc", width=3, fill="white"
    )
    text(
        card,
        (43, 72),
        "POLYMARKET    /    NVDA    /    Q4 FY2027",
        26,
        620,
        CYAN,
        tracking=2,
    )
    split = question.index("revenue")
    for i, line in enumerate([question[:split].rstrip(), question[split:]]):
        text(card, (42, 158 + i * 64), line, 46, 545, tracking=-1.25)
    draw.ellipse((830, 166, 914, 250), fill=VIOLET)
    draw.line([(852, 208), (890, 208)], fill="white", width=6)
    draw.line(
        [(872, 188), (892, 208), (872, 228)], fill="white", width=6, joint="curve"
    )
    return heading, card


def author(im, agent, x, y, color):
    ImageDraw.Draw(im).ellipse((x, y - 21, x + 16, y - 5), fill=color)
    text(im, (x + 34, y), agent, 40, 620, color)


def bubble(agent, message, color, width, tail, above):
    """Speech bubble whose tip is pinned to a projected agent."""
    im = layer(width, 212)
    y = 0 if above else 48
    draw = ImageDraw.Draw(im)
    draw.rounded_rectangle(
        (3, y + 3, width - 4, y + 160), radius=31, fill="white", outline=color, width=4
    )
    base = y + 158 if above else y + 5
    point = 205 if above else 6
    draw.polygon([(tail - 33, base), (tail, point), (tail + 32, base)], fill="white")
    draw.line(
        [(tail - 34, base), (tail, point), (tail + 32, base)],
        fill=color,
        width=5,
        joint="curve",
    )
    author(im, agent, 43, y + 63, color)
    text(im, (43, y + 123), message, 45, 535, tracking=-0.7)
    return im


def connect(out, endpoints, t, fade):
    # Send a blue pulse along one bow and a violet reply along the other.
    ax, ay, bx, by = endpoints
    origin = (799, 345)
    ax, ay, bx, by = ax - 799, ay - 345, bx - 799, by - 345
    im = layer(1100, 425)
    draw = ImageDraw.Draw(im)

    def route(u, side):
        return ax + (bx - ax) * u, ay + (by - ay) * u + side * 86 * math.sin(
            math.pi * u
        )

    def disk(p, r, fill, stroke=None, width=1):
        x, y = p
        draw.ellipse(
            (x - r, y - r, x + r, y + r), fill=fill, outline=stroke, width=width
        )

    for side, color, begin, end in [(-1, CYAN, 7.98, 8.91), (1, VIOLET, 9.28, 10.32)]:
        phase = ease(t, begin, end)
        if not phase:
            continue
        reverse = side == 1

        def pos(u, side=side, reverse=reverse):
            return route(1 - u if reverse else u, side)

        path = [pos(phase * i / 100) for i in range(101)]
        for w, tint in [(29, 44), (19, 93), (10, 248)]:
            draw.line(
                path, fill=(*ImageColor.getrgb(color), tint), width=w, joint="curve"
            )
        draw.line(path, fill="white", width=3, joint="curve")
        if phase < 1:
            for i in range(12):
                u = max(0, phase - 0.011 * (12 - i))
                disk(pos(u), 3 + 0.55 * i, color)
            disk(pos(phase), 24, (*ImageColor.getrgb(color), 84))
            disk(pos(phase), 16, color)
            disk(pos(phase), 9, "white")
        if phase > 0.60:
            x, y = pos(0.56)
            u, v = pos(0.54)
            angle = math.atan2(y - v, x - u)
            arrow = [
                (x - 23 * math.cos(angle - 0.65), y - 23 * math.sin(angle - 0.65)),
                (x, y),
                (x - 23 * math.cos(angle + 0.65), y - 23 * math.sin(angle + 0.65)),
            ]
            draw.line(arrow, fill="white", width=15, joint="curve")
            draw.line(arrow, fill=color, width=8, joint="curve")
    for p, c, time in [((ax, ay), CYAN, 10.31), ((bx, by), VIOLET, 8.90)]:
        pulse = ease(t, time - 0.1, time + 0.43)
        if 0 < pulse < 1:
            disk(
                p,
                25 + 62 * pulse,
                None,
                (*ImageColor.getrgb(c), round(255 * (1 - pulse))),
                5,
            )
        disk(p, 40, (*ImageColor.getrgb(c), 55))
        disk(p, 27, "white", c, 4)
        disk(p, 18, c)
        disk(p, 7, "white")
    place(out, im, *origin, fade)


class Traffic:
    """Keep the two agents on the rotating mesh while the message totals appear."""

    def __init__(self, study):
        counts = study["messages"]
        self.total = layer(806, 282)
        text(
            self.total,
            (6, 42),
            f"{study['boards']:,} research boards",
            41,
            520,
            GREY,
            tracking=-0.8,
        )
        text(self.total, (0, 193), f"{sum(counts.values()):,}", 156, 610, tracking=-6.5)
        text(self.total, (7, 270), "messages", 72, 555, VIOLET, tracking=-2.6)
        self.items = []
        for color, label, keys in [
            (VIOLET, "direct messages", ("relay", "question", "reply")),
            (CYAN, "board posts", ("research_request", "research", "final_answer")),
        ]:
            row = layer(744, 105)
            qty = sum(counts[k] for k in keys)
            text(row, (0, 80), f"{qty:,}", 67, 610, color, tracking=-2.9)
            text(row, (306, 77), label, 43, 490, tracking=-0.95)
            self.items.append(row)
        self.questions = [
            (
                bubble(
                    "Agent 07", "What if the bid is uncertain?", CYAN, 793, 184, True
                ),
                184,
                239,
                7.54,
            ),
            (
                bubble("Agent 01", "I’d still say 70% YES.", VIOLET, 672, 432, False),
                432,
                -30,
                8.91,
            ),
        ]
        self.caption = layer(745, 81)
        text(self.caption, (3, 54), "Paraphrased exchange", 32, 475, GREY)
        self.revision = layer(813, 111)
        text(self.revision, (4, 73), "Agent 07", 43, 530, tracking=-1.0)
        text(self.revision, (256, 76), "95%", 56, 565, GREY, tracking=-2.1)
        draw = ImageDraw.Draw(self.revision)
        draw.line((399, 55, 479, 55), fill=VIOLET, width=5)
        draw.line(
            [(463, 39), (480, 55), (463, 71)], fill=VIOLET, width=5, joint="curve"
        )
        text(self.revision, (513, 77), "70%", 62, 620, VIOLET, tracking=-2.3)
        ImageDraw.Draw(self.revision).line((1, 2, 697, 2), fill=LIGHT, width=2)

    def draw(self, out, t, endpoints):
        fade = window(t, 7.33, 11.57, 0.2)
        place(out, self.total, 103, 208 + 19 * (1 - fade), fade)
        for i, row in enumerate(self.items):
            p = ease(t, 7.43 + i * 0.11, 7.72 + i * 0.11)
            place(out, row, 111, 551 + 103 * i + 18 * (1 - p), p * fade)
        pulse_line(out, 112, 535, 690, VIOLET, ease(t, 7.40, 7.84), fade)
        connect(out, endpoints, t, fade * ease(t, 7.33, 7.63))
        for i, (im, tail, dy, start) in enumerate(self.questions):
            p = ease(t, start, start + 0.25)
            if p:
                anchored = im
                scale = (
                    0.74
                    + 0.26 * p
                    + 0.035 * window(t, start + 0.11, start + 0.36, 0.12)
                )
                if abs(scale - 1) > 0.001:
                    anchored = im.resize(
                        (round(scale * im.width), round(scale * im.height)),
                        Image.Resampling.BICUBIC,
                    )
                x, y = endpoints[2 * i], endpoints[2 * i + 1]
                place(out, anchored, x - scale * tail, y - scale * dy, p * fade)
        p = ease(t, 10.21, 10.48)
        place(out, self.revision, 111, 795 + 12 * (1 - p), p * fade)
        place(out, self.caption, 111, 905, fade)


class Revisions:
    def __init__(self, data):
        n = data["agents"]
        counts = data["movement_by_final_bin"]
        groups = [sum(counts[k]) for k in ("raised", "unchanged", "lowered")]
        if (
            sum(groups) != n
            or data["control"]
            or data["calls"] != 5 * n
            or data["gpu_name"] != "NVIDIA RTX PRO 6000 Blackwell Workstation Edition"
        ):
            raise ValueError(
                "Expected the five-call NVIDIA chat on RTX PRO 6000 workstations"
            )
        self.groups = (ctypes.c_int * 3)(*groups)
        raised, unchanged, lowered = groups
        total = raised + lowered
        self.tag = stamp(f"NVDA   /   {n:,} FINAL ANSWERS")
        self.change = layer(786, 508)
        text(
            self.change,
            (5, 56),
            f"{total / n:.2%} of the swarm",
            44,
            520,
            GREY,
            tracking=-0.7,
        )
        text(self.change, (0, 249), f"{total:,}", 181, 605, VIOLET, tracking=-8.1)
        text(self.change, (4, 338), "agents revised their", 62, 540, tracking=-1.9)
        text(self.change, (4, 407), "YES probability.", 62, 540, tracking=-1.9)
        text(
            self.change,
            (6, 490),
            f"Only {data['crossed_50']} crossed the 50% line.",
            42,
            520,
            GREY,
            tracking=-0.9,
        )
        self.mean = layer(742, 194)
        ImageDraw.Draw(self.mean).line((3, 2, 645, 2), fill=LIGHT, width=3)
        text(self.mean, (5, 61), "Mean YES estimate", 37, 495, GREY)
        text(
            self.mean,
            (0, 151),
            f"{data['initial_mean_pct']:.2f}%",
            72,
            555,
            INK,
            tracking=-2.9,
        )
        draw = ImageDraw.Draw(self.mean)
        draw.line((304, 125, 389, 125), fill=VIOLET, width=6)
        draw.line(
            [(369, 106), (390, 125), (369, 144)], fill=VIOLET, width=6, joint="curve"
        )
        text(
            self.mean,
            (426, 151),
            f"{data['mean_yes_pct']:.2f}%",
            72,
            620,
            VIOLET,
            tracking=-2.9,
        )
        self.directions = []
        for count, lab, col in [
            (raised, "Higher", VIOLET),
            (unchanged, "Unchanged", GREY),
            (lowered, "Lower", CYAN),
        ]:
            im = layer(368, 158)
            text(im, (0, 76), f"{count:,}", 73, 615, col, tracking=-3.2)
            text(im, (5, 138), lab, 42, 510, INK, tracking=-0.8)
            self.directions.append(im)

    def draw(self, out, t):
        fade = window(t, 11.57, 15.79, 0.25)
        place(out, self.tag, 773, 78, fade)
        place(out, self.change, 106, 208 + 22 * (1 - fade), fade)
        for i, item in enumerate(self.directions):
            when = 11.88 + 0.06 * i
            p = ease(t, when, when + 0.23)
            place(out, item, 1521 + 20 * (1 - p), 240 + i * 251, p * fade)
        p = ease(t, 11.98, 12.3)
        place(out, self.mean, 106, 752 + 19 * (1 - p), p * fade)


class Protocols:
    """Three routing options, followed by selection of the recorded peer run."""

    def __init__(self):
        self.title = layer(1720, 145)
        text(self.title, (0, 103), "Choose a protocol.", 94, 595, tracking=-3.8)
        self.cards = []
        for name, lines in [
            ("Peer-to-peer", ("Peers share evidence", "and vote individually.")),
            ("Hierarchical", ("Managers report to", "one orchestrator.")),
            ("Debate", ("Opposing teams challenge", "each other’s evidence.")),
        ]:
            card = layer(548, 568)
            ImageDraw.Draw(card).rounded_rectangle(
                (3, 3, 544, 564), radius=38, outline=LIGHT, width=3, fill="white"
            )
            text(card, (274, 377), name, 57, 620, tracking=-1.7, center=True)
            for j, line in enumerate(lines):
                text(
                    card,
                    (274, 449 + 47 * j),
                    line,
                    37,
                    455,
                    GREY,
                    tracking=-0.65,
                    center=True,
                )
            self.cards.append(card)
        self.selected = layer(548, 568)
        draw = ImageDraw.Draw(self.selected)
        draw.rounded_rectangle((3, 3, 544, 564), radius=38, outline=VIOLET, width=6)
        draw.ellipse((466, 26, 517, 77), fill=VIOLET)
        draw.line(
            [(479, 52), (489, 62), (505, 42)], fill="white", joint="curve", width=5
        )

    def draw(self, brand, elapsed):
        out = Image.new("RGB", (W, H), "white")
        place(out, brand, 100, 79)
        place(out, self.title, 108, 196)
        chosen = ease(elapsed, 2.70, 3.05)
        for i, card in enumerate(self.cards):
            x = 105 + 581 * i
            rise = ease(elapsed, i * 0.06, 0.27 + i * 0.06)
            y = round(390 + 45 * (1 - rise) - 14 * (chosen if i == 0 else 0))
            place(out, card, x, y)
            out.paste(diagram(i, elapsed), (x + 34, y + 26))
            if i == 0:
                place(out, self.selected, x, y, chosen)
        return out


class Comparison:
    """Three measured populations per host, using the same CSV as the README."""

    def __init__(self, rows):
        self.tag = stamp("github.com/matt-quant-heads-io/spool")
        self.title = layer(1710, 155)
        text(self.title, (0, 72), "Number of agents per swarm", 84, 590, tracking=-3)
        text(
            self.title,
            (3, 137),
            "Separate benchmark   /   Each swarm completed three runs with two model calls per agent.",
            36,
            460,
            GREY,
        )
        self.head = layer(1710, 92)
        text(self.head, (3, 58), "GPU host", 40, 560, GREY)
        self.ends = [890, 1294, 1698]
        for end, (model, color) in zip(self.ends, MODELS, strict=True):
            name = rows["8xh200", model]["model"].split("/")[-1]
            right(self.head, end, 58, name, 41, 590, color)
        ImageDraw.Draw(self.head).line((1, 88, 1698, 88), fill=LIGHT, width=3)
        self.hosts = []
        self.bars = []
        for hw, label in HOSTS:
            im = layer(1710, 142)
            highlight = hw == "8xh200"
            text(im, (2, 85), label, 48, 590 if highlight else 510, INK, tracking=-1.2)
            bars = []
            for end, (model, color) in zip(self.ends, MODELS, strict=True):
                n = int(rows[hw, model]["agents"])
                largest = max(int(rows[key, model]["agents"]) for key, _ in HOSTS)
                right(im, end, 86, "agents", 31, 515, GREY)
                right(
                    im,
                    end - 110,
                    86,
                    f"{n:,}",
                    62,
                    635 if highlight else 505,
                    color if highlight else INK,
                )
                x = end - 350
                ImageDraw.Draw(im).line((x, 113, end, 113), fill="#e9eaf1", width=5)
                bars.append((x, 350 * n / largest, color))
            self.hosts.append(im)
            self.bars.append(bars)

    def draw(self, out, t):
        fade = ease(t, 15.73, 15.95)
        place(out, self.tag, 773, 78, fade)
        place(out, self.title, 110, 220 + 27 * (1 - fade), fade)
        place(out, self.head, 110, 411, fade)
        for index, row in enumerate(self.hosts):
            start = 15.76 + index * 0.055
            appear = ease(t, start, start + 0.24)
            y = 510 + 154 * index + 27 * (1 - appear)
            place(out, row, 110, y, fade * appear)
            for x, length, color in self.bars[index]:
                pulse_line(
                    out,
                    x + 110,
                    round(y + 113),
                    length,
                    color,
                    ease(t, start + 0.08, start + 0.55),
                    fade,
                )


class Film:
    def __init__(self, tmp):
        lib = tmp / "mesh.so"
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-O3",
                "-fPIC",
                "-shared",
                str(MEDIA / "mesh.cpp"),
                "-o",
                str(lib),
            ],
            check=True,
        )
        mesh = ctypes.CDLL(str(lib))
        self.render = mesh.render
        self.study = mesh.study
        self.study.restype = None
        self.study.argtypes = [
            ctypes.c_void_p,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_int),
        ]
        self.render.restype = None
        self.render.argtypes = [
            ctypes.c_void_p,
            ctypes.c_float,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
        ]
        self.rgb = ctypes.create_string_buffer(W * H * 3)
        with (ROOT / "bench/vast/360s/confirmed.csv").open() as fp:
            results = list(csv.DictReader(fp))
        if any(int(row["repeats"]) != 3 for row in results):
            raise ValueError("The film describes three-run confirmations")
        benchmarks = {
            (row["hardware"], row["model"].split("-")[-1]): row for row in results
        }
        self.comparison = Comparison(benchmarks)
        self.protocols = Protocols()
        study = json.loads((MEDIA / "nvidia.json").read_text())
        self.revisions = Revisions(study)
        self.population = study["agents"]
        self.stats = metrics(study)
        self.brand = brand(76)
        self.heading, self.card = prompt(study["question"])
        self.traffic = Traffic(study)
        self.endpoints = (ctypes.c_float * 4)()

    def frame(self, t):
        # Pause the recorded timeline while the protocol menu is visible.
        elapsed = t - PROTOCOL_START
        if 0 < elapsed < PROTOCOL_DURATION:
            menu = self.protocols.draw(self.brand, elapsed)
            opacity = window(elapsed, 0, PROTOCOL_DURATION, 0.24)
            if opacity >= 1:
                return menu
            return Image.blend(self.recording(PROTOCOL_START), menu, opacity)
        return self.recording(t if elapsed <= 0 else t - PROTOCOL_DURATION)

    def recording(self, t):
        if t < 11.56:
            self.render(self.rgb, t, self.population, self.endpoints)
            out = Image.frombytes("RGB", (W, H), self.rgb.raw)
        elif t < 15.8:
            self.study(self.rgb, t - 11.56, self.revisions.groups)
            out = Image.frombytes("RGB", (W, H), self.rgb.raw)
        else:
            out = Image.new("RGB", (W, H), "white")
        place(out, self.brand, 100, 79)
        if t < 3.10:
            place(out, self.heading, 107, 264, 1 - ease(t, 2.23, 2.61))
            send = ease(t, 2.40, 3.08)
            if send < 1:
                x = 110 + (960 - 110 - 478) * send
                y = 483 - 90 * send
                scale = 1 - 0.965 * send
                card = self.card
                if send:
                    card = card.resize(
                        (round(956 * scale), round(294 * scale)),
                        Image.Resampling.BICUBIC,
                    )
                place(out, card, x + 478 * (1 - scale), y + 147 * (1 - scale))
                if 1.96 < t < 2.42:
                    press = window(t, 1.96, 2.42, 0.19)
                    r = round(40 + 16 * press)
                    ImageDraw.Draw(out).ellipse(
                        (983 - r, 691 - r, 983 + r, 691 + r), outline=VIOLET, width=3
                    )
        if 3.77 <= t < 7.38:
            title, stats, equip = self.stats
            p = window(t, 3.77, 7.36, 0.26)
            place(out, equip, 111, 244, p)
            place(out, title, 103, 323 + 31 * (1 - p), p)
            p = window(t, 3.94, 7.35, 0.23)
            place(out, stats, 111, 671 + 19 * (1 - p), p)
        if 7.33 <= t < 11.56:
            self.traffic.draw(out, t, self.endpoints)
        if 11.56 <= t < 15.80:
            self.revisions.draw(out, t)
        if t >= 15.73:
            self.comparison.draw(out, t)
        return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stills",
        type=float,
        nargs="+",
        help="Write sample PNGs to the current directory",
    )
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        film = Film(Path(tmp))
        if args.stills:
            for t in args.stills:
                film.frame(t).save(f"frame-{t:g}.png")
            return
        command = [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{W}x{H}",
            "-r",
            str(FPS),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "17",
            "-maxrate",
            "8M",
            "-bufsize",
            "10M",
            "-movflags",
            "+faststart",
            str(MEDIA / "spool.mp4"),
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            for i in range(SECONDS * FPS):
                if i % FPS == 0:
                    print(f"Rendering second {i // FPS + 1}/{SECONDS}", flush=True)
                encoder.stdin.write(film.frame(i / FPS).tobytes())
            encoder.stdin.close()
            if encoder.wait():
                raise SystemExit("FFmpeg failed")


if __name__ == "__main__":
    main()
