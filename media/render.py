"""Render Spool's silent launch film via the Rust demo, a CPU mesh and FFmpeg."""

import argparse
import asyncio
import csv
import ctypes
import io
import math
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

from examples.earnings import SNAPSHOT, conversation
from spool.data import Replay
from spool.harness import ROOT

MEDIA = ROOT / "media"
W, H, FPS, SECONDS = 1920, 1080, 24, 39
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


def metrics(row, color):
    title, stats, equipment = layer(830, 330), layer(680, 150), layer(720, 68)
    n = int(row["agents"])
    text(title, (-1, 177), f"{n:,}", 194 if n < 100000 else 186, 590, tracking=-8.4)
    text(
        title,
        (8, 280),
        row["model"].split("/")[-1] + " agents",
        60,
        510,
        color,
        tracking=-1.5,
    )
    draw = ImageDraw.Draw(equipment)
    draw.ellipse((2, 29, 18, 45), fill=color)
    text(equipment, (37, 47), "Swarm benchmark    /    8 × H200", 31, 520, INK)
    draw = ImageDraw.Draw(stats)
    draw.line((3, 0, 575, 0), fill="#dadbe5", width=2)
    for x, value, caption in [
        (0, f"{n * 2:,}", "model calls per cycle"),
        (337, f"{float(row['median_s']):.2f} s", "median of 3 runs"),
    ]:
        text(stats, (x, 73), value, 46, 565)
        text(stats, (x, 119), caption, 28, 450, GREY)
    return title, stats, equipment


def prompt(data):
    heading = layer(1110, 235)
    text(heading, (0, 85), "Ask a question for the", 86, 580, tracking=-3.4)
    text(heading, (0, 185), "swarm to research.", 86, 580, VIOLET, tracking=-3.4)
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
    question = data.market["question"]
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
    draw = ImageDraw.Draw(im)
    draw.ellipse((x, y - 21, x + 15, y - 6), fill=color)
    text(im, (x + 31, y), agent, 38, 630, color)


def row(post, index, highlight=False):
    im = layer(1704, 119)
    draw = ImageDraw.Draw(im)
    if highlight:
        draw.rounded_rectangle(
            (2, 1, 1701, 116), radius=19, fill="#f6f2ff", outline=VIOLET, width=3
        )
    else:
        draw.line((0, 118, 1700, 118), fill="#e2e1ec", width=2)
    text(im, (30, 72), "#" + post["board"], 37, 530, GREY)
    author(im, post["sender"], 354, 72, [CYAN, "#007958", VIOLET][index])
    text(im, (687, 72), post["message"], 40, 485, INK)
    assert font(40, 485).getlength(post["message"]) < 989
    return im


def bubble(post, color):
    im = layer(1300, 179)
    draw = ImageDraw.Draw(im)
    draw.rounded_rectangle(
        (1, 1, 1297, 174), radius=29, fill="white", outline="#d7d9e7", width=3
    )
    draw.rounded_rectangle((2, 36, 10, 144), radius=4, fill=color)
    author(im, post["sender"], 46, 66, color)
    text(im, (46, 132), post["message"], 44, 510)
    return im


class Exchange:
    """Move the selected board row into the private conversation."""

    def __init__(self):
        posts = asyncio.run(conversation())
        *board, question, reply = posts
        self.board = [row(p, i) for i, p in enumerate(board)]
        self.highlight = row(board[-1], 2, True)
        self.context = layer(780, 80)
        text(
            self.context,
            (0, 48),
            "POLYMARKET   /   NVDA     •     SCRIPTED DEMO",
            26,
            600,
            GREY,
            tracking=1.9,
        )
        self.header = layer(1704, 225)
        text(self.header, (0, 78), "Message boards", 80, 590, tracking=-2.6)
        draw = ImageDraw.Draw(self.header)
        for x, label in [(30, "BOARD"), (354, "AGENT ID"), (687, "MESSAGE")]:
            text(self.header, (x, 182), label, 28, 590, GREY, tracking=2)
        draw.line((0, 215, 1703, 215), fill="#d5d6e3", width=2)
        self.reader = layer(1520, 120)
        author(self.reader, question["sender"], 13, 69, CYAN)
        text(self.reader, (220, 69), "reads this post on #research", 39, 510, INK)
        self.direct = layer(1704, 110)
        text(self.direct, (0, 74), "Direct messages", 72, 590, tracking=-2.6)
        author(self.direct, question["sender"], 1087, 63, CYAN)
        author(self.direct, question["recipient_ids"][0], 1431, 63, VIOLET)
        draw = ImageDraw.Draw(self.direct)
        draw.line([(1303, 48), (1375, 48)], fill=VIOLET, width=4)
        draw.line(
            [(1359, 33), (1376, 48), (1359, 63)], fill=VIOLET, width=5, joint="curve"
        )
        self.messages = [bubble(question, CYAN), bubble(reply, VIOLET)]

    def draw(self, out, t):
        fade = window(t, 19.36, 34.89, 0.57)
        switch = ease(t, 25.24, 26.28)
        place(out, self.context, 1117, 78, fade)
        place(out, self.header, 110, 224 - 240 * switch, fade * (1 - switch))
        for i, entry in enumerate(self.board):
            arrive = ease(t, 19.91 + i * 0.79, 20.45 + i * 0.79)
            y = 440 + i * 120 + 40 * (1 - arrive)
            if i < 2:
                place(out, entry, 110, y - 338 * switch, arrive * fade * (1 - switch))
            else:
                select = ease(t, 22.48, 22.94)
                place(out, entry, 110, y, arrive * fade * (1 - select))
                place(out, self.highlight, 110, y - 326 * switch, select * fade)
        read = window(t, 22.62, 25.56, 0.46)
        if read:
            draw = ImageDraw.Draw(out)
            length = 70 * read
            draw.line((472, 798, 472, 798 + length), fill=VIOLET, width=4)
            draw.ellipse((464, 790 + length, 480, 806 + length), fill=VIOLET)
            place(out, self.reader, 447, 866, read)
        place(out, self.direct, 110, 202 + 30 * (1 - switch), switch * fade)
        for index, start in enumerate([26.45, 29.84]):
            appear = ease(t, start, start + 0.53)
            x = 110 if index else 514
            y = 516 + 207 * index
            place(out, self.messages[index], x, y + 40 * (1 - appear), appear * fade)
        if 28.44 < t < 29.86:
            draw = ImageDraw.Draw(out)
            for j in range(3):
                x = 173 + 29 * j
                y = 798 + 8 * math.sin(j * 1.7 - 10 * t)
                draw.ellipse((x - 7, y - 7, x + 7, y + 7), fill=VIOLET)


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
        self.render = ctypes.CDLL(str(lib)).render
        self.render.restype = None
        self.render.argtypes = [
            ctypes.c_void_p,
            ctypes.c_float,
            ctypes.c_int,
            ctypes.c_bool,
        ]
        self.rgb = ctypes.create_string_buffer(W * H * 3)
        with (ROOT / "bench/vast/360s/confirmed.csv").open() as fp:
            self.rows = {
                row["model"].split("-")[-1]: row
                for row in csv.DictReader(fp)
                if row["hardware"] == "8xh200"
            }
        self.stats = {
            key: metrics(self.rows[key], color)
            for key, color in [("9B", VIOLET), ("0.6B", CYAN)]
        }
        self.brand = brand(76)
        self.closing = brand(170)
        self.tagline = layer(W, 96)
        text(
            self.tagline,
            (960, 60),
            "Open-source messaging for AI agents",
            49,
            480,
            INK,
            center=True,
        )
        self.url = layer(W, 90)
        text(
            self.url,
            (960, 49),
            "github.com/matt-quant-heads-io/spool",
            37,
            510,
            VIOLET,
            center=True,
        )
        self.heading, self.card = prompt(Replay(SNAPSHOT))
        self.exchange = Exchange()

    def frame(self, t):
        globe = 14.28 <= t < 34.8
        name = "0.6B" if globe else "9B"
        if 19.75 <= t <= 34.45:
            out = Image.new("RGB", (W, H), "white")
        else:
            self.render(self.rgb, t, int(self.rows[name]["agents"]), globe)
            out = Image.frombytes("RGB", (W, H), self.rgb.raw)
        place(out, self.brand, 100, 79, 1 - ease(t, 34.22, 34.75))
        if t < 5.8:
            place(out, self.heading, 107, 234, 1 - ease(t, 4.13, 4.77))
            appear = ease(t, 0.8, 1.48)
            send = ease(t, 4.33, 5.69)
            if appear and send < 1:
                x = 110 + (960 - 110 - 478) * send
                y = 529 + 37 * (1 - appear) - 136 * send
                scale = 1 - 0.965 * send
                card = self.card
                if send:
                    card = card.resize(
                        (round(956 * scale), round(294 * scale)),
                        Image.Resampling.BICUBIC,
                    )
                place(out, card, x + 478 * (1 - scale), y + 147 * (1 - scale), appear)
                if 3.65 < t < 4.48:
                    press = window(t, 3.65, 4.46, 0.31)
                    arc = ImageDraw.Draw(out)
                    radius = round(40 + 16 * press)
                    arc.ellipse(
                        (983 - radius, 737 - radius, 983 + radius, 737 + radius),
                        outline=VIOLET,
                        width=3,
                    )
        if 8.91 <= t < 19.75:
            title, stats, equip = self.stats[name]
            start, stop = (14.28, 19.49) if globe else (8.91, 14.19)
            fade = window(t, start, stop, 0.61)
            place(out, equip, 114, 263, fade)
            place(out, title, 102, 336 + 50 * (1 - fade), fade)
            fade = window(t, start + 0.35, stop - 0.15, 0.61)
            place(out, stats, 115, 685 + 30 * (1 - fade), fade)
        if 19.36 <= t <= 34.89:
            self.exchange.draw(out, t)
        if t > 34.7:
            for im, y, start in [
                (self.closing, 353, 34.8),
                (self.tagline, 535, 35.05),
                (self.url, 650, 35.38),
            ]:
                fade = ease(t, start, start + 0.72)
                place(out, im, (W - im.width) / 2, y + 50 * (1 - fade), fade)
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
