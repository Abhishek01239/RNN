"""Turns clips into vertical Shorts or one wide video, with ffmpeg."""
from __future__ import annotations

import array
import re
import subprocess
import textwrap
from pathlib import Path

import font_roboto
import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

from runtime import AutomationError, request

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
FONTS = Path(font_roboto.__file__).parent / "files"
ENCODE = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-r", "30", "-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-ac", "2", "-movflags", "+faststart"]
LOUD = "loudnorm=I=-14:TP=-1.5:LRA=11"


def ffmpeg(*args: object, check: bool = True) -> subprocess.CompletedProcess[bytes]:
    done = subprocess.run([FFMPEG, "-hide_banner", "-nostdin", "-y", *map(str, args)], capture_output=True, timeout=900)
    if check and done.returncode:
        raise AutomationError("The video could not be edited: " + done.stderr.decode(errors="replace").strip()[-300:])
    return done


def save(url: str, path: Path, max_mb: int = 400) -> Path:
    size = 0
    with request("GET", url, stream=True, what="The clip download") as res, path.open("wb") as out:
        for chunk in res.iter_content(1024 * 1024):
            size += len(chunk)
            if size > max_mb * 1024 * 1024:
                raise AutomationError(f"The clip is larger than {max_mb} MB")
            out.write(chunk)
    return path


def probe(path: Path) -> tuple[float, bool]:
    """Length in seconds, and whether there is sound."""
    text = ffmpeg("-i", path, check=False).stderr.decode(errors="replace")
    found = re.search(r"Duration: (\d+):(\d+):([\d.]+)", text)
    if not found or "Video:" not in text:
        raise AutomationError("Twitch sent a file that is not a video")
    hours, minutes, seconds = found.groups()
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds), "Audio:" in text


def best_moment(path: Path, length: float, want: float, sound: bool) -> float:
    """Where the loudest stretch of `want` seconds starts. Shouting, laughing and action are loud."""
    if length <= want or not sound:
        return 0.0
    raw = array.array("h", ffmpeg("-i", path, "-vn", "-ac", 1, "-ar", 4000, "-f", "s16le", "-").stdout)
    half = [sum(v * v for v in raw[i:i + 2000]) ** 0.5 for i in range(0, len(raw), 2000)]  # half-second steps
    size = int(want * 2)
    if len(half) <= size:
        return 0.0
    total = best = sum(half[:size])
    start = 0
    for i in range(size, len(half)):
        total += half[i] - half[i - size]
        if total > best:
            best, start = total, i - size + 1
    return min(start / 2, length - want)


def plain(text: str) -> str:
    """Only what the font can draw: no emoji. Text in another script comes back empty."""
    kept = re.sub(r"\s+", " ", "".join(c for c in text if ord(c) < 0x250 or c in "–—‘’“”…€₹")).strip()
    return kept if len(kept) >= len(re.sub(r"[^\w]", "", text)) * 0.8 else ""


def label(path: Path, size: tuple[int, int], title: str, credit: str) -> Path:
    """A see-through picture with the title and the streamer's name, laid over the video."""
    image = Image.new("RGBA", size)
    draw, y, wide = ImageDraw.Draw(image), 150, size[0] > size[1]
    if title and not wide:
        font = ImageFont.truetype(str(FONTS / "Roboto-Black.ttf"), 78)
        for line in textwrap.wrap(title, 22)[:3]:
            draw.text((size[0] / 2, y), line, font=font, fill="white", anchor="ma", stroke_width=7, stroke_fill="black")
            y += 94
    if credit:
        font = ImageFont.truetype(str(FONTS / "Roboto-Bold.ttf"), 40)
        at, anchor = ((40, size[1] - 40), "ld") if wide else ((size[0] / 2, y + 14), "ma")
        draw.text(at, credit, font=font, fill="#FFD43B", anchor=anchor, stroke_width=4, stroke_fill="black")
    image.save(path)
    return path


def subtitles(path: Path, words: list[dict], start: float, length: float) -> Path | None:
    """Large captions, three words at a time. `words` has word, start and end in seconds."""
    stamp = lambda s: f"{int(s // 3600)}:{int(s // 60 % 60):02}:{s % 60:05.2f}"
    kept = [(re.sub(r"[{}\\\n]", "", str(w["word"])).strip(), float(w["start"]) - start, float(w["end"]) - start) for w in words]
    kept = [w for w in kept if w[0] and w[1] >= 0 and w[2] <= length + 0.3]
    if not kept or not plain(" ".join(w[0] for w in kept)):
        return None
    rows = []
    for i in range(0, len(kept), 3):
        group = kept[i:i + 3]
        end = min(max(group[-1][2], group[0][1] + 0.3), kept[i + 3][1] if i + 3 < len(kept) else length)
        rows.append(f"Dialogue: 0,{stamp(group[0][1])},{stamp(end)},C,,0,0,0,,{plain(' '.join(w[0] for w in group)).upper()}")
    path.write_text("[Script Info]\nScriptType: v4.00+\nPlayResX: 1080\nPlayResY: 1920\n\n[V4+ Styles]\n"
                    "Format: Name, Fontname, Fontsize, PrimaryColour, OutlineColour, Bold, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV\n"
                    "Style: C,Roboto Black,88,&H00FFFFFF,&H00000000,0,1,7,0,2,60,60,430\n\n[Events]\n"
                    "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n" + "\n".join(rows) + "\n", "utf-8")
    return path


def speech_file(clip: Path, out: Path, start: float, length: float) -> Path:
    ffmpeg("-ss", start, "-t", length, "-i", clip, "-vn", "-ac", 1, "-ar", 16000, "-b:a", "48k", out)
    return out


def _inputs(clip: Path, start: float, length: float, sound: bool, overlay: Path) -> tuple[list[object], str]:
    args: list[object] = ["-ss", start, "-t", length, "-i", clip, "-i", overlay]
    if sound:
        return args, "0:a:0"
    return [*args, "-f", "lavfi", "-t", length, "-i", "anullsrc=r=48000:cl=stereo"], "2:a:0"


def short(clip: Path, out: Path, *, start: float, length: float, sound: bool, layout: str, overlay: Path, captions: Path | None = None) -> Path:
    args, voice = _inputs(clip, start, length, sound, overlay)
    if layout == "crop":
        picture = "[0:v]scale=-2:1920,crop=1080:1920,setsar=1[v]"
    else:  # the clip across the middle, over a blurred copy of itself
        picture = ("[0:v]split[a][b];[a]scale=270:480:force_original_aspect_ratio=increase,crop=270:480,boxblur=8,scale=1080:1920,eq=brightness=-0.12[bg];"
                   "[b]scale=-2:810,crop=1080:810[fg];[bg][fg]overlay=0:(H-h)/2,setsar=1[v]")
    # The names come from this file, never from a title, so nothing a user writes becomes a filter
    said = f",subtitles=filename='{captions}':fontsdir='{FONTS}'" if captions else ""
    ffmpeg(*args, "-filter_complex", f"{picture};[v][1:v]overlay=0:0{said}[out];[{voice}]{LOUD}[snd]", "-map", "[out]", "-map", "[snd]", "-t", length, *ENCODE, out)
    return out


def wide(clip: Path, out: Path, *, length: float, sound: bool, overlay: Path) -> Path:
    args, voice = _inputs(clip, 0, length, sound, overlay)
    ffmpeg(*args, "-filter_complex", "[0:v]scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:-1:-1,setsar=1[v];"
           f"[v][1:v]overlay=0:0[out];[{voice}]{LOUD}[snd]", "-map", "[out]", "-map", "[snd]", "-t", length, *ENCODE, out)
    return out


def join(parts: list[Path], out: Path) -> Path:
    """The parts were made with the same settings, so they are joined without a second loss of quality."""
    listing = out.with_suffix(".txt")
    listing.write_text("".join(f"file '{p.resolve()}'\n" for p in parts), "utf-8")
    ffmpeg("-f", "concat", "-safe", 0, "-i", listing, "-c", "copy", "-movflags", "+faststart", out)
    return out
