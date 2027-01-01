"""Edits Twitch clips into Shorts and long videos with ffmpeg.

A Short: facecam above the gameplay (or the clip over a blurred background), 1.2x speed, zoom punch-ins
on the loud moments, coloured captions, a headline with the streamer's name, sharpening and -14 LUFS sound.
Everything is drawn in one pass, so the picture is encoded once. Extras fail open: without a face model,
captions or peaks the Short is still made.
"""
from __future__ import annotations

import json
import random
import re
import subprocess
from pathlib import Path
from typing import Any

import imageio_ffmpeg
import numpy as np
from PIL import ImageFont

from runtime import BASE, AutomationError, log, request

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
ASSETS = BASE / "assets"
SPEED = 1.2
FACE_HEIGHT = 640  # the facecam panel of the split layout
Word = tuple[float, float, str]  # start, end, text

# name: file, family, headline size, gap between lines, caption scale
FONTS = {"luckiest": ("LuckiestGuy-Regular.ttf", "Luckiest Guy", 96, 18, 1.00), "anton": ("Anton-Regular.ttf", "Anton", 104, 14, 1.15),
         "bangers": ("Bangers-Regular.ttf", "Bangers", 104, 12, 1.15), "bebas": ("BebasNeue-Regular.ttf", "Bebas Neue", 118, 10, 1.25)}
CAPTION_COLOURS = ["FFFF55", "55FFFF", "55FF55", "FF55FF", "FF5555", "FFAA00", "FFFFFF"]


def ffmpeg(*args: object, check: bool = True, timeout: int = 2400) -> subprocess.CompletedProcess[bytes]:
    done = subprocess.run([FFMPEG, "-hide_banner", "-nostdin", "-nostats", "-y", *map(str, args)], capture_output=True, timeout=timeout)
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


def probe(path: Path) -> dict[str, Any]:
    text = ffmpeg("-i", path, check=False).stderr.decode(errors="replace")
    length, size, fps = re.search(r"Duration: (\d+):(\d+):([\d.]+)", text), re.search(r"Video:.*?, (\d{2,5})x(\d{2,5})", text), re.search(r"([\d.]+) fps", text)
    if not length or not size:
        raise AutomationError("A downloaded file is not a video")
    return {"seconds": int(length[1]) * 3600 + int(length[2]) * 60 + float(length[3]), "width": int(size[1]), "height": int(size[2]),
            "fps": float(fps[1]) if fps else 30.0, "sound": "Audio:" in text}


# --- speech -----------------------------------------------------------------------------------------
_model: Any = None


def transcribe(path: Path) -> list[Word]:
    """Every word with its time, made on this computer. No key and no outside service."""
    global _model
    try:
        if _model is None:
            from faster_whisper import WhisperModel
            _model = WhisperModel("small", device="cpu", compute_type="int8", download_root=str(BASE / "models"))
        segments, _ = _model.transcribe(str(path), word_timestamps=True, vad_filter=True)
        return [(w.start, w.end, w.word.strip()) for s in segments for w in s.words or [] if w.word.strip()]
    except Exception as exc:  # a missing model or a strange sound must not stop the upload
        log(f"No speech for this clip: {type(exc).__name__}")
        return []


def on_short(words: list[Word], start: float, raw: float) -> list[Word]:
    """Moves words from the clip's time to the Short's faster time."""
    return [((a - start) / SPEED, (min(b, start + raw) - start) / SPEED, t) for a, b, t in words if start <= a < start + raw]


# --- zoom punch-ins ---------------------------------------------------------------------------------
def loud_moments(path: Path, start: float, raw: float, most: int = 4, gap: float = 2.5) -> list[float]:
    """Sudden loud moments, in seconds of the Short."""
    rate = 8000
    data = ffmpeg("-ss", start, "-t", raw, "-i", path, "-vn", "-ac", 1, "-ar", rate, "-f", "s16le", "-", check=False).stdout
    audio = np.frombuffer(data[:len(data) // 2 * 2], dtype=np.int16).astype(np.float32) / 32768
    hop = rate // 20
    n = len(audio) // hop
    if n < 40:
        return []
    db = 20 * np.log10(np.sqrt(np.mean(audio[:n * hop].reshape(n, hop) ** 2, axis=1) + 1e-10))
    db = np.convolve(db, np.ones(3) / 3, mode="same")
    middle, top = np.median(db), np.percentile(db, 95)
    if top - middle < 6 or top < -45:  # nothing stands out
        return []
    before = np.array([db[max(0, i - 20):i].mean() if i else db[0] for i in range(n)])
    peaks = [i for i in range(1, n - 1) if db[i] >= max(middle + 8, top - 1.5) and db[i] >= db[i - 1] and db[i] >= db[i + 1] and db[i] - before[i] >= 5]
    picked: list[float] = []
    for i in sorted(peaks, key=lambda i: -db[i]):
        j = i  # zoom when the sound starts, not at its loudest point
        while j > 0 and i - j < 10 and db[j - 1] > before[i] + 3:
            j -= 1
        t = j * 0.05 / SPEED
        if 0.4 <= t <= raw / SPEED - 0.7 and all(abs(t - p) >= gap for p in picked):
            picked.append(round(t, 2))
        if len(picked) >= most:
            break
    return sorted(picked)


def _zoom(peaks: list[float], strength: float, shake: int = 12) -> str:
    """A fast zoom (60 ms in, 550 ms out) with a small shake at each peak."""
    if not peaks:
        return ""
    pulse = "(" + "+".join(f"between(t,{p:.2f},{p + 0.55:.2f})*min((t-{p:.2f})/0.06,1)*(1-(t-{p:.2f})/0.55)" for p in peaks) + ")"
    size = f"(1+{strength}*{pulse})"
    return (f",scale=w='trunc(1080*{size}/2)*2':h='trunc(1920*{size}/2)*2':eval=frame:flags=bicubic"
            f",crop=1080:1920:'(in_w-1080)/2+{shake}*sin(t*73)*{pulse}':'(in_h-1920)/2+{shake}*cos(t*61)*{pulse}'")


# --- facecam ----------------------------------------------------------------------------------------
def facecam_box(found: list[tuple[float, float, float]], width: int, height: int, samples: int) -> tuple[int, int, int, int] | None:
    """A facecam is a small face that keeps turning up in about the same place."""
    best: list[tuple[float, float, float]] = []
    for cx, cy, w in found:
        near = max(w, width * 0.04)
        group = [f for f in found if abs(f[0] - cx) < near and abs(f[1] - cy) < near]
        best = group if len(group) > len(best) else best
    if len(best) < max(3, samples * 0.3):
        return None
    cx, cy, face = (float(np.median([f[k] for f in best])) for k in range(3))
    if face > width * 0.18 and width * 0.3 < cx < width * 0.7 and height * 0.3 < cy < height * 0.7:
        return None  # a large face in the middle is a character in the game
    ratio = 1080 / FACE_HEIGHT
    w = min(face * 4.2, width)
    h = w / ratio
    if h > height:
        h, w = height, height * ratio
    return int(min(max(cx - w / 2, 0), width - w)), int(min(max(cy - h * 0.45, 0), height - h)), int(w) // 2 * 2, int(h) // 2 * 2


def find_facecam(path: Path, start: float, raw: float, samples: int = 16) -> tuple[int, int, int, int] | None:
    try:
        import cv2
        video = cv2.VideoCapture(str(path))
        width, height = int(video.get(cv2.CAP_PROP_FRAME_WIDTH)), int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not width or not height or width / height < 1.3:
            return None
        detector = cv2.FaceDetectorYN.create(str(ASSETS / "face_detection_yunet_2023mar.onnx"), "", (width, height), 0.75, 0.3, 50)
        found = []
        for k in range(samples):
            video.set(cv2.CAP_PROP_POS_MSEC, (start + raw * (k + 0.5) / samples) * 1000)
            ok, frame = video.read()
            faces = detector.detect(frame)[1] if ok else None
            found += [(float(f[0] + f[2] / 2), float(f[1] + f[3] / 2), float(f[2])) for f in (faces if faces is not None else []) if width * 0.02 <= f[2] <= width * 0.3]
        video.release()
        return facecam_box(found, width, height, samples)
    except Exception as exc:
        log(f"Facecam search skipped: {type(exc).__name__}")
        return None


# --- text -------------------------------------------------------------------------------------------
def drawable(text: str) -> str:
    """Only what the fonts can draw: no hashtags or emoji. Text in another script comes back empty."""
    text = re.sub(r"#\w+", "", text)
    kept = re.sub(r"\s+", " ", "".join(c for c in text if ord(c) < 0x180 or c in "–—‘’“”…")).strip(" -|:,")
    return kept if len(re.sub(r"\W", "", kept)) >= len(re.sub(r"\W", "", text)) * 0.8 else ""


def headline(title: str, most: int = 60) -> str:
    text = drawable(title)
    return (text if len(text) <= most else text[:most].rsplit(" ", 1)[0].rstrip(" -|:,") + "...").upper()


def _wrap(text: str, font: Path, size: int, most: int) -> tuple[list[str], int]:
    """Lines by their real width of at most 960 pixels. The letters shrink until the text fits."""
    while True:
        wide, lines, line = ImageFont.truetype(str(font), size).getlength, [], ""
        for word in text.split():
            if line and wide(f"{line} {word}") > 960:
                lines.append(line)
                line = word
            else:
                line = f"{line} {word}".strip()
        lines += [line] if line else []
        if (len(lines) <= most and all(wide(x) <= 960 for x in lines)) or size <= 56:
            return lines[:most], size
        size -= 6


def _titles(folder: Path, title: str, streamer: str, layout: str, font: str, seconds: float = 0) -> str:
    """The headline in white and yellow, and twitch.tv/name below it. Text goes through files, so it can never become a filter."""
    name, _, size, gap, _ = FONTS[font]
    lines: list[str] = []
    if title:
        lines, size = _wrap(title, ASSETS / name, min(size, 66), 2) if layout == "split" else _wrap(title, ASSETS / name, size, 3)
        gap = min(gap, 8) if layout == "split" else gap
    block = len(lines) * size + max(0, len(lines) - 1) * gap
    top = {"blur": (656 - block - 60) // 2, "split": FACE_HEIGHT - block // 2}.get(layout, 170)
    top = max(top, 110)
    out = ""
    for i, line in enumerate(lines):
        (folder / f"line{i}.txt").write_text(line, "utf-8")
        out += (f",drawtext=fontfile='{ASSETS / name}':textfile='{folder / f'line{i}.txt'}':expansion=none:fontsize={size}:fontcolor={['white', '0xFFD60A'][i % 2]}:borderw={max(4, size // 14)}"
                f":bordercolor=black:shadowx={max(3, size // 16)}:shadowy={max(3, size // 16)}:shadowcolor=black@0.6:x=(w-text_w)/2:y={top + i * (size + gap)}" + (f":enable='lt(t,{seconds:.2f})'" if seconds else ""))
    if streamer:
        (folder / "credit.txt").write_text(f"twitch.tv/{streamer}", "utf-8")
        out += (f",drawtext=fontfile='{ASSETS / 'Anton-Regular.ttf'}':textfile='{folder / 'credit.txt'}':expansion=none:fontsize={36 if layout == 'split' else 44}:fontcolor=white@0.92:borderw=3"
                f":bordercolor=black@0.85:shadowx=2:shadowy=2:shadowcolor=black@0.5:x=(w-text_w)/2:y={top + block + 12 if lines else 120}")
    return out


def _captions(folder: Path, words: list[Word], length: float, font: str) -> str:
    """Up to three words at a time, each group in another colour, with a small pop."""
    if not words or not drawable(" ".join(w[2] for w in words)):
        return ""
    groups: list[list[Word]] = [[]]
    for w in words:
        now = groups[-1]
        if now and (len(now) >= 3 or w[0] - now[-1][1] > 0.6 or len(" ".join(x[2] for x in [*now, w])) > 16):
            groups.append([])
        groups[-1].append(w)
    stamp = lambda t: f"{int(t // 3600)}:{int(t // 60 % 60):02}:{t % 60:05.2f}"
    colour = lambda c: f"&H{c[4:6]}{c[2:4]}{c[0:2]}&"
    _, family, _, _, scale = FONTS[font]
    size, rows, last = int(1080 * 0.09 * scale), [], ""
    for i, group in enumerate(groups):
        start, end = group[0][0], group[-1][1]
        after = groups[i + 1][0][0] if i + 1 < len(groups) else length
        end = max(after if after - end < 0.35 else min(end, after), start + 0.3)
        last = random.choice([c for c in CAPTION_COLOURS if c != last])
        shade = "".join(f"{int(last[k:k + 2], 16) // 4:02X}" for k in (0, 2, 4))
        text = " ".join(re.sub(r"[{}\\\n]", "", w[2]).strip(",.;:").upper() for w in group)
        rows.append(f"Dialogue: 0,{stamp(start)},{stamp(end)},C,,0,0,0,,{{\\c{colour(last)}\\3c&H000000&\\4c{colour(shade)}\\fscx125\\fscy125\\t(0,120,\\fscx100\\fscy100)}}{text}")
    (folder / "said.ass").write_text(
        "[Script Info]\nScriptType: v4.00+\nPlayResX: 1080\nPlayResY: 1920\nWrapStyle: 2\n\n[V4+ Styles]\n"
        "Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding\n"
        f"Style: C,{family},{size},&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,{max(3, int(size * 0.08))},{max(3, int(size * 0.09))},2,40,40,576,1\n\n"
        "[Events]\nFormat: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text\n" + "\n".join(rows) + "\n", "utf-8")
    return f",subtitles=filename='{folder / 'said.ass'}':fontsdir='{ASSETS}'"


# --- making the files -------------------------------------------------------------------------------
def _frame(layout: str, face: tuple[int, int, int, int] | None) -> str:
    if layout == "split" and face:
        x, y, w, h = face
        game = 1920 - FACE_HEIGHT
        return (f"[0:v]split[a][b];[a]crop={w}:{h}:{x}:{y},scale=1080:{FACE_HEIGHT}:flags=lanczos,setsar=1[top];"
                f"[b]scale=1080:{game}:force_original_aspect_ratio=increase:flags=lanczos,crop=1080:{game},setsar=1[low];[top][low]vstack")
    if layout == "crop":
        return "[0:v]scale=-2:1920:flags=lanczos,crop=1080:1920,setsar=1"
    return ("[0:v]split[a][b];[a]scale=270:480:force_original_aspect_ratio=increase,crop=270:480,boxblur=luma_radius=12:luma_power=2,eq=brightness=-0.10,scale=1080:1920:flags=bicubic[bg];"
            "[b]scale=1080:1920:force_original_aspect_ratio=decrease:flags=lanczos[fg];[bg][fg]overlay=(W-w)/2:(H-h)/2,setsar=1")


def _loudness(clip: Path, start: float, raw: float) -> str:
    """Two-pass loudness: measured first, so every Short is equally loud without pumping."""
    target = "loudnorm=I=-14:TP=-1.5:LRA=11"
    text = ffmpeg("-ss", start, "-t", raw, "-i", clip, "-vn", "-af", f"atempo={SPEED},highpass=f=70,{target}:print_format=json", "-f", "null", "-", check=False).stderr.decode(errors="replace")
    found = re.search(r'\{[^{}]*"input_i"[^{}]*\}', text)
    m = json.loads(found[0]) if found else {}
    if not m or "inf" in m["input_i"]:
        return target
    return f"{target}:measured_I={m['input_i']}:measured_TP={m['input_tp']}:measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}:offset={m['target_offset']}:linear=true"


def make_short(clip: Path, out: Path, info: dict[str, Any], *, start: float, raw: float, layout: str, face: tuple[int, int, int, int] | None, peaks: list[float], strength: float,
               words: list[Word], title: str, streamer: str, headline_font: str, caption_font: str) -> Path:
    length, fps = raw / SPEED, 60 if info["fps"] >= 50 else 30
    picture = (f"{_frame(layout, face)},setpts=PTS/{SPEED}{_zoom(peaks, strength)}{_captions(out.parent, words, length, caption_font)}"
               f",deband=1thr=0.015:2thr=0.015:3thr=0.015:range=16:blur=1,cas=strength=0.45{_titles(out.parent, title, streamer, layout, headline_font)},fps={fps},format=yuv420p[v]")
    if info["sound"]:
        source: list[object] = ["-ss", start, "-t", raw, "-i", clip]
        sound = f"[0:a]atempo={SPEED},highpass=f=70,{_loudness(clip, start, raw)},aresample=48000[s]"
    else:
        source = ["-ss", start, "-t", raw, "-i", clip, "-f", "lavfi", "-t", length, "-i", "anullsrc=r=48000:cl=stereo"]
        sound = "[1:a]anull[s]"
    ffmpeg(*source, "-filter_complex", f"{picture};{sound}", "-map", "[v]", "-map", "[s]", "-t", f"{length:.3f}", "-c:v", "libx264", "-preset", "slow", "-crf", 17, "-profile:v", "high",
           "-tune", "film", "-g", fps * 2, "-bf", 2, "-maxrate", "16M", "-bufsize", "32M", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
           "-c:a", "aac", "-b:a", "192k", "-ar", 48000, "-ac", 2, "-movflags", "+faststart", out)
    return out


def _still(photo: Path, out: Path, seconds: float, inward: bool) -> Path:
    """A photo that slowly moves closer or away. A wide one stands in front of its own blurred copy, so that less is cut off."""
    from PIL import Image, ImageEnhance, ImageFilter, ImageOps
    try:
        with Image.open(photo) as raw:
            img = ImageOps.exif_transpose(raw).convert("RGB")
    except Exception as exc:
        raise AutomationError("A downloaded file is not a photo") from exc
    full = (1620, 2880)  # larger than the video, so the movement stays smooth
    if img.width > img.height * 0.9:
        page = ImageEnhance.Brightness(ImageOps.fit(img, (270, 480)).filter(ImageFilter.GaussianBlur(14)).resize(full, Image.Resampling.BICUBIC)).enhance(0.45)
        front = ImageOps.fit(img, (full[0], 1800), Image.Resampling.LANCZOS)
        page.paste(front, (0, (full[1] - front.height) // 2))
    else:
        page = ImageOps.fit(img, full, Image.Resampling.LANCZOS, centering=(0.5, 0.35))
    flat = photo.with_suffix(".jpg")
    page.save(flat, quality=94)
    frames = max(2, round(seconds * 30))
    zoom = f"1+0.11*on/{frames}" if inward else f"1.11-0.11*on/{frames}"
    ffmpeg("-i", flat, "-vf", f"zoompan=z='{zoom}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={frames}:s=1080x1920:fps=30,setsar=1,format=yuv420p", "-frames:v", frames, "-c:v", "libx264", "-preset", "veryfast", "-crf", 14, "-video_track_timescale", 90000, out)
    return out


def make_story(scenes: list[tuple[Path, float]], voice: Path, out: Path, *, words: list[Word], title: str, title_seconds: float, headline_font: str, caption_font: str) -> Path:
    """Photos that follow the narration, with captions and a headline. scenes: file and seconds."""
    length = sum(s for _, s in scenes)
    parts = [_still(photo, out.parent / f"scene{i}.mp4", seconds, i % 2 == 0) for i, (photo, seconds) in enumerate(scenes)]
    listing = out.with_suffix(".txt")
    listing.write_text("".join(f"file '{p.resolve()}'\n" for p in parts), "utf-8")
    picture = f"[0:v]setpts=PTS-STARTPTS,eq=saturation=1.06{_captions(out.parent, words, length, caption_font)}{_titles(out.parent, title, '', 'top', headline_font, title_seconds)},format=yuv420p[v]"
    ffmpeg("-f", "concat", "-safe", 0, "-i", listing, "-i", voice, "-filter_complex", f"{picture};[1:a]highpass=f=70,loudnorm=I=-14:TP=-1.5:LRA=11,aresample=48000[s]", "-map", "[v]", "-map", "[s]", "-t", f"{length:.3f}",
           "-c:v", "libx264", "-preset", "medium", "-crf", 19, "-profile:v", "high", "-g", 60, "-maxrate", "12M", "-bufsize", "24M", "-c:a", "aac", "-b:a", "192k", "-ar", 48000, "-ac", 2, "-movflags", "+faststart", out)
    return out


def make_part(clip: Path, out: Path, info: dict[str, Any]) -> float:
    """One whole clip in the common format of a long video, with its own sound. Returns its length."""
    length = min(info["seconds"], 60.0)
    start = (info["seconds"] - length) / 2
    source: list[object] = ["-ss", start, "-t", length, "-i", clip] + ([] if info["sound"] else ["-f", "lavfi", "-t", length, "-i", "anullsrc=r=44100:cl=stereo"])
    ffmpeg(*source, "-filter_complex", f"[0:v]scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:-1:-1,fps=30,setsar=1[v];[{0 if info['sound'] else 1}:a]aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,aresample=async=1:first_pts=0[s]",
           "-map", "[v]", "-map", "[s]", "-t", length, "-c:v", "libx264", "-preset", "fast", "-crf", 18, "-r", 30, "-pix_fmt", "yuv420p", "-video_track_timescale", 90000, "-c:a", "aac", "-b:a", "192k", out)
    return length


def join(parts: list[Path], out: Path, most: float) -> Path:
    """The parts have one format, so they are joined without a second loss of quality."""
    listing = out.with_suffix(".txt")
    listing.write_text("".join(f"file '{p.resolve()}'\n" for p in parts), "utf-8")
    ffmpeg("-f", "concat", "-safe", 0, "-i", listing, "-c", "copy", "-t", most - 1, "-movflags", "+faststart", out)
    return out
