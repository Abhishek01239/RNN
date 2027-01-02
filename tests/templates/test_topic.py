"""Topic to Short with real video editing. Wikipedia, Commons, YouTube and the AI are stand-ins.

REAL_MODELS=1 also runs the real AI and voice models, which are large downloads.
"""
import io
import json
import os
import re
import subprocess
import sys
import types
from urllib.parse import parse_qs

import imageio_ffmpeg
import numpy as np
import pytest
from PIL import Image

SECRETS = {"youtube_client_id": "yt-client", "youtube_client_secret": "yt-secret", "youtube_refresh_token": "yt-refresh"}
TEXT = ("The Wow! signal was a strong narrowband radio signal detected on August 15, 1977, by Ohio State University's Big Ear radio telescope in the United States. It appeared to come from the direction of the constellation Sagittarius. "
        "Astronomer Jerry R. Ehman discovered the anomaly a few days later while reviewing the recorded data. On the computer printout, he circled the reading of the signal's intensity, \"6EQUJ5\", and wrote the comment \"Wow!\" beside it. "
        "The entire signal sequence lasted for the full 72-second window during which Big Ear was able to observe it. The signal has never recurred, and no explanation has been confirmed. ") * 2

SAY = ["A telescope in Ohio heard something strange.", "The pulse lasted the full observing window.", "Aliens from Mars surely wrote this letter.", "Jerry Ehman reviewed recorded printouts days later.", "He circled one reading with excitement.", "Everybody searched again without success.", "No explanation has ever been confirmed."]


def world_text(w):
    return getattr(w, "text", TEXT)


@pytest.fixture
def world(server, monkeypatch):
    """Articles, photos, an AI that invents one line, and YouTube."""
    w = types.SimpleNamespace(articles={"Wow! signal": [], "Magnetar": [], "Ravi Kumar": ["Category:Living people"]}, asked=[], uploads=[], related=["Ravi Kumar", "1970 massacre", "Magnetar"], lines=7, unproven=set(), busy=2, searches=0, own=2, category=4)
    shot = lambda size: (lambda b: (Image.effect_mandelbrot(size, (-2, -1.5, 1, 1.5), 60).convert("RGB").save(b, "JPEG"), b.getvalue())[1])(io.BytesIO())
    wide, tall = shot((1200, 800)), shot((1000, 1500))

    def wiki(call):
        q = {k: v[0] for k, v in parse_qs(call["query"]).items()}
        assert "AutoFlow" in call["headers"]["User-Agent"]
        if "gsrsearch" in q:  # what GitHub's computers really get
            w.searches += 1
            return {"error": {"code": "cirrussearch-too-busy-error"}}
        if q.get("generator") == "images":  # mostly photos that may not be used
            return {"query": {"pages": [photo(1, "CC BY-SA 4.0"), photo(2, "Fair use"), *(photo(i, "CC0") for i in range(3, 3 + w.own))]}}
        if q.get("generator") == "links" and q["prop"] == "info":
            return {"query": {"pages": [{"title": t, "length": 50000} for t in w.related] + [{"title": "Tiny", "length": 900}, {"title": "1977", "length": 90000}]}}
        if q.get("generator") == "links":
            part = [{"title": "Ohio", "pageimage": "Near_31.jpg"}, {"title": "Astronomer (job)", "pageimage": "Near_32.jpg"}] if "gplcontinue" in q else [{"title": "Radio telescope", "pageimage": "Near_30.jpg"}, {"title": "Not mentioned anywhere", "pageimage": "Near_39.jpg"}, {"title": "Chain"}]
            return {"query": {"pages": part}, **({} if "gplcontinue" in q else {"continue": {"gplcontinue": "x|y", "continue": "gplcontinue||"}})}
        title = q["titles"]
        if title not in w.articles:
            return {"query": {"pages": [{"title": title, "missing": True}]}}
        return {"query": {"pages": [{"title": title, "extract": world_text(w), "fullurl": "https://en.wikipedia.org/wiki/" + title.replace(" ", "_"), "categories": [{"title": c} for c in w.articles[title]]}]}}

    def photo(i, licence="CC BY 2.0", title="", mime="image/jpeg", **meta):
        title = title or f"File:Sky {i}.jpg"
        return {"title": title, "imageinfo": [{"width": 3000, "height": 2000, "mime": mime, "url": server.url + "/big.jpg", "thumburl": server.url + ("/wide.jpg" if i % 2 else "/tall.jpg"), "descriptionurl": "https://commons.wikimedia.org/wiki/" + title.replace(" ", "_"),
                "extmetadata": {k: {"value": v} for k, v in {"LicenseShortName": licence, "Artist": f'<a href="x">Maker &amp; Co {i}</a>', "Restrictions": "", **meta}.items()}}]}

    def commons(call):
        q = {k: v[0] for k, v in parse_qs(call["query"]).items()}
        assert "AutoFlow" in call["headers"]["User-Agent"]
        w.busy -= 1
        if w.busy >= 0 or "gsrsearch" in q:
            return {"error": {"code": "cirrussearch-too-busy-error"}}
        if q.get("list") == "categorymembers":
            return {"query": {"categorymembers": [{"title": "Category:Radio signals"}, {"title": "Category:Maps of signals"}]}}
        if q.get("generator") == "categorymembers":
            assert "Maps" not in q["gcmtitle"]
            if q["gcmtitle"] != "Category:Radio signals":
                return {"query": {"pages": []}}
            bad = [photo(11, "CC BY-SA 4.0"), photo(12, "CC BY-NC 2.0"), photo(13, title="File:Map of the sky.png"), photo(14, mime="image/svg+xml"), photo(15, Restrictions="trademarked"), photo(16, Categories="Nude people|Sky")]
            return {"query": {"pages": [*bad, *(photo(i) for i in range(20, 20 + w.category))]}}
        return {"query": {"pages": [photo(int(re.search(r"\d+", t)[0]), title=t.replace("_", " ")) for t in q["titles"].split("|")]}}

    def ai(call):
        text = json.loads(call["body"])["messages"]
        w.asked.append(text)
        if "strict fact checker" in text[1]["content"]:
            lines = re.findall(r"^(\d+)\. (.+)$", text[1]["content"].split("Lines:\n")[1], re.M)
            answer = {"checks": [{"proof": "" if int(i) in w.unproven else "x", "proven": int(i) not in w.unproven, "fixed": "He wrote the comment Wow beside it." if int(i) in w.unproven else s} for i, s in lines]}
        else:
            answer = {"lines": [{"say": SAY[i - 1], "search": "nothing here" if i == 2 else f"night sky {i}"} for i in range(1, w.lines + 1)], "title": "A signal <that> never came back", "description": "One telescope heard it. Nobody knows why.", "tags": ["Wow signal", "space"]}
        return {"choices": [{"message": {"content": "```json\n" + json.dumps(answer) + "\n```"}}]}

    def start(call):
        w.uploads.append(json.loads(call["body"]))
        return 200, {}, {"Location": server.url + "/session"}

    def finish(call):
        w.uploads[-1]["file"] = call["body"]
        return {"id": f"vid{len(w.uploads)}"}
    server.routes |= {"GET /wiki": wiki, "GET /commons": commons, "GET /wide.jpg": wide, "GET /tall.jpg": tall, "POST /v1/chat/completions": ai, "POST /token": {"access_token": "yt-access"}, "POST /upload/youtube/v3/videos": start, "PUT /session": finish}

    class Kokoro:
        def __init__(self, model, voices):
            self.tokenizer = types.SimpleNamespace(phonemize=lambda t, lang: t)

        def create(self, text, voice, speed, lang):
            w.voice = (voice, lang)
            return np.sin(np.arange(24000 * 2) / 20).astype(np.float32) * 0.3, 24000
    if not os.environ.get("REAL_MODELS"):
        module = types.ModuleType("kokoro_onnx")
        module.Kokoro = Kokoro
        monkeypatch.setitem(sys.modules, "kokoro_onnx", module)
    return w


def config(server, **more):
    return {"niche": "custom", "custom_niche": "space mysteries", "topics": "Wow! signal", "shorts_per_day": 1, "length": "30", "voice": "af_heart", "captions": True, "learn": True, "visibility": "private", "use_ai": True, "ai_base_url": server.url + "/v1", "ai_model": "m", **more}


def deployed(deploy, cfg, secrets):
    run = deploy("topic-to-youtube-short", cfg, secrets)
    (run.folder / "models").mkdir()
    for name in ("voice.onnx", "voices.bin"):
        (run.folder / "models" / name).write_bytes(b"")
    return run


def test_topic_becomes_a_short(deploy, server, world, tmp_path):
    world.unproven = {3}
    run = deployed(deploy, config(server), {**SECRETS, "ai_api_key": "ai-key-123"})
    code, out = run()
    assert code == 0, out
    (up,) = world.uploads
    s = up["snippet"]
    assert s["title"] == "A signal that never came back #shorts" and up["status"]["privacyStatus"] == "private"
    for part in ("https://en.wikipedia.org/wiki/Wow!_signal", "CC BY-SA 4.0", "Photos, cropped", "Maker & Co", "CC BY 2.0: https://commons.wikimedia.org/wiki/File:", "Written and voiced with AI", "#shorts"):
        assert part in s["description"]
    shown = {int(x) for x in re.findall(r"File:(?:Sky|Near)_(\d+)\.jpg", s["description"])}
    assert len(shown) == 7 and shown <= {3, 4, 20, 21, 22, 23, 30, 31, 32} and {30, 31} & shown  # only free ones, and also of what the text mentions
    assert "Wikipedia is busy" in out and world.searches == 0
    assert "Fact check changed: 'Aliens from Mars" in out and world.voice == ("af_heart", "en-us")
    assert not any(k in out for k in ("ai-key-123", "yt-refresh"))
    (file,) = (run.folder / "output").glob("*.mp4")
    text = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-i", str(file)], capture_output=True, text=True).stderr
    assert "1080x1920" in text and "Audio: aac" in text and "Duration: 00:00:15" in text and file.read_bytes() == up["file"]
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-ss", "1", "-i", str(file), "-frames:v", "1", "/tmp/topic.png"], check=True)
    assert "already made" in run()[1] and len(world.uploads) == 1


def test_next_topics_are_related_new_and_suitable(deploy, server, world):
    run = deployed(deploy, config(server), {**SECRETS, "ai_api_key": "k-123456"})
    run()
    state = json.loads((run.folder / "state.json").read_text())
    state["day"]["date"] = "2020-01-01"
    (run.folder / "state.json").write_text(json.dumps(state))
    code, out = run()  # its own topic is used, a living person and a massacre are passed over
    assert code == 0 and "Topic: Magnetar" in out and len(world.uploads) == 2
    asked = {parse_qs(c["query"]).get("titles", [""])[0] for c in server.calls if c["path"] == "/wiki"}
    assert "Ravi Kumar" in asked and "1970 massacre" not in asked
    assert len(json.loads((run.folder / "state.json").read_text())["footage"]) == 12  # the line about Mars is left out


def test_a_topic_without_photos_costs_no_script(deploy, server, world):
    world.own = world.category = 0
    run = deployed(deploy, config(server), {**SECRETS, "ai_api_key": "k-123456"})
    code, out = run()
    assert code == 0 and "too few free photos" in out and not world.asked and not world.uploads


def test_unprovable_scripts_are_not_published(deploy, server, world):
    world.unproven = set(range(1, 9))
    run = deployed(deploy, config(server), {**SECRETS, "ai_api_key": "k-123456"})
    code, out = run()
    assert code == 0 and "No Short was made today" in out and not world.uploads


@pytest.mark.skipif(not os.environ.get("REAL_MODELS"), reason="large downloads")
def test_with_the_real_free_models(deploy, server, world):
    run = deploy("topic-to-youtube-short", {**config(server), "use_ai": False, "length": "45", "niche": "space"}, SECRETS)
    (run.folder / "models").mkdir()
    for name, file in (("writer.gguf", "q4b.gguf"), ("voices.bin", "voices-v1.0.bin")):
        if os.path.exists(f"/tmp/tts/{file}"):
            (run.folder / "models" / name).symlink_to(f"/tmp/tts/{file}")
    if os.path.exists("/tmp/tts/arts.json"):
        world.text = json.load(open("/tmp/tts/arts.json"))["Mariana Trench"]
    code, out = run()
    print(out, world.uploads[0]["snippet"]["description"] if world.uploads else "")
    assert code == 0 and len(world.uploads) == 1 and not world.asked
    open("/tmp/real-short.mp4", "wb").write(world.uploads[0]["file"])
