"""The clips automation with real video editing. Twitch and YouTube are stand-ins that enforce the same rules."""
import json
import re
import subprocess
import sys
import types
from datetime import datetime, timedelta, timezone

import imageio_ffmpeg
import pytest

SECRETS = {"twitch_client_id": "tw-client", "twitch_client_secret": "tw-secret", "twitch_refresh_token": "tw-refresh",
           "youtube_client_id": "yt-client", "youtube_client_secret": "yt-secret", "youtube_refresh_token": "yt-refresh"}
BASE = {"have_permission": True, "start_from": "recent", "shorts_per_day": 1, "videos_per_day": 0, "visibility": "private", "show_title": True, "captions": True, "learn": False, "layout": "auto", "punch_ins": True, "headline_font": "luckiest", "caption_font": "luckiest"}


@pytest.fixture(scope="session", autouse=True)
def bundled():
    """The ffmpeg inside the package, as on a user's runner, not the one of this computer."""
    with pytest.MonkeyPatch.context() as m:
        m.delenv("IMAGEIO_FFMPEG_EXE", raising=False)
        imageio_ffmpeg._utils.get_ffmpeg_exe.cache_clear() if hasattr(imageio_ffmpeg._utils.get_ffmpeg_exe, "cache_clear") else None
        yield imageio_ffmpeg.get_ffmpeg_exe()


@pytest.fixture(autouse=True)
def speech(monkeypatch):
    """The speech model is a large download, so a stand-in says these words."""
    words = [(12.2, 12.5, "no"), (12.5, 12.9, "way"), (13.0, 13.3, "he"), (13.3, 13.7, "did"), (13.7, 14.0, "{that}"), (16.0, 16.4, "lets"), (16.4, 16.8, "go!")]

    class Model:
        def __init__(self, name, **kw):
            assert name == "small" and kw["download_root"]

        def transcribe(self, path, **_):
            return [types.SimpleNamespace(words=[types.SimpleNamespace(start=a, end=b, word=" " + w) for a, b, w in words])], None
    module = types.ModuleType("faster_whisper")
    module.WhisperModel = Model
    monkeypatch.setitem(sys.modules, "faster_whisper", module)


@pytest.fixture(scope="session")
def clip(tmp_path_factory, bundled):
    """24 seconds, blue at first, then red and loud from second 12 to 22."""
    path = tmp_path_factory.mktemp("v") / "clip.mp4"
    subprocess.run([bundled, "-v", "error", "-f", "lavfi", "-i", "color=c=blue:s=1280x720:r=30:d=24", "-f", "lavfi", "-i", "sine=f=300:d=24",
                    "-filter_complex", "[0:v]drawbox=c=red:t=fill:enable='between(t,12,22)'[v];[1:a]volume='if(between(t,12,22),1,0.03)':eval=frame[a]",
                    "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", str(path)], check=True)
    return path.read_bytes()


@pytest.fixture
def twitch(server, clip):
    class Fake:
        editor_of, uploads, seen_clips = {"77", "1"}, [], []

        def add(self, cid, owner="1", views=10, game="g1", title="Insane clutch", made="2026-12-30T10:00:00Z"):
            self.seen_clips.append({"id": cid, "url": f"https://clips.twitch.tv/{cid}", "broadcaster_id": owner, "broadcaster_name": {"1": "Asha", "2": "Other"}.get(owner, "Me"),
                                    "game_id": game, "title": title, "view_count": views, "duration": 24.0, "created_at": made})
    fake = Fake()
    fake.uploads, fake.seen_clips = [], []

    def q(call, key):
        from urllib.parse import parse_qs
        return parse_qs(call["query"]).get(key, [])

    def helix(handler):
        def checked(call):
            assert call["headers"]["Authorization"] == "Bearer tw-access" and call["headers"]["Client-Id"] == "tw-client"
            return handler(call)
        return checked

    def download(call):
        if q(call, "editor_id") != ["77"] or q(call, "broadcaster_id")[0] not in fake.editor_of:
            return 403, {"message": "The user is not an editor for the specified broadcaster."}
        return {"data": [{"clip_id": q(call, "clip_id")[0], "landscape_download_url": f"{server.url}/file.mp4", "portrait_download_url": None}]}

    def start(call):
        fake.uploads.append({"meta": json.loads(call["body"])})
        return 200, {}, {"Location": server.url + "/session"}

    def finish(call):
        fake.uploads[-1]["file"] = call["body"]
        return {"id": f"vid{len(fake.uploads)}"}
    users = {"asha": "1", "other": "2", "me": "77"}
    games = {"g1": "Minecraft", "g2": "Grand Theft Auto V"}
    server.routes |= {
        "POST /id/oauth2/token": {"access_token": "tw-access"},
        "GET /id/oauth2/validate": lambda c: {"client_id": "tw-client", "login": "me", "user_id": "77", "scopes": ["channel:manage:clips", "editor:manage:clips"]} if c["headers"]["Authorization"] == "OAuth tw-access" else (401, {}),
        "GET /helix/users": helix(lambda c: {"data": [{"id": users[n], "login": n, "display_name": n.title()} for n in q(c, "login") if n in users]}),
        "GET /helix/games": helix(lambda c: {"data": [{"id": i, "name": n} for i, n in games.items() if i in q(c, "id") or n in q(c, "name")]}),
        "GET /helix/clips": helix(lambda c: {"data": [x for x in fake.seen_clips if [x["broadcaster_id"]] == q(c, "broadcaster_id")], "pagination": {}}),
        "GET /helix/clips/downloads": helix(download), "GET /file.mp4": clip,
        "POST /token": {"access_token": "yt-access"}, "POST /upload/youtube/v3/videos": start, "PUT /session": finish}
    return fake


def look(ffmpeg, data, tmp_path, at=2):
    """Size, length and the colour in the middle of the picture."""
    path = tmp_path / "result.mp4"
    path.write_bytes(data)
    text = subprocess.run([ffmpeg, "-i", str(path)], capture_output=True, text=True).stderr
    size = tuple(map(int, re.search(r"Video:.*?(\d{3,4})x(\d{3,4})", text).groups()))
    h, m, s = re.search(r"Duration: (\d+):(\d+):([\d.]+)", text).groups()
    pixel = subprocess.run([ffmpeg, "-v", "error", "-ss", str(at), "-i", str(path), "-vf", "crop=20:20,scale=1:1", "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
    return size, int(m) * 60 + float(s), "red" if pixel[0] > 150 > pixel[2] else "blue", "Audio: aac" in text


def test_short_from_the_best_clip(deploy, twitch, bundled, tmp_path):
    twitch.add("low", views=5)
    twitch.add("top", views=900, title="Insane <clutch> 🔥")
    twitch.add("wrong", views=9999, game="g2")
    run = deploy("twitch-clips-to-youtube", {**BASE, "streamers": "https://www.twitch.tv/Asha", "games": "Minecraft"}, SECRETS)
    code, out = run()
    assert code == 0, out
    assert not any(s in out for s in ("tw-access", "tw-refresh", "yt-access"))
    (up,) = twitch.uploads
    snippet, status = up["meta"]["snippet"], up["meta"]["status"]
    assert snippet["title"] == "Insane clutch 🔥 | Asha #shorts" and snippet["categoryId"] == "20" and status["privacyStatus"] == "private" and "publishAt" not in status
    assert "https://clips.twitch.tv/top" in snippet["description"] and "https://www.twitch.tv/asha" in snippet["description"] and "#shorts #Minecraft" in snippet["description"]
    size, seconds, _, sound = look(bundled, up["file"], tmp_path, 5)
    assert size == (1080, 1920) and 12.3 < seconds < 20.2 and sound and "blur layout" in out and "7 words" in out
    level = subprocess.run([bundled, "-hide_banner", "-i", str(tmp_path / "result.mp4"), "-af", "ebur128", "-f", "null", "-"], capture_output=True, text=True).stderr
    assert -16 < float(re.findall(r"I:\s+(-[\d.]+) LUFS", level)[-1]) < -12
    assert not list(run.folder.glob("tmp*"))
    code, out = run()  # the daily number is reached
    assert "already uploaded" in out and len(twitch.uploads) == 1
    state = json.loads((run.folder / "state.json").read_text())
    state["day"]["date"] = "2020-01-01"
    (run.folder / "state.json").write_text(json.dumps(state))
    run()  # the next day: the next clip, never the same one
    assert "clips.twitch.tv/low" in twitch.uploads[1]["meta"]["snippet"]["description"]
    state["day"]["date"], state["seen"] = "2020-01-01", ["top", "low"]
    (run.folder / "state.json").write_text(json.dumps(state))
    code, out = run()
    assert code == 0 and "No new clips match" in out


def test_facecam_goes_on_top(deploy, twitch, server, bundled, tmp_path):
    """A real face (NASA portrait, public domain) in the corner of the clip is found by the real model."""
    data = pytest.importorskip("skimage.data")
    from PIL import Image
    Image.fromarray(data.astronaut()).crop((100, 0, 400, 200)).save(tmp_path / "face.png")
    subprocess.run([bundled, "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=1280x720:r=60:d=20", "-loop", "1", "-t", "20", "-i", str(tmp_path / "face.png"), "-f", "lavfi", "-i", "sine=f=200:d=20",
                    "-filter_complex", "[0:v][1:v]overlay=20:500[v];[2:a]volume='if(between(t,12,12.6),1,0.02)':eval=frame[a]", "-map", "[v]", "-map", "[a]", "-t", "20", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(tmp_path / "cam.mp4")], check=True)
    server.routes["GET /file.mp4"] = (tmp_path / "cam.mp4").read_bytes()
    twitch.add("cam", title="He really did it this time and nobody could believe it")
    code, out = deploy("twitch-clips-to-youtube", {**BASE, "streamers": "asha"}, SECRETS)()
    assert code == 0 and "split layout" in out, out
    (tmp_path / "cam-short.mp4").write_bytes(twitch.uploads[0]["file"])
    text = subprocess.run([bundled, "-i", str(tmp_path / "cam-short.mp4")], capture_output=True, text=True).stderr
    assert "60 fps" in text and "1080x1920" in text
    subprocess.run([bundled, "-v", "error", "-y", "-ss", "10.6", "-i", str(tmp_path / "cam-short.mp4"), "-frames:v", "1", "/tmp/split.png"], check=True)


def test_several_shorts_are_spread_over_the_day(deploy, twitch):
    twitch.add("a", owner="77", views=3)
    twitch.add("b", owner="77", views=2)
    run = deploy("twitch-clips-to-youtube", {**BASE, "shorts_per_day": 2, "visibility": "public", "hours_between": 3, "layout": "crop", "learn": True}, SECRETS)
    code, out = run()
    first, second = (u["meta"]["status"] for u in twitch.uploads)
    assert code == 0 and first["privacyStatus"] == "public" and second["privacyStatus"] == "private" and second["publishAt"].endswith("Z"), out
    waiting = json.loads((run.folder / "state.json").read_text())["learning"]["waiting"]
    assert [w["video"] for w in waiting] == ["vid1", "vid2"] and set(waiting[0]["choices"]) == {"layout", "punch_ins", "headline_font", "caption_font", "clip_length", "moment_style"}


def test_learns_from_analytics(deploy, twitch, server):
    choices = lambda font: {"layout": "blur", "punch_ins": "on", "headline_font": font, "caption_font": "anton", "clip_length": "short", "moment_style": "audio"}
    at = lambda **k: (datetime.now(timezone.utc) - timedelta(**k)).isoformat()
    run = deploy("twitch-clips-to-youtube", {**BASE, "streamers": "asha", "learn": True}, SECRETS)
    state = {"learning": {"arms": {}, "views": [], "scored": 0, "waiting": [{"video": "good", "at": at(days=5), "choices": choices("bangers")}, {"video": "bad", "at": at(days=4), "choices": choices("bebas")},
                                                                         {"video": "fresh", "at": at(hours=10), "choices": choices("anton")}, {"video": "silent", "at": at(days=6), "choices": choices("anton")}, {"video": "old", "at": at(days=40), "choices": choices("anton")}]}}
    (run.folder / "state.json").write_text(json.dumps(state))
    server.routes["GET /v2/reports"] = (403, {"error": "API not enabled"})
    code, out = run()
    assert code == 0 and "Learning is waiting" in out  # never stops the uploads
    names = ["video", "views", "engagedViews", "averageViewPercentage", "averageViewDuration", "subscribersGained", "likes"]
    server.routes["GET /v2/reports"] = {"columnHeaders": [{"name": n} for n in names], "rows": [["good", 5000, 4000, 95.0, 30, 20, 300], ["bad", 100, 50, 30.0, 8, 0, 1]]}
    code, out = run()
    mind = json.loads((run.folder / "state.json").read_text())["learning"]
    arms = mind["arms"]["headline_font"]
    assert "Learned from good" in out and mind["scored"] == 2 and [w["video"] for w in mind["waiting"]] == ["fresh", "silent"]
    assert arms["bangers"][0] / sum(arms["bangers"][:2]) > 0.55 > 0.45 > arms["bebas"][0] / sum(arms["bebas"][:2]) and arms["anton"][2] == 0
    call = [c for c in server.calls if c["path"] == "/v2/reports"][-1]
    assert "ids=channel%3D%3DMINE" in call["query"] and "fresh" not in call["query"] and call["headers"]["Authorization"] == "Bearer yt-access"


def test_only_with_the_streamers_permission(deploy, twitch):
    twitch.add("x", owner="2")
    twitch.add("y", owner="2")
    run = deploy("twitch-clips-to-youtube", {**BASE, "streamers": "other"}, SECRETS)
    code, out = run()
    assert code == 1 and "ask the streamer to add me as an Editor" in out and not twitch.uploads
    twitch.add("mine", owner="1", views=1)
    run.config({**BASE, "streamers": "other\nasha"})
    code, out = run()  # one refused channel does not stop the others
    assert code == 0 and "Skipped Other" in out and "clips.twitch.tv/mine" in twitch.uploads[0]["meta"]["snippet"]["description"]
    run.config({**BASE, "have_permission": False})
    assert "Confirm in the settings" in run()[1]
    run.config({**BASE, "games": "Minecarft", "shorts_per_day": 5})
    assert "Twitch has no game with this name: minecarft" in run()[1]


def test_long_video(deploy, twitch, bundled, tmp_path):
    for i in range(3):
        twitch.add(f"c{i}", views=i)
    cfg = {**BASE, "streamers": "asha", "shorts_per_day": 0, "videos_per_day": 1, "long_minutes": 2}
    run = deploy("twitch-clips-to-youtube", cfg, SECRETS)
    code, out = run()
    assert code == 0 and "No long video today: 1 of 2 minutes" in out and not twitch.uploads  # not enough clips, and none is used up
    run.config({**cfg, "long_minutes": 1})
    code, out = run()
    assert code == 0, out
    size, seconds, _, sound = look(bundled, twitch.uploads[0]["file"], tmp_path)
    snippet = twitch.uploads[0]["meta"]["snippet"]
    assert size == (1920, 1080) and 70 < seconds < 73.5 and sound and "shorts" not in snippet["title"].lower() + snippet["description"].lower()
    assert "0:00 Insane clutch (twitch.tv/asha)" in snippet["description"] and "0:48 " in snippet["description"]


def test_ai_picks_and_titles(deploy, twitch, server):
    twitch.add("ad", views=50, title="Use my code")
    twitch.add("a", views=10)
    asked = []

    def answer(call):
        asked.append(json.loads(call["body"])["messages"][1]["content"])
        good = "Use my code" not in asked[-1]
        return {"choices": [{"message": {"content": json.dumps({"score": 8 if good else 1, "start": 5, "end": 22, "moment_type": "clutch", "peak": 14, "title": "He did it AGAIN 😱", "description": "Watch the end", "hashtags": ["clutch"], "tags": ["win"]})}}]}
    server.routes["POST /v1/chat/completions"] = answer
    cfg = {**BASE, "streamers": "asha", "use_ai": True, "ai_base_url": server.url + "/v1", "ai_model": "m"}
    run = deploy("twitch-clips-to-youtube", cfg, {**SECRETS, "ai_api_key": "ai-key-123"})
    code, out = run()
    snippet = twitch.uploads[0]["meta"]["snippet"]
    assert code == 0 and snippet["title"] == "He did it AGAIN 😱 #shorts" and "Watch the end" in snippet["description"] and "#clutch" in snippet["description"], out
    assert "AI skipped 'Use my code': 1 of 10" in out and "clutch, blur layout" in out and "no way he did" in asked[0]
    twitch.add("b", views=1)  # a broken AI provider must not stop the upload
    server.routes["POST /v1/chat/completions"] = (500, "down")
    run.config({**cfg, "shorts_per_day": 2})
    code, out = run()
    assert code == 0 and twitch.uploads[1]["meta"]["snippet"]["title"] == "Insane clutch | Asha #shorts" and "Continued without AI" in out


def test_old_clips_are_never_used_by_default(deploy, twitch, server):
    twitch.add("old", views=9999, made=f"{datetime.now(timezone.utc) - timedelta(hours=1):%Y-%m-%dT%H:%M:%SZ}")
    cfg = {k: v for k, v in BASE.items() if k != "start_from"} | {"streamers": "asha", "visibility": "public"}
    run = deploy("twitch-clips-to-youtube", cfg, SECRETS)
    code, out = run()
    assert code == 0 and "Nothing was uploaded" in out and not twitch.uploads and not any("helix" in c["path"] for c in server.calls)
    code, out = run()
    assert code == 0 and "No new clips match" in out and not twitch.uploads
    twitch.add("fresh", views=1, made=f"{datetime.now(timezone.utc) + timedelta(seconds=5):%Y-%m-%dT%H:%M:%SZ}")
    code, out = run()
    assert code == 0 and len(twitch.uploads) == 1 and "clips.twitch.tv/fresh" in twitch.uploads[0]["meta"]["snippet"]["description"]


DRIVE = {**BASE, "source": "drive", "drive_folder": "https://drive.google.com/drive/folders/ROOTfolder123?usp=sharing", "credit": "@Asha_Plays", "clip_game": "Minecraft"}
DRIVE_KEYS = {k: v for k, v in SECRETS.items() if k.startswith("youtube")} | {"drive_client_id": "d-client", "drive_client_secret": "d-secret", "drive_refresh_token": "d-refresh"}


@pytest.fixture
def drive(server, twitch, clip):
    """One folder with a streamer's folder in it. Any Twitch call fails the test."""
    from urllib.parse import parse_qs
    kind, folder = "video/mp4", "application/vnd.google-apps.folder"
    inside = {"ROOTfolder123": [], "SUBfolder1234": []}

    def add(fid, name, where="ROOTfolder123", day=1, seconds=24, **more):
        inside[where].append({"id": fid, "name": name, "mimeType": more.pop("mime", kind), "size": "1000", "createdTime": f"2026-12-{day:02}T00:00:00Z", "videoMediaMetadata": {"durationMillis": str(seconds * 1000)}, **more})
        server.routes[f"GET /drive/v3/files/{fid}"] = lambda c: clip if "alt=media" in c["query"] and c["headers"]["Authorization"] == "Bearer yt-access" else (403, {})

    def listing(call):
        q = parse_qs(call["query"])
        assert call["headers"]["Authorization"] == "Bearer yt-access" and "trashed = false" in q["q"][0]
        files = inside[q["q"][0].split("'")[1]]
        at = int(q.get("pageToken", ["0"])[0])
        return {"files": files[at:at + 2], **({"nextPageToken": str(at + 2)} if at + 2 < len(files) else {})}
    for path in [r for r in server.routes if "helix" in r or "/id/" in r]:
        del server.routes[path]
    server.routes |= {"GET /drive/v3/files": listing, "GET /drive/v3/files/ROOTfolder123": {"mimeType": folder}, "GET /drive/v3/files/justAvideo123": {"mimeType": kind}}
    return types.SimpleNamespace(add=add, folder=folder)


def test_clips_from_a_drive_folder(deploy, twitch, drive, server, bundled, tmp_path):
    drive.add("second", "He_did it <again>.mp4", day=5)
    drive.add("SUBfolder1234", "OtherStreamer", mime=drive.folder)
    drive.add("bad-folder", "Clips from Ravi!", mime=drive.folder)
    drive.add("first", "Wild save.mov", where="SUBfolder1234", day=2)
    drive.add("stream", "Whole stream.mp4", seconds=9000)
    drive.add("locked", "Locked.mp4", capabilities={"canDownload": False})
    run = deploy("twitch-clips-to-youtube", {**DRIVE, "shorts_per_day": 5}, DRIVE_KEYS)
    code, out = run()
    assert code == 0, out
    a, b = (u["meta"]["snippet"] for u in twitch.uploads)
    assert a["title"] == "Wild save | OtherStreamer #shorts" and "https://www.twitch.tv/otherstreamer" in a["description"]
    assert b["title"] == "He did it again | Asha_Plays #shorts" and "https://www.twitch.tv/asha_plays" in b["description"] and "#Minecraft" in b["description"] and "drive" not in b["description"].lower()
    for text in ("Skipped 'Whole stream.mp4'", "Skipped 'Locked.mp4'", "Skipped the folder 'Clips from Ravi!'", "2 videos, 2 not used yet"):
        assert text in out
    assert look(bundled, twitch.uploads[1]["file"], tmp_path)[0] == (1080, 1920) and "yt-access" not in out and "d-refresh" not in out
    assert not any("helix" in c["path"] for c in server.calls) and all(c["method"] == "GET" for c in server.calls if "/drive/" in c["path"])
    code, out = run()  # every file is used once
    assert code == 0 and "No new videos in your Google Drive folder" in out and len(twitch.uploads) == 2


def test_drive_problems_are_explained(deploy, twitch, drive, server):
    run = deploy("twitch-clips-to-youtube", DRIVE, DRIVE_KEYS)
    for link, text in (("https://drive.google.com/drive/folders/unknownFolder9", "no such folder"), ("https://drive.google.com/file/d/x?id=justAvideo123", "This link opens a file"), ("https://drive.google.com/", "not a link")):
        run.config({**DRIVE, "drive_folder": link})
        code, out = run()
        assert code == 1 and text in out, out
    run.config(DRIVE)
    server.routes["GET /drive/v3/files/ROOTfolder123"] = (403, {"error": {"errors": [{"reason": "accessNotConfigured"}]}})
    assert "API is switched off" in run()[1]
    server.routes["GET /drive/v3/files/ROOTfolder123"] = {"mimeType": drive.folder}
    drive.add("broken", "Broken.mp4", day=1)
    drive.add("good", "Good one.mp4", day=2)
    server.routes["GET /drive/v3/files/broken"] = b"this is not a video"
    code, out = run()  # one broken file does not stop the others
    assert code == 0 and "Skipped 'Broken'" in out and twitch.uploads[0]["meta"]["snippet"]["title"].startswith("Good one"), out
