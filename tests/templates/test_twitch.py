"""The clips automation with real video editing. Twitch and YouTube are stand-ins that enforce the same rules."""
import json
import re
import subprocess
from email.parser import BytesParser

import imageio_ffmpeg
import pytest

SECRETS = {"twitch_client_id": "tw-client", "twitch_client_secret": "tw-secret", "twitch_refresh_token": "tw-refresh",
           "youtube_client_id": "yt-client", "youtube_client_secret": "yt-secret", "youtube_refresh_token": "yt-refresh"}
BASE = {"have_permission": True, "shorts_per_day": 1, "videos_per_day": 0, "short_seconds": 10, "visibility": "private", "show_title": True}


@pytest.fixture(scope="session", autouse=True)
def bundled():
    """The ffmpeg inside the package, as on a user's runner, not the one of this computer."""
    with pytest.MonkeyPatch.context() as m:
        m.delenv("IMAGEIO_FFMPEG_EXE", raising=False)
        imageio_ffmpeg._utils.get_ffmpeg_exe.cache_clear() if hasattr(imageio_ffmpeg._utils.get_ffmpeg_exe, "cache_clear") else None
        yield imageio_ffmpeg.get_ffmpeg_exe()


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

        def add(self, cid, owner="1", views=10, game="g1", title="Insane clutch"):
            self.seen_clips.append({"id": cid, "url": f"https://clips.twitch.tv/{cid}", "broadcaster_id": owner, "broadcaster_name": {"1": "Asha", "2": "Other"}.get(owner, "Me"),
                                    "game_id": game, "title": title, "view_count": views, "duration": 24.0})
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
    assert snippet["title"] == "Insane clutch 🔥 | Asha" and status["privacyStatus"] == "private" and "publishAt" not in status
    assert "https://clips.twitch.tv/top" in snippet["description"] and "https://www.twitch.tv/asha" in snippet["description"] and "#Shorts #Twitch #Minecraft" in snippet["description"]
    size, seconds, colour, sound = look(bundled, up["file"], tmp_path, 5)
    assert size == (1080, 1920) and 9.5 < seconds < 10.5 and colour == "red" and sound  # the loud part was chosen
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


def test_several_shorts_are_spread_over_the_day(deploy, twitch):
    twitch.add("a", owner="77", views=3)
    twitch.add("b", owner="77", views=2)
    run = deploy("twitch-clips-to-youtube", {**BASE, "shorts_per_day": 2, "visibility": "public", "hours_between": 3, "layout": "crop"}, SECRETS)
    code, out = run()
    first, second = (u["meta"]["status"] for u in twitch.uploads)
    assert code == 0 and first["privacyStatus"] == "public" and second["privacyStatus"] == "private" and second["publishAt"].endswith("Z"), out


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


def test_longer_video(deploy, twitch, bundled, tmp_path):
    for i in range(3):
        twitch.add(f"c{i}", views=i)
    run = deploy("twitch-clips-to-youtube", {**BASE, "streamers": "asha", "shorts_per_day": 0, "videos_per_day": 1, "clips_per_video": 3}, SECRETS)
    code, out = run()
    assert code == 0, out
    size, seconds, _, sound = look(bundled, twitch.uploads[0]["file"], tmp_path)
    text = twitch.uploads[0]["meta"]["snippet"]["description"]
    assert size == (1920, 1080) and 71 < seconds < 73 and sound and "#Shorts" not in text and text.count("clips.twitch.tv/") == 3


def test_ai_title_and_captions(deploy, twitch, server, bundled, tmp_path):
    twitch.add("a")
    asked = []

    def speech(call):
        asked.append(call)
        return {"words": [{"word": w, "start": i * 0.8, "end": i * 0.8 + 0.6} for i, w in enumerate("no way he did {that} again".split())]}
    server.routes |= {"POST /v1/audio/transcriptions": speech, "POST /v1/chat/completions": {"choices": [{"message": {"content": '{"title": "He did it again"}'}}]}}
    cfg = {**BASE, "streamers": "asha", "use_ai": True, "captions": True, "ai_base_url": server.url + "/v1", "ai_model": "m", "speech_model": "w"}
    run = deploy("twitch-clips-to-youtube", cfg, {**SECRETS, "ai_api_key": "ai-key-123"})
    code, out = run()
    assert code == 0 and twitch.uploads[0]["meta"]["snippet"]["title"] == "He did it again", out
    form = BytesParser().parsebytes(b"Content-Type: " + asked[0]["headers"]["Content-Type"].encode() + b"\r\n\r\n" + asked[0]["body"])
    assert {p.get_param("name", header="content-disposition") for p in form.get_payload()} == {"file", "model", "response_format", "timestamp_granularities[]"}
    (tmp_path / "short.mp4").write_bytes(twitch.uploads[0]["file"])
    subprocess.run([bundled, "-v", "error", "-y", "-ss", "1", "-i", str(tmp_path / "short.mp4"), "-frames:v", "1", "/tmp/short.png"], check=True)
    twitch.add("b", views=1)  # a broken AI provider must not stop the upload
    server.routes["POST /v1/chat/completions"] = server.routes["POST /v1/audio/transcriptions"] = (500, "down")
    run.config({**cfg, "shorts_per_day": 2})
    code, out = run()
    assert code == 0 and twitch.uploads[1]["meta"]["snippet"]["title"] == "Insane clutch | Asha" and "No captions for this clip" in out
