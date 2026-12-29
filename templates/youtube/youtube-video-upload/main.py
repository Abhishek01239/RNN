"""Upload one video to YouTube."""
from runtime import State, config, lines, need, run, summary
from youtube import access_token, upload


def main() -> None:
    cfg = config()
    url, state = str(need(cfg, "video_url")), State()
    if state.seen(url):
        return summary("This video link was already uploaded. Enter a new link to upload another video.")
    video = upload(access_token(), url, title=str(need(cfg, "title")), description=str(cfg.get("description") or ""),
                   tags=lines(cfg.get("tags")), privacy=cfg.get("privacy") or "private",
                   made_for_kids=bool(cfg.get("made_for_kids")))
    state.mark(url)
    summary(f"Uploaded: https://youtu.be/{video}")


if __name__ == "__main__":
    run(main)
