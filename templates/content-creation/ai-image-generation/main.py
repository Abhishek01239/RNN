"""Generate images from a list of prompts."""
import base64
import re

from runtime import AutomationError, State, config, download, lines, need, request, run, secret, summary, write_output


def generate(cfg: dict, prompt: str) -> bytes:
    base = str(need(cfg, "ai_base_url")).rstrip("/")
    res = request("POST", f"{base}/images/generations", what="The AI provider", timeout=300,
                  headers={"Authorization": f"Bearer {secret('ai_api_key')}"},
                  json={"model": need(cfg, "ai_model"), "prompt": prompt, "n": 1, "size": cfg.get("size") or "1024x1024"})
    try:
        item = res.json()["data"][0]
        return base64.b64decode(item["b64_json"]) if item.get("b64_json") else download(item["url"], 30)
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise AutomationError("The AI provider did not return an image. Check that the model can create images.") from exc


def main() -> None:
    cfg = config()
    state, made = State(), []
    todo = [p for p in lines(need(cfg, "prompts")) if not state.seen(p)][: int(cfg.get("max_images") or 1)]
    for prompt in todo:
        data = generate(cfg, f"{prompt}. {cfg['style']}" if cfg.get("style") else prompt)
        kind = "png" if data[:4] == b"\x89PNG" else "webp" if data[8:12] == b"WEBP" else "jpg"
        slug = re.sub(r"[\W_]+", "-", prompt.lower()).strip("-")[:60] or "image"
        made.append(write_output(f"{slug}.{kind}", data).name)
        state.mark(prompt)
    summary("Created:\n" + "\n".join(f"- {m}" for m in made) if made else "Every prompt has an image. Add new prompts to continue.")


if __name__ == "__main__":
    run(main)
