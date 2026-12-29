"""Draft an article for the next topic in a list."""
import re

from llm import chat
from runtime import State, config, lines, need, run, summary, write_output


def main() -> None:
    cfg = config()
    topics, state = lines(need(cfg, "topics")), State()
    topic = next((t for t in topics if not state.seen(t)), None)
    if not topic:
        return summary("Every topic has a draft. Add new topics to continue.")
    system = (f"You are an editor writing for {need(cfg, 'audience')} in a {cfg.get('tone') or 'friendly'} tone. Be specific and "
              "accurate. Never invent quotes, statistics or sources. Mark anything that needs checking with [check].")
    extra = f"\nExtra instructions: {cfg['instructions']}" if cfg.get("instructions") else ""
    outline = chat(cfg, system, f"Write an outline with 4 to 7 headings for an article about: {topic}{extra}")
    words = int(cfg.get("word_count") or 900)
    draft = chat(cfg, system, f"Write the article in Markdown, about {words} words, starting with a # title. "
                              f"Topic: {topic}{extra}\n\nFollow this outline:\n{outline}", temperature=0.7)
    slug = re.sub(r"[\W_]+", "-", topic.lower()).strip("-")[:80] or "article"
    write_output(f"{slug}.md", draft + "\n")
    state.mark(topic)
    left = sum(not state.seen(t) for t in topics)
    summary(f"Drafted '{topic}' ({len(draft.split())} words, {draft.count('[check]')} fact(s) to check). {left} topic(s) left.")


if __name__ == "__main__":
    run(main)
