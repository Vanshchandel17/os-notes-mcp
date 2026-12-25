# OS Notes MCP

An [MCP](https://modelcontextprotocol.io) server that lets AI apps such as Claude search and read my lecture slides. Ask "what do my notes say about deadlock?" and the AI looks it up and names the slide.

It uses the search from my other project, [os-notes-rag](https://github.com/Vanshchandel17/os-notes-rag).

## Tools

All three only read. They cannot change or delete anything.

| Tool | What it does |
|---|---|
| `search_notes` | Finds the slides that best match a question |
| `read_slide` | Reads the full text of one slide |
| `list_slides` | Lists the units and slide titles |

There is also a `quiz_me` prompt that makes practice questions from the notes.

## Results

I sent 60 questions about my Operating Systems slides through the running server and checked whether the right slide came back in the top 5:

| | Right slide | Median time |
|---|---|---|
| Ollama running (meaning and words) | 59/60 | 55 ms |
| Ollama off (words only) | 58/60 | 7 ms |

Measured on an Apple M2 with 16 GB. This scores the search, not the AI's final answer.

## Set it up

Needs Python 3.10+. [Ollama](https://ollama.com) with `nomic-embed-text` is needed to build the index.

1. Follow [os-notes-rag](https://github.com/Vanshchandel17/os-notes-rag) and run `python -m osrag build` on your own slides.
2. Install this server:

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[test]"
```

3. Add it to Claude Code, with your own full paths:

```bash
claude mcp add os-notes --env OS_NOTES_DATA=/path/to/os-notes-rag/data -- /path/to/os-notes-mcp/.venv/bin/os-notes-mcp
```

Other MCP apps need the same command and the same `OS_NOTES_DATA` setting.

## Good to know

- The server runs on your computer, but the slide text it returns goes to the AI app you connect. If that app uses a cloud model, the text goes there too.
- If Ollama is off, search falls back to matching words instead of failing.
- It reads slide text and tables, not pictures.

## Tests

```bash
.venv/bin/python -m pytest     # 15 tests, no Ollama needed
```

One of them starts the server as a separate program and talks to it the way an AI app does.

Built with help from Claude Code.
