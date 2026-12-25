"""Send the test questions through the running server and count how often the right slide comes back.

Run: OS_NOTES_DATA=../os-notes-rag/data python check_search.py ../os-notes-rag/eval
"""
import asyncio
import json
import os
import sys
import time
from pathlib import Path

from mcp import Client, StdioServerParameters


async def check(questions, label, extra):
    params = StdioServerParameters(command=sys.executable, args=[str(Path(__file__).with_name("os_notes_mcp.py"))],
                                   env={**os.environ, **extra})
    right, times = 0, []
    async with Client(params) as client:
        for q in questions:
            begin = time.perf_counter()
            reply = (await client.call_tool("search_notes", {"query": q["question"]})).structured_content
            times.append(time.perf_counter() - begin)
            right += any(r["unit"] == q["unit"] and r["slide"] in q["slides"] for r in reply["results"])
    print(f"{label}: right slide in the top 5 for {right}/{len(questions)}, "
          f"median {sorted(times)[len(times) // 2] * 1000:.0f} ms ({reply['method']})")


async def main():
    folder = Path(sys.argv[1])
    questions = [q for name in ("questions", "fresh") for q in json.loads((folder / f"{name}.json").read_text())
                 if q["slides"]]
    await check(questions, "Ollama on ", {})
    await check(questions, "Ollama off", {"OLLAMA_URL": "http://127.0.0.1:9"})


asyncio.run(main())
