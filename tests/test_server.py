"""Tests that talk to the server the way an AI app does. They use fake notes, so Ollama is not needed."""
import asyncio
import json
import os
import sys
from pathlib import Path

import pytest
from mcp import Client, StdioServerParameters
from osrag import ollama
from osrag.index import Index

import os_notes_mcp

LONG = " ".join(f"Sentence number {i} explains paging." for i in range(60))
CHUNKS = [
    {"unit": "Unit1", "slide": 3, "title": "Deadlock", "text": "Deadlock needs circular wait."},
    {"unit": "Unit2", "slide": 7, "title": "Paging", "text": LONG[:1000]},
    {"unit": "Unit2", "slide": 7, "title": "Paging", "text": LONG[850:]},
]


@pytest.fixture
def data(tmp_path, monkeypatch):
    Index(CHUNKS, [[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]).save(tmp_path)
    monkeypatch.setenv("OS_NOTES_DATA", str(tmp_path))
    monkeypatch.setattr(ollama, "URL", "http://127.0.0.1:9")  # Ollama is off unless a test says otherwise
    os_notes_mcp._load.cache_clear()
    return tmp_path


def call(tool, **arguments):
    async def go():
        async with Client(os_notes_mcp.server) as client:
            return await client.call_tool(tool, arguments)
    return asyncio.run(go())


def test_tools_are_described_and_read_only():
    async def go():
        async with Client(os_notes_mcp.server) as client:
            return (await client.list_tools()).tools
    tools = asyncio.run(go())
    assert {t.name for t in tools} == {"list_slides", "search_notes", "read_slide"}
    assert all(t.description and t.annotations.read_only_hint for t in tools)


def test_list_slides(data):
    units = call("list_slides").structured_content["result"]
    assert [u["unit"] for u in units] == ["Unit1", "Unit2"]
    assert units[1]["slides"] == [{"slide": 7, "title": "Paging"}]
    assert len(call("list_slides", unit=" unit1 ").structured_content["result"]) == 1


def test_search_uses_the_model_when_it_is_running(data, monkeypatch):
    monkeypatch.setattr(ollama, "embed", lambda texts, kind: [[1.0, 0.0]])
    found = call("search_notes", query="processes stuck forever", limit=1).structured_content
    assert found["method"] == "meaning and words" and found["results"][0]["slide"] == 3


def test_search_still_works_when_ollama_is_off(data):
    found = call("search_notes", query="circular wait").structured_content
    assert found["method"] == "words only" and found["results"][0]["title"] == "Deadlock"
    assert call("search_notes", query="photosynthesis").structured_content["results"] == []


def test_read_slide_joins_the_pieces_without_repeating_text(data):
    assert call("read_slide", unit="unit2", slide=7).structured_content["text"] == LONG


@pytest.mark.parametrize("tool, arguments, message", [
    ("read_slide", {"unit": "Unit1", "slide": 99}, "list_slides"),
    ("read_slide", {"unit": "../../etc/passwd", "slide": 1}, "No text"),
    ("read_slide", {"unit": "Unit1", "slide": 0}, ""),
    ("list_slides", {"unit": "Unit9"}, "no unit"),
    ("search_notes", {"query": "   "}, "empty"),
    ("search_notes", {"query": ""}, ""),
    ("search_notes", {"query": "x" * 501}, ""),
    ("search_notes", {"query": "deadlock", "limit": 1000}, ""),
])
def test_bad_requests_get_a_clear_error(data, tool, arguments, message):
    result = call(tool, **arguments)
    assert result.is_error and message in result.content[0].text


def test_missing_notes_are_explained(monkeypatch, tmp_path):
    monkeypatch.delenv("OS_NOTES_DATA", raising=False)
    assert "OS_NOTES_DATA" in call("list_slides").content[0].text
    monkeypatch.setenv("OS_NOTES_DATA", str(tmp_path / "nothing"))
    assert "osrag build" in call("list_slides").content[0].text


def test_the_real_program_over_stdio(data):
    """Start it as a separate process, exactly as an AI app would."""
    async def go():
        params = StdioServerParameters(
            command=sys.executable, args=[str(Path(os_notes_mcp.__file__))],
            env={**os.environ, "OS_NOTES_DATA": str(data), "OLLAMA_URL": "http://127.0.0.1:9"})
        async with Client(params) as client:
            found = await client.call_tool("search_notes", {"query": "circular wait"})
            prompt = await client.get_prompt("quiz_me", {"topic": "deadlock"})
            return found.structured_content, prompt.messages[0].content.text
    found, prompt = asyncio.run(go())
    assert found["results"][0]["slide"] == 3 and "deadlock" in prompt
    assert json.dumps(found)
