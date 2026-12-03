"""内置联网工具 web_search / web_fetch（DeepSeek Search & Fetch，todo 32）：用 httpx.MockTransport 模拟接口。"""
import json
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from loongcli.core.provider import ProviderConfig
from loongcli.tools.web_search import WebFetchTool, WebSearchTool, build_web_tools


def _transport(handler, calls):
    def wrapped(request: httpx.Request):
        calls.append((request.url.path, json.loads(request.content), request.headers.get("authorization")))
        return handler(request)
    return httpx.MockTransport(wrapped)


@pytest.fixture(autouse=True)
def _no_sleep():
    with patch("loongcli.tools.web_search.asyncio.sleep", new_callable=AsyncMock):
        yield


@pytest.mark.asyncio
async def test_search_formats_results_and_uses_deepseek_key():
    calls = []
    payload = {"results": [
        {"title": "DeepSeek V4 发布", "url": "https://example.com/a", "site_name": "Example", "date": "2026-06-01T00:00:00+00:00",
         "summary": "发布了 V4 模型。" * 3, "snippet": "短摘要"},
        {"title": "无摘要条目", "url": "https://example.com/b", "snippet": "只有短摘要"},
    ]}
    tool = WebSearchTool("sk-ds", "https://api.deepseek.com",
                         _transport(lambda r: httpx.Response(200, json=payload), calls))
    out = await tool.execute(query="DeepSeek V4 发布", count=99)
    path, body, auth = calls[0]
    assert path == "/v1/tools/search" and auth == "Bearer sk-ds"
    assert body == {"query": "DeepSeek V4 发布", "count": 20}   # count 夹到 20
    assert "1. DeepSeek V4 发布" in out and "https://example.com/a" in out and "2026-06-01" in out
    assert "只有短摘要" in out                                    # 没有 summary 时退回 snippet


@pytest.mark.asyncio
async def test_base_url_with_v1_suffix_normalized():
    calls = []
    tool = WebSearchTool("k", "https://api.deepseek.com/v1/", _transport(lambda r: httpx.Response(200, json={"results": []}), calls))
    out = await tool.execute(query="x")
    assert calls[0][0] == "/v1/tools/search"
    assert "没有搜到" in out


@pytest.mark.asyncio
async def test_search_rejects_bad_query_without_calling_api():
    calls = []
    tool = WebSearchTool("k", "https://api.deepseek.com", _transport(lambda r: httpx.Response(200, json={}), calls))
    assert "不能为空" in await tool.execute(query="  ")
    assert "超过 128 字" in await tool.execute(query="字" * 129)
    assert calls == []


@pytest.mark.asyncio
async def test_429_retried_then_succeeds():
    calls, n = [], {"i": 0}

    def handler(r):
        n["i"] += 1
        return httpx.Response(429, json={"error": {"message": "qps"}}) if n["i"] < 3 else httpx.Response(200, json={"results": []})
    tool = WebSearchTool("k", "https://api.deepseek.com", _transport(handler, calls))
    out = await tool.execute(query="x")
    assert len(calls) == 3 and "没有搜到" in out


@pytest.mark.asyncio
async def test_402_not_retried_and_explained():
    calls = []
    tool = WebSearchTool("k", "https://api.deepseek.com",
                         _transport(lambda r: httpx.Response(402, json={"error": {"message": "Insufficient Balance"}}), calls))
    out = await tool.execute(query="x")
    assert len(calls) == 1
    assert "HTTP 402" in out and "余额不足" in out and "Insufficient Balance" in out


@pytest.mark.asyncio
async def test_fetch_returns_markdown_and_explains_404():
    calls = []
    ok = WebFetchTool("k", "https://api.deepseek.com",
                      _transport(lambda r: httpx.Response(200, json={"title": "T", "content": "正文内容"}), calls))
    out = await ok.execute(url="https://example.com/a")
    assert calls[0][0] == "/v1/tools/fetch" and calls[0][1] == {"url": "https://example.com/a"}
    assert out.startswith("# T") and "正文内容" in out
    gone = WebFetchTool("k", "https://api.deepseek.com", _transport(lambda r: httpx.Response(404, json={}), []))
    assert "HTTP 404" in await gone.execute(url="https://example.com/x")
    assert "只接受 http/https" in await ok.execute(url="file:///etc/passwd")


def test_registered_only_when_deepseek_provider_has_key():
    with_key = {"deepseek": ProviderConfig(name="deepseek", api_key="sk", base_url="https://api.deepseek.com")}
    assert [t.name for t in build_web_tools(with_key)] == ["web_search", "web_fetch"]
    assert build_web_tools({"deepseek": ProviderConfig(name="deepseek", api_key="", base_url="https://x")}) == []
    assert build_web_tools({"qwen": ProviderConfig(name="qwen", api_key="q", base_url="https://x")}) == []
