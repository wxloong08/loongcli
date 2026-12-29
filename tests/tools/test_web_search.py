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


@pytest.mark.asyncio
async def test_search_count_zero_and_negative_clamp_monotonically():
    """count=0 不得因 falsy 跳回默认值 5，应与负数一致单调夹到下界 1。"""
    calls = []
    tool = WebSearchTool("k", "https://api.deepseek.com", _transport(lambda r: httpx.Response(200, json={"results": []}), calls))
    await tool.execute(query="q", count=-5)
    await tool.execute(query="q", count=0)
    await tool.execute(query="q", count=1)
    await tool.execute(query="q", count=None)
    assert [c[1]["count"] for c in calls] == [1, 1, 1, 5]


@pytest.mark.asyncio
async def test_malformed_api_responses_do_not_crash():
    """HTTP 200 非 JSON / 顶层非 dict / results 非 list / 条目缺字段或异构类型均不抛异常。"""
    from loongcli.core.agent import _is_tool_error_result

    # 1. HTTP 200 非 JSON
    t_html = WebSearchTool("k", "https://api.deepseek.com", httpx.MockTransport(lambda r: httpx.Response(200, text="<html>502</html>")))
    out_html = await t_html.execute(query="q")
    assert out_html.startswith("错误：") and _is_tool_error_result("web_search", out_html, False)

    # 2. 顶层非 dict / results 非 list / 全非法条目
    for bad_json in ([{"title": "a"}], {"results": {"items": []}}, {"results": 1}, {"results": [None]}):
        t_bad = WebSearchTool("k", "https://api.deepseek.com", httpx.MockTransport(lambda r, p=bad_json: httpx.Response(200, json=p)))
        out_bad = await t_bad.execute(query="q")
        assert out_bad.startswith("错误：") and _is_tool_error_result("web_search", out_bad, False)

    # 3. 条目字段为 null / 整数时间戳 / 列表摘要 / 夹杂非 dict 元素
    mixed = {"results": [
        None,
        {"title": None, "url": None, "site_name": 42, "date": 1750000000, "summary": ["第一段", "第二段"]},
    ]}
    t_mixed = WebSearchTool("k", "https://api.deepseek.com", httpx.MockTransport(lambda r: httpx.Response(200, json=mixed)))
    out_mixed = await t_mixed.execute(query="q")
    assert "None" not in out_mixed
    assert "42" in out_mixed and "1750000000" in out_mixed and "第一段 第二段" in out_mixed

    # 4. 错误响应含数字 message 或字符串 error
    t_err1 = WebSearchTool("k", "https://api.deepseek.com", httpx.MockTransport(lambda r: httpx.Response(400, json={"error": {"message": 4001}})))
    assert "4001" in await t_err1.execute(query="q")
    t_err2 = WebSearchTool("k", "https://api.deepseek.com", httpx.MockTransport(lambda r: httpx.Response(400, json={"error": "bad token"})))
    assert "bad token" in await t_err2.execute(query="q")


@pytest.mark.asyncio
async def test_fetch_degenerate_url_and_empty_content_error_prefix():
    """退化 URL 不发网络请求；web_fetch 空正文算错误（带 错误：），web_search 零命中不算错误。"""
    from loongcli.core.agent import _is_tool_error_result

    calls = []
    wf = WebFetchTool("k", "https://api.deepseek.com", _transport(lambda r: httpx.Response(200, json={"title": "T", "content": "  "}), calls))
    for bad_url in ("", "https://", "http://", "https:///path", "https://exa mple.com/a"):
        res = await wf.execute(url=bad_url)
        assert res.startswith("错误：") and _is_tool_error_result("web_fetch", res, False)
    assert calls == []

    empty_fetch = await wf.execute(url="https://example.com/spa")
    assert empty_fetch.startswith("错误：网页没有可提取的正文")
    assert _is_tool_error_result("web_fetch", empty_fetch, False) is True

    wf_bad_content = WebFetchTool("k", "https://api.deepseek.com", httpx.MockTransport(lambda r: httpx.Response(200, json={"content": 123})))
    assert (await wf_bad_content.execute(url="https://example.com")).startswith("错误：")

    ws_empty = WebSearchTool("k", "https://api.deepseek.com", httpx.MockTransport(lambda r: httpx.Response(200, json={"results": []})))
    out_ws = await ws_empty.execute(query="不存在的冷门词")
    assert not out_ws.startswith("错误：")
    assert _is_tool_error_result("web_search", out_ws, False) is False


def test_web_search_description_does_not_usurp_other_search_tools():
    """web_search 描述不应自封“默认首选”，避免架空 searxng-mcp 分工。"""
    assert "默认首选" not in WebSearchTool.description
    assert "中英文都可用" not in WebSearchTool.description
    assert "web_fetch" in WebSearchTool.description
