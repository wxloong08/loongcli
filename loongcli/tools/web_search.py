"""内置联网工具：DeepSeek Search & Fetch API（todo 32，2026-12-03）。

- web_search → POST {base}/v1/tools/search：DeepSeek 自研搜索引擎，返回标题、链接、日期和给模型读的长摘要（summary）；
- web_fetch  → POST {base}/v1/tools/fetch：抓一个网页，返回 Markdown 正文。

key 直接复用 providers.deepseek，不另设配置。计费按成功请求次数（Search、Fetch 各 ¥5 / 千次），失败或无结果不计费。
覆盖面是 DeepSeek 自研引擎，不是 Google 等——需要多引擎聚合时仍可用 searxng 的搜索工具（若已连接），两者互补。

文档：https://api-docs.deepseek.com/zh-cn/guides/search
"""
from __future__ import annotations

import asyncio

import httpx

from loongcli.tools.base import Tool

_SEARCH_TIMEOUT = 30.0
_FETCH_TIMEOUT = 60.0
_RETRY_STATUS = (408, 429, 500, 502, 503, 504)   # 官方：这些等一下再重试；其余 4xx 不改请求就别重试
_RETRY_DELAYS = (1.0, 2.0)
_SUMMARY_CHARS = 800


def _api_root(base_url: str) -> str:
    """providers.deepseek.base_url 可能写成 https://api.deepseek.com 或 .../v1，统一成不带 /v1 的根。"""
    root = base_url.rstrip("/")
    return root[:-3] if root.endswith("/v1") else root


def _error_message(status: int, body: dict | None, what: str) -> str:
    detail = ""
    if isinstance(body, dict):
        err = body.get("error")
        detail = err.get("message", "") if isinstance(err, dict) else ""
    hints = {
        401: "DeepSeek API key 无效（providers.deepseek）",
        402: "DeepSeek 账号余额不足，充值后再试",
        403: "目标网页被安全策略拒绝抓取",
        404: "没能拿到可用的网页内容（链接失效、被站点拦截或页面没有正文）",
        429: "超过 DeepSeek 的 QPS 限制，已重试仍失败，稍后再试",
    }
    hint = hints.get(status, "")
    parts = [p for p in (hint, detail) if p]
    return f"错误：{what}失败（HTTP {status}）" + (f"：{'；'.join(parts)}" if parts else "")


class _DeepSeekToolBase(Tool):
    _path = ""
    _timeout = _SEARCH_TIMEOUT
    _what = ""

    def __init__(self, api_key: str, base_url: str, transport: httpx.AsyncBaseTransport | None = None):
        self._api_key = api_key
        self._url = _api_root(base_url) + self._path
        self._transport = transport  # 测试注入 MockTransport

    async def _post(self, payload: dict) -> tuple[dict | None, str]:
        """返回 (响应 JSON, 错误信息)。408/429/5xx 按官方建议退避重试两次。"""
        headers = {"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"}
        async with httpx.AsyncClient(timeout=self._timeout, transport=self._transport) as client:
            for attempt in range(len(_RETRY_DELAYS) + 1):
                try:
                    resp = await client.post(self._url, json=payload, headers=headers)
                except httpx.HTTPError as e:
                    if attempt < len(_RETRY_DELAYS):
                        await asyncio.sleep(_RETRY_DELAYS[attempt])
                        continue
                    return None, f"错误：{self._what}失败（网络：{type(e).__name__}）"
                if resp.status_code == 200:
                    return resp.json(), ""
                if resp.status_code in _RETRY_STATUS and attempt < len(_RETRY_DELAYS):
                    await asyncio.sleep(_RETRY_DELAYS[attempt])
                    continue
                try:
                    body = resp.json()
                except ValueError:
                    body = None
                return None, _error_message(resp.status_code, body, self._what)
        return None, f"错误：{self._what}失败"


class WebSearchTool(_DeepSeekToolBase):
    name = "web_search"
    description = (
        "联网搜索的默认首选（DeepSeek 自研搜索引擎，中英文都可用、结果稳定），返回标题、链接、日期和摘要。"
        "支持 site:、-site:、\"精确短语\"、lang:zh,en、after:2025-01-01、before: 语法。"
        "要看全文用 web_fetch。本工具的结果不够时，再换其他搜索工具（若有）补充。"
    )
    parameters = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "搜索词，1～128 字；用简洁关键词，不要整句"},
            "count": {"type": "integer", "description": "返回条数，1～20，默认 5", "minimum": 1, "maximum": 20},
        },
        "required": ["query"],
    }
    _path = "/v1/tools/search"
    _timeout = _SEARCH_TIMEOUT
    _what = "搜索"

    async def execute(self, query: str, count: int = 5) -> str:
        query = (query or "").strip()
        if not query:
            return "错误：query 不能为空"
        if len(query) > 128:
            return f"错误：query 超过 128 字（当前 {len(query)} 字），请缩短为关键词"
        count = max(1, min(int(count or 5), 20))
        data, err = await self._post({"query": query, "count": count})
        if err:
            return err
        results = (data or {}).get("results") or []
        if not results:
            return f"没有搜到与「{query}」相关的结果"
        lines = []
        for i, r in enumerate(results, 1):
            meta = " · ".join(x for x in (r.get("site_name") or "", (r.get("date") or "")[:10]) if x)
            summary = (r.get("summary") or r.get("snippet") or "").strip()
            if len(summary) > _SUMMARY_CHARS:
                summary = summary[:_SUMMARY_CHARS] + "…"
            lines.append(f"{i}. {r.get('title', '')}\n   {r.get('url', '')}" + (f"（{meta}）" if meta else "")
                         + (f"\n   {summary}" if summary else ""))
        return "\n\n".join(lines)


class WebFetchTool(_DeepSeekToolBase):
    name = "web_fetch"
    description = ("读取一个网页的正文（DeepSeek Fetch，服务端抓取并转成 Markdown）。只接受 http/https 链接；每个域名首次读取需用户确认。"
                   "Telegram、X、Reddit 等社交媒体和论坛会被抓取服务拒绝，这类页面直接用其他读网页工具（若有）。")
    parameters = {
        "type": "object",
        "properties": {"url": {"type": "string", "description": "要读取的网页地址（http/https）"}},
        "required": ["url"],
    }
    _path = "/v1/tools/fetch"
    _timeout = _FETCH_TIMEOUT
    _what = "读取网页"

    async def execute(self, url: str) -> str:
        url = (url or "").strip()
        if not url.lower().startswith(("http://", "https://")):
            return "错误：只接受 http/https 链接"
        data, err = await self._post({"url": url})
        if err:
            return err
        title = (data or {}).get("title") or ""
        content = (data or {}).get("content") or ""
        if not content.strip():
            return f"网页没有可提取的正文：{url}"
        return (f"# {title}\n\n" if title and not content.lstrip().startswith("#") else "") + content


def build_web_tools(providers: dict, transport: httpx.AsyncBaseTransport | None = None) -> list[Tool]:
    """providers 里有带 key 的 deepseek 时返回 [web_search, web_fetch]，否则返回空（不注册，避免模型调到必然失败的工具）。"""
    ds = (providers or {}).get("deepseek")
    if not ds or not getattr(ds, "api_key", ""):
        return []
    return [WebSearchTool(ds.api_key, ds.base_url, transport), WebFetchTool(ds.api_key, ds.base_url, transport)]
