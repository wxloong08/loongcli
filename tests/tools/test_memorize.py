import pytest
from loongcli.tools.memorize import MemorizeTool
from loongcli.tools.base import ToolRegistry
from loongcli.memory.markdown_store import MarkdownMemoryStore


@pytest.fixture
def mem_tool(tmp_path):
    store = MarkdownMemoryStore(base_dir=tmp_path)
    return MemorizeTool(store), store


class TestMemorizeTool:
    @pytest.mark.asyncio
    async def test_save(self, mem_tool):
        tool, store = mem_tool
        result = await tool.execute(
            operation="save", name="user-lang",
            description="Prefers Python", type="user",
            content="I mostly write Python.",
        )
        assert "已保存" in result
        mem = store.load("user-lang")
        assert mem is not None
        assert mem["type"] == "user"
        assert "Python" in mem["content"]

    @pytest.mark.asyncio
    async def test_save_requires_content(self, mem_tool):
        tool, _ = mem_tool
        result = await tool.execute(
            operation="save", name="test",
            description="desc", type="user",
        )
        assert "错误" in result

    @pytest.mark.asyncio
    async def test_save_requires_description(self, mem_tool):
        tool, _ = mem_tool
        result = await tool.execute(
            operation="save", name="test", type="user",
            content="body",
        )
        assert "错误" in result

    @pytest.mark.asyncio
    async def test_update_existing(self, mem_tool):
        tool, store = mem_tool
        await tool.execute(
            operation="save", name="k1",
            description="desc1", type="user", content="v1",
        )
        await tool.execute(
            operation="save", name="k1",
            description="desc2", type="user", content="v2",
        )
        mem = store.load("k1")
        assert mem["content"] == "v2"

    @pytest.mark.asyncio
    async def test_delete(self, mem_tool):
        tool, store = mem_tool
        store.save(name="k1", description="d", type="project", content="body")
        result = await tool.execute(operation="delete", name="k1")
        assert "已删除" in result
        assert store.load("k1") is None

    @pytest.mark.asyncio
    async def test_delete_nonexistent(self, mem_tool):
        tool, _ = mem_tool
        result = await tool.execute(operation="delete", name="nope")
        assert "未找到" in result

    @pytest.mark.asyncio
    async def test_unknown_operation(self, mem_tool):
        tool, _ = mem_tool
        result = await tool.execute(operation="explode", name="x")
        assert "未知操作" in result

    def test_tool_schema(self, mem_tool):
        tool, _ = mem_tool
        reg = ToolRegistry()
        reg.register(tool)
        schemas = reg.get_tool_schemas()
        fn = schemas[0]["function"]
        assert fn["name"] == "memorize"
        props = fn["parameters"]["properties"]
        assert "name" in props
        assert "description" in props
        assert "content" in props
        assert "type" in props
        assert "category" not in props
        assert "key" not in props

    @pytest.mark.asyncio
    async def test_delete_sanitized_name_and_block_reserved_or_traversal(self, tmp_path):
        mem_dir = tmp_path / "a" / "b" / "mem"
        mem_dir.mkdir(parents=True)
        outside = tmp_path / "README.md"
        outside.write_text("SECRET", encoding="utf-8")
        store = MarkdownMemoryStore(base_dir=mem_dir)
        tool = MemorizeTool(store)

        res = await tool.execute(
            operation="save", name="User Role", description="d", type="user", content="c",
        )
        assert "User-Role" in res
        res_del = await tool.execute(operation="delete", name="User Role")
        assert res_del.startswith("已删除")
        assert store.load("User-Role") is None

        store.save("keep", "d", "project", "c")
        for bad in ("MEMORY", "memory", "../../../README"):
            r = await tool.execute(operation="delete", name=bad)
            assert r.startswith("错误：")
        assert (mem_dir / "MEMORY.md").exists()
        assert outside.exists()

    @pytest.mark.asyncio
    async def test_invalid_or_chinese_or_empty_name_returns_actionable_error(self, mem_tool):
        tool, _ = mem_tool
        for bad in ("中文名", "", "   ", "MEMORY", "memory"):
            res = await tool.execute(
                operation="save", name=bad, description="d", type="project", content="c",
            )
            assert res.startswith("错误："), bad
        res_cn = await tool.execute(
            operation="save", name="中文名", description="d", type="project", content="c",
        )
        assert "user-role" in res_cn

    @pytest.mark.asyncio
    async def test_whitespace_content_or_description_rejected(self, mem_tool):
        tool, store = mem_tool
        r1 = await tool.execute(operation="save", name="ws1", description="   ", type="project", content="ok")
        r2 = await tool.execute(operation="save", name="ws2", description="ok", type="project", content=" \n\t ")
        assert r1.startswith("错误：")
        assert r2.startswith("错误：")
        assert store.list_all() == []

    @pytest.mark.asyncio
    async def test_direct_invalid_type_and_error_prefixes(self, mem_tool):
        tool, store = mem_tool
        r_type = await tool.execute(
            operation="save", name="bad-t", description="d", type="banana", content="c",
        )
        assert r_type.startswith("错误：")
        assert store.load("bad-t") is None

        r_nf = await tool.execute(operation="delete", name="nope")
        assert r_nf.startswith("错误：") and "未找到" in r_nf

        r_op = await tool.execute(operation="explode", name="x")
        assert r_op.startswith("错误：") and "未知操作" in r_op

    @pytest.mark.asyncio
    async def test_save_rejects_negative_existence_claim_for_project(self, mem_tool):
        tool, store = mem_tool
        res = await tool.execute(
            operation="save",
            name="no-cache-aware",
            description="grep 未找到 cache_aware",
            type="project",
            content="项目里不存在 cache_aware 模块",
        )
        assert res.startswith("错误：")
        assert "否定存在断言" in res
        assert store.list_all() == []

        # feedback 类允许描述规则中的"不存在"字样（非项目存在性断言）
        ok = await tool.execute(
            operation="save",
            name="rule-no-assume",
            description="未找到不等于不存在",
            type="feedback",
            content="搜索未找到时不要假设不存在。Why: 容易假阴性。",
        )
        assert ok.startswith("已保存")
