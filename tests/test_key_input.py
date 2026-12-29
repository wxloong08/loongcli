"""banner 状态条目的分行打包。

原本还测执行中打字回显（_fit_cells_tail/_StatusGroup/_typed_echo_line），2026-11-20 常驻输入框（InputBar）
接管运行期输入后这些都已删除，相应测试见 tests/tui/test_input_bar.py。
"""


class TestPackStatusLines:
    """banner 状态条目按条目边界打包——条目内断行会产生悬空 ⚠（2026-07-19 截图实锤）。"""

    def test_all_fit_one_line(self):
        from loongcli.tui.app import _pack_status_lines
        assert _pack_status_lines(["a: 1", "b: 2"], 40) == ["a: 1 · b: 2"]

    def test_breaks_at_item_boundary(self):
        from loongcli.tui.app import _pack_status_lines
        items = ["D:/proj/demo", "分支 ab/agy-neon", "⚠ 权限：跳过确认"]
        lines = _pack_status_lines(items, 36)
        joined = "\n".join(lines)
        assert "D:/proj/demo" in joined
        assert "分支 ab/agy-neon" in joined
        # ⚠ 条目与说明在同一行，且补齐防盖字安全间距
        warn_lines = [l for l in lines if "⚠" in l]
        assert len(warn_lines) == 1
        assert "⚠  权限：跳过确认" in warn_lines[0]

    def test_single_oversized_item_own_line_not_split(self):
        from loongcli.tui.app import _pack_status_lines
        lines = _pack_status_lines(["short", "x" * 100], 40)
        assert lines == ["short", "x" * 100]

    def test_cjk_width_counted(self):
        from loongcli.tui.app import _pack_status_lines
        # 4 个中文 = 8 cell；宽度 12 放不下两个条目（8+3+8=19）
        lines = _pack_status_lines(["中文条目", "中文条目"], 12)
        assert len(lines) == 2

    def test_empty(self):
        from loongcli.tui.app import _pack_status_lines
        assert _pack_status_lines([], 40) == []


class TestWelcomeBanner:
    """欢迎页信息架构：保留 cwd/分支/高亮高危权限，去掉与底栏重复项与内部自检计数。"""

    def test_welcome_items_dedup_and_safety_anchor(self, tmp_path):
        from loongcli.main import _build_welcome_status_items, _format_mcp_status
        from loongcli.security.permissions import PermissionMode

        items = _build_welcome_status_items(
            cwd=tmp_path, branch="main", perm_mode=PermissionMode.SKIP,
        )
        joined = " · ".join(items)
        assert str(tmp_path.resolve()) in joined or "~/" in joined
        assert "分支 main" in joined
        assert "⚠ 权限：跳过确认" in joined
        for dup in ("model:", "thinking:", "LOONG.md", "skills:", "changed", "server(s)"):
            assert dup not in joined

        class _FakeTool:
            def __init__(self, server_name):
                self.server_name = server_name

        class _FakeMCP:
            server_count = 1
            _sessions = {"searxng": object()}
            _tools = [_FakeTool("searxng"), _FakeTool("searxng")]

        assert _format_mcp_status(_FakeMCP()) == "MCP: searxng(2)"

    def test_welcome_text_highlights_skip_permissions_and_drops_shift_tab(self):
        from loongcli import __version__
        from loongcli.tui.app import _build_welcome_text

        txt = _build_welcome_text(["D:/proj", "分支 main", "⚠ 权限：跳过确认"], 80)
        assert "Shift+Tab" not in txt.plain
        lines = txt.plain.splitlines()
        assert lines == [
            f"loongcli v{__version__}",
            "D:/proj · 分支 main",
            "⚠  权限：跳过确认",
            "/help 查看命令 · /exit 退出",
        ]
        brand_spans = [s for s in txt.spans if s.start == 0 and s.end == len("loongcli")]
        assert brand_spans and "#E4B343" in str(brand_spans[0].style).upper()
        assert "bold" in str(brand_spans[0].style)

        warn_idx = txt.plain.index("⚠  权限：跳过确认")
        warn_spans = [s for s in txt.spans if s.start <= warn_idx < s.end]
        assert warn_spans and "dim" not in str(warn_spans[0].style)
        assert "yellow" in str(warn_spans[0].style)

    def test_welcome_text_compact_three_lines_and_optional_third_line(self):
        from loongcli import __version__
        from loongcli.tui.app import _build_welcome_text

        # 默认（无高危权限、非恢复）：严格 3 行
        normal = _build_welcome_text(["D:/proj", "分支 dev"], 80)
        assert normal.plain.splitlines() == [
            f"loongcli v{__version__}",
            "D:/proj · 分支 dev",
            "/help 查看命令 · /exit 退出",
        ]

        # 非 git 仓库：第 2 行仅显示 cwd，且路径中含方括号不被当成 Rich 标记吞字
        non_git = _build_welcome_text(["D:/work/[demo]"], 80)
        assert non_git.plain.splitlines() == [
            f"loongcli v{__version__}",
            "D:/work/[demo]",
            "/help 查看命令 · /exit 退出",
        ]

        # 自动审核或恢复会话：按需展开第 3 行高亮提示
        auto_perm = _build_welcome_text(["D:/proj", "权限：自动审核"], 80)
        assert auto_perm.plain.splitlines()[2] == "权限：自动审核"
        auto_idx = auto_perm.plain.index("权限：自动审核")
        auto_spans = [s for s in auto_perm.spans if s.start <= auto_idx < s.end]
        assert auto_spans and "yellow" in str(auto_spans[0].style)

        resumed = _build_welcome_text(["D:/proj", "分支 dev"], 80, resumed=True, session_id="20261226-ab")
        assert resumed.plain.splitlines()[2] == "已恢复会话 20261226-ab"

    def test_welcome_banner_side_by_side_and_narrow_window_hides_icon(self):
        from io import StringIO
        from rich.console import Console
        from rich.padding import Padding
        from loongcli import __version__
        from loongcli.tui.app import TUI, _build_welcome_banner

        def _render(width: int) -> list[str]:
            buf = StringIO()
            c = Console(file=buf, width=width, color_system=None)
            banner = _build_welcome_banner(["D:/proj", "分支 dev"], width, pad_x=TUI.PADDING[1])
            c.print(Padding(banner, TUI.PADDING, expand=False))
            return [ln.rstrip() for ln in buf.getvalue().splitlines()]

        # 宽屏（>=60 列，含临界 60 列）：左 5×10 龙角图标 + 3 列间距 + 右侧信息，整块 2 格左缩进
        for w in (80, 60):
            lines = _render(w)
            assert len(lines) == 5
            assert lines[0] == f"    ▄▀ ▄▄█▀    loongcli v{__version__}"
            assert lines[1] == "   ██▄██▀      D:/proj · 分支 dev"
            assert lines[2] == "   ███▀ ▄▄▄▄   /help 查看命令 · /exit 退出"
            assert lines[3] == "  ▄███  ████"
            assert lines[4] == "  ████  ████"

        # 窄屏（<60 列，如 59 / 45 列）：自动隐藏左侧龙角图标，仅展示 2 格左缩进的右侧文字
        for w in (59, 45):
            narrow = _render(w)
            assert narrow == [
                f"  loongcli v{__version__}",
                "  D:/proj · 分支 dev",
                "  /help 查看命令 · /exit 退出",
            ]
            joined = "\n".join(narrow)
            assert not any(ch in joined for ch in ("▄", "▀", "█"))


class TestDragonHornLogoAndVersion:
    """金色龙角 5×10 像素标与 1.0.0 版本号单一真源。"""

    def test_dragon_horn_logo_geometry_and_palette(self):
        from rich.cells import cell_len
        from loongcli.tui.cards import LOGO_WIDTH, logo

        art = logo()
        rows = art.plain.splitlines()
        assert rows == [
            "  ▄▀ ▄▄█▀ ",
            " ██▄██▀   ",
            " ███▀ ▄▄▄▄",
            "▄███  ████",
            "████  ████",
        ]
        assert all(cell_len(r) == LOGO_WIDTH == 10 for r in rows)

        styles = {str(s.style).upper() for s in art.spans}
        for hex_color in ("#F5D076", "#ECC154", "#E4B343", "#C99728", "#B8861B"):
            assert hex_color in styles
        # 纯前景色，不带背景色（防窗口拉窄折行碎裂）
        assert all(" ON " not in st for st in styles)

    def test_version_single_source_and_metadata_fallback(self, monkeypatch):
        from importlib.metadata import PackageNotFoundError
        from pathlib import Path
        import tomllib
        import loongcli

        pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
        meta = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        assert meta["project"]["version"] == "1.0.0"
        assert loongcli.__version__ == "1.0.0"

        # 优先读取 importlib.metadata.version("loongcli")
        monkeypatch.setattr(loongcli, "_pkg_version", lambda name: "1.2.3" if name == "loongcli" else "")
        assert loongcli._resolve_version() == "1.2.3"

        # 缺包元数据时回退到常量 "1.0.0"
        def _missing(name: str) -> str:
            raise PackageNotFoundError(name)

        monkeypatch.setattr(loongcli, "_pkg_version", _missing)
        assert loongcli._resolve_version() == "1.0.0"
