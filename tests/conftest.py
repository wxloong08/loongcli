"""全局测试夹具。"""
import os
import tempfile
from pathlib import Path

import pytest

from loongcli.core import messages
from loongcli.memory.project_index import slug_of

# 在任何测试改 HOME / USERPROFILE 之前算好：真实的项目数据目录，以及「系统临时目录」对应的 slug 前缀
_REAL_PROJECTS = Path.home() / ".loongcli" / "projects"
_TEMP_SLUG = slug_of(str(Path(tempfile.gettempdir()).resolve()))


def _temp_named_projects() -> set[str]:
    try:
        return {n for n in os.listdir(_REAL_PROJECTS) if n.startswith(_TEMP_SLUG)}
    except OSError:
        return set()


@pytest.fixture(autouse=True)
def _isolate_images_dir(tmp_path, monkeypatch):
    """把本地图片库重定向到临时目录，防止任何测试污染真实的 ~/.loongcli/images/。"""
    monkeypatch.setattr(messages, "images_dir", lambda: tmp_path / "images")


@pytest.fixture(autouse=True)
def _no_writes_to_real_projects(request):
    """测试往真实 ~/.loongcli/projects 写东西就当场报错，而不是悄悄留下空目录。

    只认「以系统临时目录命名」的新项目目录：测试的工作目录是 tmp_path / mkdtemp，漏了隔离就会在真实目录下建出
    C-Users-…-Temp-… 这样的项目。别的变化不管——你在另一个终端正常用 loongcli 时，真实目录本来就会变。
    （2026-12-09：一个测试只隔离了 project_dir、没隔离存放目录，每次全量测试留一个空目录，累积 41 个才被发现。）
    """
    before = _temp_named_projects()
    yield
    leaked = _temp_named_projects() - before
    if leaked:
        paths = "、".join(str(_REAL_PROJECTS / n) for n in sorted(leaked))
        pytest.fail(f"{request.node.nodeid} 往真实的 ~/.loongcli/projects 写了临时目录项目：{paths}"
                    "（检查是否只传了 project_dir、没传 base_dir，或没隔离 HOME / USERPROFILE）", pytrace=False)
