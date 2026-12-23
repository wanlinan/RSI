"""Local locator Skills. A receipt attests to a numerical repair, never to a speedup."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from graph_rsi.experiment.records import save
from graph_rsi.agents.accuracy.locate import digest


def _read(root, name, limit):
    file = root / name
    if file.resolve() != file or not file.is_file() or file.stat().st_size > limit:
        raise ValueError("invalid skill file")
    return file.read_bytes().decode("utf8")


def _name(source, field):
    return "accuracy-" + digest(f"accuracy-v1\nnpu\n{field}\n{source}")[:24]


# Keep the signed text stable so existing NPU locator receipts remain usable.
def _document(name, field):
    return f"""---
name: {name}
description: 在 Graph RSI 的 npu 实验中定位 {field} 精度异常，复查修复结果。
---

# 精度异常定位

1. 读取本次失败记录，用 query_trace 检查覆盖范围和缺失项。
2. 用 run_locator 重新解释 scripts/score.py。核对误差、容差边界、结构异常和反序重放。
3. 区分最早观测差异和最高优先级。CPU 只比较可匹配节点，NPU 只提供卡、步和观测项。
4. 缩小改图范围并复测。receipt.json 记录历史数值证据，不能替代当前验收或说明性能收益。
"""


def _seal(data):
    return digest(json.dumps({k: v for k, v in data.items() if k != "seal"}, sort_keys=True, allow_nan=False))


class AccuracyLibrary:
    def __init__(self, path):
        self.path = Path(path).absolute()

    def check(self):
        if self.path.resolve() != self.path or (self.path.exists() and not self.path.is_dir()):
            raise ValueError("请使用独立且无链接的分析 Skill 目录")

    def recall(self, field):
        self.check()
        found = {}
        for folder in sorted(self.path.glob("accuracy-*")):
            try:
                source = _read(folder, "scripts/score.py", 4096)
                name = _name(source, field)
                if folder.name != name:
                    continue
                doc = _document(name, field)
                receipt = json.loads(_read(folder, "receipt.json", 16384))
                if (_read(folder, "SKILL.md", 4096) != doc or receipt["origin"] != "npu"
                        or receipt["field"] != field or receipt["skill"] != digest(doc)
                        or receipt["method"] != digest(source) or receipt["seal"] != _seal(receipt)
                        or receipt["repair"]["validated"] is not True
                        or receipt["repair"]["failed_sha"] == receipt["repair"]["fixed_sha"]):
                    continue
                found[name] = dict(source=source, instructions=doc)
                if len(found) == 4:
                    break
            except (OSError, TypeError, KeyError, ValueError, RecursionError, RuntimeError):
                continue
        return found

    def publish(self, source, field, checks, repair):
        if (checks["method"] != digest(source) or not checks["replay"] or not repair["validated"]
                or repair["failed_sha"] == repair["fixed_sha"]):
            raise ValueError("missing repair evidence")
        self.check()
        self.path.mkdir(parents=True, exist_ok=True)
        name = _name(source, field)
        target = self.path / name
        if target.exists():
            if name not in self.recall(field):
                raise ValueError("existing accuracy skill failed integrity check")
            return name
        doc = _document(name, field)
        receipt = dict(origin="npu", field=field, method=digest(source), skill=digest(doc),
                       checks=checks, repair=repair)
        receipt["seal"] = _seal(receipt)
        with TemporaryDirectory(dir=self.path, prefix=".accuracy-") as tmp:
            folder = Path(tmp)
            (folder / "scripts").mkdir()
            (folder / "scripts/score.py").write_bytes(source.encode())
            (folder / "SKILL.md").write_bytes(doc.encode())
            save(folder / "receipt.json", receipt)
            folder.rename(target)
        return name
