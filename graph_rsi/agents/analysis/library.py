"""Content-addressed, project-local Profiler Skills with immutable trial receipts."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from graph_rsi.experiment.records import save
from graph_rsi.agents.analysis.validate import digest


def document(name, source):
    features = [field for field in ("us", "share", "count", "duplicates", "chains", "fx_count", "max_rank_us",
                                    "step", "rank", "start_us", "stage_us", "exposed_us",
                                    "min_rank_us", "rank_count", "peak_us", "kernel_count", "step_count")
                if f'"{field}"' in source or f"'{field}'" in source]
    fields = "、".join(features) or "events"
    event_note = "此方法遍历计算 kernel，先检查时间线覆盖率。" if "in events" in source else ""
    return f"""---
name: {name}
description: 在 Graph RSI 中根据算子耗时和前向 FX 依赖定位可减少调用的算子，在当前父图上重新验证。
---

# 训练图热点调查

本方法使用 {fields}。{event_note}评分逻辑保存在同目录的脚本中。得分用于排序，单位不一定是微秒。

1. 使用 inspect_schema 核对时间单位、rank 覆盖、事件是否缺失。用 query_prof 和 query_fx_graph 核对算子和依赖。
2. 使用 run_analysis_script 复用本目录 scripts/score.py。该文件由 Graph RSI 解释器读取。不可直接运行。
3. 检查无图、零耗时、降温和逆序回放结果。失败时查表、修正公式并重新验证。
4. 核对目标后可以申请保存。需命中相关节点、训练数值一致、两步 CPU 调用减少、分配量过关且独立复测确认达标，框架才会入库。
5. receipt.json 仅证明历史负载上的结果。设备采样作为线索，不能证明设备加速。
"""


def key(source, origin):
    return "prof-" + digest("graph-rsi/profiler-v1\n" + origin + "\n" + source)[:24]


def _read(root, name, limit):
    file = root / name
    if file.resolve() != file or not file.is_file() or file.stat().st_size > limit:
        raise ValueError("invalid skill file")
    return file.read_bytes().decode("utf8")


class Library:
    def __init__(self, path):
        self.path = Path(path).absolute()

    def check(self):
        if self.path.resolve() != self.path or (self.path.exists() and not self.path.is_dir()):
            raise ValueError("请使用独立且无链接的分析 Skill 目录")

    def recall(self, origin, only=None):
        self.check()
        found = {}
        for folder in ([self.path / only] if only else sorted(self.path.glob("prof-*"))):
            try:
                source = _read(folder, "scripts/score.py", 4096)
                name = key(source, origin)
                if name != folder.name:
                    continue
                receipt = json.loads(_read(folder, "receipt.json", 16384))
                doc = document(name, source)
                if (_read(folder, "SKILL.md", 4096) != doc or receipt["origin"] != origin
                        or receipt["method"] != digest(source) or receipt["skill"] != digest(doc)
                        or receipt["trial"]["corroborated"] is not True or receipt["trial"]["confirmed"] is not True
                        or receipt["seal"] != digest(json.dumps({k: v for k, v in receipt.items() if k != "seal"},
                                                               sort_keys=True))):
                    continue
                trial = receipt["trial"]
                found[name] = dict(source=source, instructions=doc, last_verified=dict(
                    hotspot=trial["hotspot"], before=trial["before"], after=trial["confirmed_count"],
                    speedup=trial["confirmed_speedup"]))
                if len(found) == 8:
                    break
            except (OSError, TypeError, KeyError, ValueError, RecursionError, RuntimeError):
                continue
        return found

    def publish(self, source, origin, validation, trial):
        if not trial["corroborated"] or validation["method"] != digest(source):
            raise ValueError("missing independent verification")
        self.check()
        self.path.mkdir(parents=True, exist_ok=True)
        name = key(source, origin)
        target = self.path / name
        if target.exists():
            if name not in self.recall(origin, only=name):
                raise ValueError("已有 Skill 未通过完整性检查，保留原件")
            return name
        doc = document(name, source)
        receipt = dict(origin=origin, method=digest(source), skill=digest(doc),
                       trial=trial, checks=validation["checks"])
        receipt["seal"] = digest(json.dumps(receipt, sort_keys=True))
        with TemporaryDirectory(dir=self.path, prefix=".verify-") as tmp:
            folder = Path(tmp)
            (folder / "scripts").mkdir()
            (folder / "scripts/score.py").write_bytes(source.encode())
            (folder / "SKILL.md").write_bytes(doc.encode())
            save(folder / "receipt.json", receipt)
            folder.rename(target)
        return name
