"""Human-readable, run-local history. Never publish role text to the shared ledger."""

import html
import os
import re
from pathlib import Path
from urllib.parse import quote

STATUS = {
    "quick_failed": "小网未通过",
    "accepted": "已接收", "revision_required": "需返修", "not_ready": "未送测",
    "failed": "验收未通过", "aborted": "测量中止", "review_incomplete": "检视或接收中止",
}


def text(value):
    """Keep agent prose on one line, including inside Markdown tables."""
    line = html.escape(" ".join(value.split()), quote=False)
    return re.sub(r"([\\|`*_\[\]~])", r"\\\1", line)


def inspection(review, findings, decisions, passed):
    if review is None:
        return ["Reviewer 未完成检视，Lead 未触发。" if passed else "Reviewer 和 Lead 均未触发。"]
    lines = [f"**Reviewer**　{text(review['inspection'])}"]
    if not findings:
        return lines + ["", "没有待处理的检视意见，Lead 无需裁决。"]
    verdicts = {item["id"]: item for item in decisions}
    for item in findings:
        key = item["id"]
        decision = verdicts.get(key)
        verdict = "未完成裁决"
        if decision:
            required = "必须修改" if decision["required"] else "无需修改"
            verdict = f"**{required}**　{text(decision['reason'])}"
        origin = "复检" if "lead_reason" in item else "新增"
        lines.extend(["", f"- **{key}**（{origin}）{text(item['issue'])}",
                      f"  - **位置**　{text(item['location'])}",
                      f"  - **依据**　{text(item['evidence'])}",
                      f"  - **建议**　{text(item['fix'])}", f"  - **Lead**　{verdict}"])
    return lines


class Report:
    def __init__(self, out):
        self.out = out
        self.rows = []
        self.sections = []

    def add(self, entry, dev, review, findings, decisions):
        trial = Path(entry["directory"])
        number = f"{len(self.rows) + 1:03d}"
        slot = int(trial.parent.name.removeprefix("feature-"))
        attempt = int(trial.name.removeprefix("try-"))
        title = text(entry["feature"])
        if attempt > 1:
            title += f" · 提交 {attempt}"
        status = STATUS[entry["status"]]
        result = entry["result"]
        gains = [f"{gain:.4%}" for gain in result.get("gains", [])]
        change = " / ".join(gains) or "—"
        count = len(review["findings"]) if review else "—"
        self.rows.append(f"| [{slot:03d}](#round-{number}) | {title} | {change} | {count} | {status} |")
        lines = [f'<a id="round-{number}"></a>', "", f"## 第 {slot:03d} 轮 · {title}", "",
                 f"**{status}**　`{trial.parent.name}/{trial.name}`　基线 `{entry['base'][:12]}`", ""]
        if dev:
            label = "已知限制" if dev["ready"] else "本轮未验收原因"
            lines.extend(["### 开发目的与内容", "",
                          f"- **本轮改动**　{text(dev['change'])}",
                          f"- **开发自测**　{text(dev['checks'])}",
                          f"- **{label}**　{text(dev['limitations'])}"])
        probes = entry.get("developer_experiments", [])
        if probes:
            path = Path("developer-npu") / trial.parent.name / trial.name
            ok = sum(p["returncode"] == 0 for p in probes)
            lines.append(f"- **开发实验**　[运行记录]({path.as_posix()}/)　共 {len(probes)} 次，"
                         f"{ok} 次正常退出，单独统计。")
        quick = entry.get("quick")
        if quick:
            note = text(quick["reason"])
            if quick.get("times_ms"):
                a, b = quick["times_ms"]
                note = f"{a:.3f} → {b:.3f} ms，降幅 {quick['gains'][0]:.4%}，{note}"
            lines.append(f"- **{quick['ranks']} 卡小网验证**　{note}")
        lines.extend(["", "### 八卡性能验收" if (trial / "A1").is_dir() or gains else "### 未进入八卡验收", ""])
        if gains:
            a1, b1, b2, a2 = result["times_ms"]
            lines.extend(["| 配对 | 基线步时 | 候选步时 | 步时降幅 |", "|---|---:|---:|---:|",
                          f"| A1 → B1 | {a1:.3f} ms | {b1:.3f} ms | {gains[0]} |",
                          f"| A2 → B2 | {a2:.3f} ms | {b2:.3f} ms | {gains[1]} |", ""])
        # Candidate failures may include a raw training log after the first line.
        lines.extend([text(result["reason"].split("\n", 1)[0]), "", "### 检视意见与 Lead 裁决", ""])
        lines.extend(inspection(review, findings, decisions, result["passed"]))
        if "commit" in entry:
            lines.extend(["", f"**接收提交**　`{entry['commit']}`"])
        analysis = self.out / "private/developer" / trial.parent.name / "analysis"
        artifacts = [("私有分析", analysis / "bottlenecks.md"), ("开发选题记录", analysis / "opportunities.json"),
                     ("方向对比", analysis / "comparison.md"), ("送验依据", analysis / "submission.md"),
                     ("小网结果", trial / "quick.json"), ("代码补丁", trial / "change.patch"), ("测量结果", trial / "result.json"),
                     ("原始采样清单", trial.parent / "baseline/manifest.json")]
        links = [f"[{name}]({quote(os.path.relpath(path, self.out))})"
                 for name, path in artifacts if path.is_file()]
        lines.extend(["", " · ".join(links)])
        self.sections.append("\n".join(lines))
        self.write()

    def write(self):
        header = ["# DSV4.1 GraphCompiler 优化历史", "",
                  "每轮与当轮基线对比。步时降幅为正表示加速，两组结果分别展示，不跨轮累加。", "",
                  "| 轮次 | 优化场景 | 步时降幅（A1 → B1 / A2 → B2） | 新增问题 | 结论 |",
                  "|---|---|---:|---:|---|"]
        tmp = self.out / ".README.md.tmp"
        tmp.write_text("\n".join(header + self.rows) + "\n\n" + "\n\n".join(self.sections) + "\n",
                       encoding="utf-8")
        tmp.replace(self.out / "README.md")
