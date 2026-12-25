#!/usr/bin/env python3
"""在少卡训练环境中自主实验，用 --check 对当前补丁做小网 A/B 验证。"""

import argparse
import json
import os
import secrets
import sys
import time
from pathlib import Path

REQUESTS = Path("/tmp/rsi-npu")
REPLIES = Path("/rsi/replies")
MAX_BYTES = 96 * 1024
MAX_REQUEST = 4 * 1024 * 1024


def attachment(parser, filename):
    with Path(filename).open(encoding="utf-8", newline="") as stream:
        text = stream.read(MAX_REQUEST + 1)
    if not text.strip() or "\0" in text:
        parser.error("配方或补丁为空或包含 NUL 字符")
    return text


def request(args):
    parser = argparse.ArgumentParser(
        prog="rsi-npu", description=__doc__, allow_abbrev=False,
        usage="%(prog)s [--base | --patch FILE] [--recipe YAML] [--timeout SECONDS] "
              "(COMMAND [ARGS ...] | --script FILE [ARGS ...] | --warmup N --check)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""示例
  rsi-npu --base python - < probe.py
  rsi-npu --timeout 300 --script probe.py --steps 3
  rsi-npu bash -c 'echo "$RSI_RECIPE"'
  rsi-npu bash -c 'torchrun --standalone --nproc-per-node="$RSI_RANKS" train.py'
  rsi-npu --patch change.patch --recipe small.yaml --warmup 3 --check
  rsi-npu --recipe final.yaml --warmup 4 --check

命令按原参数执行。使用 python - 时从标准输入读取 Python 代码。
实验进程可读取 $RSI_RECIPE 指向的配方，将结果写入 $RSI_OUTPUT。""")
    parser.add_argument("--base", action="store_true", help="使用已验收的基线代码")
    parser.add_argument("--patch", help="在独立临时基线上应用本地补丁，仅供探索")
    parser.add_argument("--recipe", help="开发自定的四卡 YAML 文件，沿用基线训练资源")
    parser.add_argument("--warmup", type=int, help="四卡 A/B 剔除的预热步数")
    parser.add_argument("--check", action="store_true", help="独立测量小网基线与候选并验证当前版本")
    parser.add_argument("--timeout", type=int, default=0, help="运行时限（秒），0 使用控制器默认值")
    parser.add_argument("--script", nargs=argparse.REMAINDER, help="读取本地 Python 文件，后续参数交给脚本")
    parser.add_argument("argv", nargs=argparse.REMAINDER, help="命令及参数")
    options = parser.parse_args(args)
    if options.timeout < 0:
        parser.error("--timeout 不能为负数")
    if options.patch and options.base:
        parser.error("--patch 和 --base 不能同时指定")
    if options.warmup is not None and (not options.check or options.warmup < 0):
        parser.error("--warmup 只用于 --check，必须为非负整数")
    argv = options.argv
    if options.script is None and argv[:1] == ["--"]:
        argv = argv[1:]
    script = None
    if options.check:
        if options.base or options.script is not None or argv:
            parser.error("--check 不能与 --base、--script 或自定义命令一起使用")
        if options.recipe is None or options.warmup is None:
            parser.error("--check 需要提供 --recipe 和 --warmup")
        argv = ["--check"]
    elif options.script is not None:
        if not options.script:
            parser.error("--script 需要本地 Python 文件")
        with Path(options.script[0]).open(encoding="utf-8") as stream:
            script = stream.read(MAX_BYTES + 1)
        argv = options.script[1:] + argv
    elif argv[:2] in (["python", "-"], ["python3", "-"]):
        script = sys.stdin.read(MAX_BYTES + 1)
        argv = argv[2:]
    elif not argv or not argv[0]:
        parser.error("请指定命令或使用 --script")
    if script == "":
        parser.error("Python 脚本为空")
    script = script or ""
    if any("\0" in value for value in [script, *argv]):
        parser.error("命令和脚本不能含 NUL 字符")
    data = dict(base=options.base, timeout=options.timeout, argv=argv, script=script)
    if len(json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")) > MAX_BYTES:
        parser.error("脚本和命令不能超过 96 KiB")
    for field in ("recipe", "patch"):
        filename = getattr(options, field)
        if filename is not None:
            data[field] = attachment(parser, filename)
    if options.check:
        data["warmup"] = options.warmup
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(payload) > MAX_REQUEST:
        parser.error("包含配方与补丁的请求总大小不能超过 4 MiB")
    return payload


def submit(payload):
    limit = int(os.environ.get("RSI_NPU_TIMEOUT", "900"))
    if limit <= 0:
        raise ValueError("RSI_NPU_TIMEOUT 必须为正整数")
    ticket = secrets.token_hex(16)
    temp = REQUESTS / f"{ticket}.tmp"
    with temp.open("xb") as stream:
        stream.write(payload)
    os.replace(temp, REQUESTS / f"{ticket}.json")
    reply = REPLIES / f"{ticket}.json"
    deadline = time.monotonic() + limit + 60
    while time.monotonic() < deadline:
        try:
            result = json.loads(reply.read_text(encoding="utf-8"))
        except FileNotFoundError:
            time.sleep(0.25)
            continue
        if (not isinstance(result, dict) or type(result.get("returncode")) is not int
                or not all(isinstance(result.get(k), str) for k in ("message", "directory"))):
            raise ValueError("控制器回复格式无效")
        print(result["message"])
        if result["directory"]:
            print(f"结果目录 {result['directory']}")
        return result["returncode"]
    raise TimeoutError(f"等待控制器回复超时，请求编号 {ticket}")


def main(args=None):
    try:
        return submit(request(args))
    except TimeoutError as exc:
        print(f"rsi-npu: {exc}", file=sys.stderr)
        return 124
    except (OSError, ValueError) as exc:
        print(f"rsi-npu: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
