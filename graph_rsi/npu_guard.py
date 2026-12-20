"""Fail closed on shared Ascend hosts. Device ownership is assigned outside this tool."""
import os
import re
import subprocess


def available(text, assigned):
    board = None
    chips, free, busy = {}, set(), set()
    for line in text.splitlines():
        cells = [item.strip() for item in line.split("|")]
        if len(cells) < 5:
            continue
        head = cells[1].split()
        if len(head) != 2 or not head[0].isdecimal():
            continue
        if head[1].startswith("Ascend"):
            board = int(head[0]) if cells[2] == "OK" else None
            continue
        if not head[1].isdecimal():
            continue
        if re.fullmatch(r"[\da-fA-F]+:[\da-fA-F]+:[\da-fA-F]+\.[0-9]", cells[2]):
            chip, physical = map(int, head)
            key = (board, chip)
            if board is None or physical in chips.values() or key in chips:
                return False
            chips[key] = physical
            hbm = re.search(r"(\d+)\s*/\s*(\d+)$", cells[-2])
            if hbm and int(hbm[2]) > 0 and int(hbm[1]) <= 4096 and cells[3].split()[0].rstrip("%") == "0":
                free.add(physical)
        elif cells[2].isdecimal():
            key = tuple(map(int, head))
            if key not in chips:
                return False
            busy.add(chips[key])
        else:
            return False
    return len(assigned) == 8 and len(set(assigned)) == 8 and set(assigned) <= free - busy


def check():
    ids = list(map(int, os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")))
    text = subprocess.check_output(["npu-smi", "info"], text=True, timeout=25)
    if not available(text, ids):
        raise RuntimeError("The assigned Ascend devices are occupied or unavailable")
