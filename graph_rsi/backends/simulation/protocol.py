"""One transaction per agent action. The trainer never calls an LLM."""
from __future__ import annotations

import math
import secrets

from graph_rsi.backends.npu.ascend import Ascend
from graph_rsi.backends.simulation.demo import Demo
from graph_rsi.legacy.campaign import Campaign
from graph_rsi.experiment.records import load, lock, save, source_hashes
from graph_rsi.experiment.contract import baseline
from graph_rsi.backends.simulation.context import context_for, digest, observe, previous_experience, record
from graph_rsi.backends.simulation.proposal import read_proposal, resolve


def _check_sources(expected):
    if source_hashes() != expected:
        raise RuntimeError("实验代码或 Pass 已改变，请在新目录重建基线")


class AgentCampaign(Campaign):
    """Share the control runs, measurements and confirmation with automatic search."""

    def profile_for(self, state, target):
        # The agent selected this trial using the last measured champion.
        if "measured_profile" not in state:
            state["measured_profile"] = self.collect_profile(target)
        return state["measured_profile"]

    def search(self, state, replay=None):
        if self.plan is not None:
            save(self.folder / "proposal.json", self.plan)
        self.prepare(state)
        observe(self, state)
        if self.plan is None:
            return dict(status="baseline", reason="已采集图证据和两次基线，等待 Codex 提案",
                        spec=baseline(), gate=self.gate)

        screen = self.trial("screen", self.candidate, "执行 Codex 提案，见 proposal.json")
        if screen["status"] == "ok":
            decision = self.decide(screen)
        else:
            decision = dict(status="baseline", reason=screen["reason"], failure=screen["status"],
                            spec=baseline(), gate=self.gate)
        _check_sources(self.expected_source)
        entry = record(self, state, self.plan, screen, decision)
        if decision["promoted"] and not self.demo and not self.prof:
            prof = self.profile
            self.profile = self.collect_profile(state["champion"], "next-profile-job")
            state["measured_profile"] = self.profile
            save(self.folder / "next-profile.json", self.profile)
            observe(self, state)
            self.profile = prof
        _check_sources(self.expected_source)
        save(self.folder / "feedback.json", entry)
        return decision

    def launch(self, path, spec, profiling=False):
        _check_sources(self.expected_source)
        super().launch(path, spec, profiling)
        _check_sources(self.expected_source)

    def advance(self, manifest, state, plan=None, spec=None):
        self.plan, self.candidate = plan, spec
        self.expected_source = manifest["source"]
        index = len(state["history"]) + (2 if plan else 1)
        if (self.out / f"round-{index:04}").exists():
            raise RuntimeError("存在未完成的实验，请检查该轮日志并在新目录初始化")
        result = self.run_round(index, state)
        context = context_for(manifest, state)
        save(self.folder / "context.json", context)
        save(self.out / "context.json", context)
        print(f"上下文 {self.out / 'context.json'}  剩余 {context['remaining_rounds']} 轮，"
              f"最佳轮次 {context['best_round'] or '暂无'}", flush=True)
        return 2 if result["status"] == "stopped" else 0


def _check_limits(cfg, defaults, rounds):
    if type(rounds) is not int or rounds < 1:
        raise ValueError("--max-rounds 必须是正整数")
    if (set(cfg) != set(defaults)
            or any(type(v) is not type(defaults[k]) or not math.isfinite(v) or v < 0 for k, v in cfg.items())
            or cfg["candidates"] != 1 or min(cfg["timeout_s"], cfg["budget_s"]) < 1
            or not defaults["min_gain"] <= cfg["min_gain"] < 1
            or any(cfg[k] > defaults[k] for k in ("memory_mib", "memory_slack"))
            or any(cfg[k] != defaults[k] for k in ("steps", "warmup", "world_size", "tp_size", "atol", "rtol"))):
        raise ValueError("Agent 不能改变训练量或放宽默认验收门槛，时间预算必须为正")


def initialize(args, out, defaults, prof):
    cfg = {k: getattr(args, k, v) for k, v in defaults.items()}
    cfg["candidates"] = 1
    _check_limits(cfg, defaults, args.max_rounds)
    if args.repo and args.scenario:
        raise ValueError("真机和模拟场景不能混用")
    with lock(out):
        if (out / "manifest.json").exists():
            raise ValueError("实验已初始化，请读取 context.json 后使用 agent-step")
        backend = Ascend(args.repo, out, cfg) if args.repo else Demo(cfg, args.scenario or "normal")
        campaign = AgentCampaign(backend, out, cfg, prof=prof)
        manifest = campaign.manifest()
        manifest["agent"] = dict(max_rounds=args.max_rounds, session=secrets.token_hex(16))
        if args.experience:
            manifest["agent"]["experience"] = previous_experience(args.experience, campaign.demo)
        campaign.check_manifest(manifest)
        state = dict(history=[], champion=None, best_gain=0., best_round=None, tight=False, invalid=0)
        return campaign.advance(manifest, state)


def step(args, out, defaults):
    with lock(out):
        manifest = load(out / "manifest.json")
        if "agent" not in manifest:
            raise ValueError("需要 agent-init 创建的实验目录")
        _check_sources(manifest["source"])
        cfg = manifest["contract"]
        _check_limits(cfg, defaults, manifest["agent"]["max_rounds"])
        state = load(out / "state.json")
        context = context_for(manifest, state)
        if digest(context) != digest(load(out / "context.json")):
            raise ValueError("上下文与实验记录不一致")
        if context["stopped"] or context["remaining_rounds"] <= 0:
            raise ValueError("已停止或实验轮次已用完")
        if context["simulation"] != (args.repo is None):
            raise ValueError("真机每次都需要 --repo，模拟实验不能切换到真机")
        plan = read_proposal(args.proposal)
        spec = resolve(plan, context, state["history"])
        backend = (Demo(cfg, context["scenario"]) if context["simulation"] else Ascend(args.repo, out, cfg))
        campaign = AgentCampaign(backend, out, cfg, prof=manifest["profile"])
        campaign.check_manifest(dict(campaign.manifest(), agent=manifest["agent"]))
        return campaign.advance(manifest, state, plan, spec)
