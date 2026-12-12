"""cpl —— 命令行入口。

    cpl plan                只打印方案，零成本
    cpl up                  全自动部署（默认未审查版）
    cpl status / down / logs / bench / presets
"""

from __future__ import annotations

import json
import os
import sys
import time

import typer

from dataclasses import replace

from . import dsv41, engine, llama, models, provision, remote, seppia, state, tunnel
from .presets import GPU_TIERS, PRESETS, get, recommend

app = typer.Typer(add_completion=False, help="一条命令把 Colab 变成你的私人模型服务器")

# 默认部署未审查版；要原版就显式 -p qwen-fast
DEFAULT_PRESET = "qwen-uncensored"


# ---------------------------------------------------------------- 只读命令


@app.command("presets")
def cmd_presets() -> None:
    """列出预设和它们的资源需求。"""
    for preset in PRESETS.values():
        tier = GPU_TIERS[preset.gpu]
        typer.echo(
            f"{preset.name:16} {preset.weights_gb:6.1f} GB  "
            f"{tier.name:8}  {preset.backend:6}  "
            f"{preset.expected_tps:16} {preset.description}"
        )


@app.command("plan")
def cmd_plan(preset: str = typer.Option(DEFAULT_PRESET, "--preset", "-p")) -> None:
    """打印将要做什么，不创建实例、不产生费用。"""
    p = get(preset)
    tier = GPU_TIERS[p.gpu]
    st = state.State.load()

    typer.echo(f"预设      {p.name} — {p.description}")
    typer.echo(f"模型      {p.repo}  ({p.include})")
    typer.echo(f"权重      {p.weights_gb} GB，加包和余量约需 {p.total_disk_gb()} GB 磁盘")
    typer.echo(f"显卡      {tier.name}（{tier.vram_gib} GiB）{tier.note}")
    typer.echo(f"运行时    {p.backend}")
    typer.echo(f"上下文    {p.context:,} token")
    typer.echo(f"端口      远端 {p.remote_port} → 本地 {p.remote_port}")
    typer.echo(f"审查状态  {p.review}")
    typer.echo(f"预期速度  {p.expected_tps}")

    if not p.fits(tier):
        typer.echo(
            f"\n注意：{p.name} 在 {tier.vram_gib} GiB 上偏紧，可能落到读盘模式（速度大幅下降）。",
            err=True,
        )
    typer.echo(f"\n建议        {', '.join(x.name for x in recommend(tier)) or '无'}")
    if st.phase not in ("planned", "stopped", "failed"):
        typer.echo(f"当前状态    {state.describe(st)}")
    typer.echo("\n什么都没做。")


@app.command("status")
def cmd_status() -> None:
    """实例、服务、隧道、显存。"""
    st = state.State.load()
    typer.echo(state.describe(st))
    try:
        rows = provision.sessions()
    except RuntimeError as exc:
        typer.echo(f"查询会话失败：{exc}", err=True)
        return
    if not rows:
        typer.echo("Colab 上没有活跃会话。")
        return
    for row in rows:
        typer.echo(f"  会话 {row['name']}")
    if st.session:
        try:
            name, total, used = remote.gpu(st.session)
            typer.echo(f"  显卡 {name}  显存 {used}/{total} MiB")
        except remote.RemoteError:
            typer.echo("  显卡信息不可用（实例可能正在启动或已回收）")


@app.command("logs")
def cmd_logs(
    lines: int = typer.Option(60, "--lines", "-n", help="显示末尾多少行"),
    source: str = typer.Option(
        "serve", "--source", "-s", help="serve|engine|download|pack|install"
    ),
    follow: bool = typer.Option(False, "--follow", "-f", help="持续刷新，Ctrl-C 退出"),
) -> None:
    """看远端日志。默认是服务启动日志。"""
    st = state.State.load()
    if not st.session:
        raise typer.Exit("还没有部署过，先跑 cpl up")

    try:
        path = remote.log_path(st.session, source)
    except remote.RemoteError as exc:
        raise typer.Exit(str(exc))

    if not follow:
        typer.echo(f"# {path}")
        typer.echo(remote.tail(st.session, path, lines))
        return

    typer.echo(f"# {path}（Ctrl-C 退出）")
    seen = ""
    try:
        while True:
            chunk = remote.tail(st.session, path, lines)
            if chunk != seen:
                typer.echo(chunk)
                seen = chunk
            time.sleep(3)
    except KeyboardInterrupt:
        typer.echo("\n已停止。")


@app.command("bench")
def cmd_bench() -> None:
    """冒烟 + 计时：确认能生成，并给出首字延迟。"""
    st = state.State.load()
    if not st.model_id:
        raise typer.Exit("还没有就绪的模型，先跑 cpl up")
    result = tunnel.smoke(st.local_port, st.model_id)
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2))


# ---------------------------------------------------------------- 有副作用的命令


def _prepare_backend(session: str, p, backend: str) -> str:
    """按后端把运行时准备好。返回 seppia 用的 sm 值（其它后端为空串）。"""
    if backend == "seppia":
        name, _, _ = remote.gpu(session)
        typer.echo(seppia.LICENSE_NOTICE)
        return seppia.ensure_built(session, name)
    if backend == "llama":
        if not llama.installed(session):
            llama.install(session)
        return
    if backend == "dsv41":
        # DeepSeek 不走发布包：包里的架构不含 sm_80，只能源码编译
        dsv41.ensure_built(session)
        return ""
    engine.install(session, p.engine_version)
    name, _, _ = remote.gpu(session)
    engine.ensure_arch(session, name, p.engine_version)
    return ""


def _start_service(session: str, p, port: int, backend: str, sm: str = "") -> None:
    """起服务。strata 要先建包；llama / seppia 直接读 GGUF。"""
    if backend == "seppia":
        remote.run_background(
            session,
            seppia.serve_script(p, models.weights_dir(p.name), port, sm),
            f"{remote.WORKDIR}/serve.log",
        )
        return
    if backend == "llama":
        remote.run_background(
            session,
            llama.serve_script(p, models.weights_dir(p.name), port),
            f"{remote.WORKDIR}/serve.log",
        )
        return

    if backend == "dsv41":
        dsv41.pack(session, models.weights_dir(p.name))
        remote.run_background(
            session,
            dsv41.serve_script(p, models.weights_dir(p.name), port),
            f"{remote.WORKDIR}/serve.log",
        )
        return

    pack_dir = models.pack(session, p)
    models.install_pack(session, pack_dir, p.model_key)
    remote.run_background(
        session,
        models.serve_script(p, models.weights_dir(p.name), port),
        f"{remote.WORKDIR}/serve.log",
    )


@app.command("up")
def cmd_up(
    preset: str = typer.Option(DEFAULT_PRESET, "--preset", "-p"),
    session: str = typer.Option("", "--session", "-s", help="默认 cpl-<preset>"),
    local_port: int = typer.Option(0, "--local-port", help="默认跟远端一致"),
    context: int = typer.Option(0, "--context", help="覆盖预设的上下文长度"),
    backend: str = typer.Option(
        "", "--backend",
        help="覆盖预设的运行时：strata|llama|dsv41|seppia（seppia 见许可证说明）",
    ),
    yes: bool = typer.Option(False, "--yes", "-y", help="跳过确认"),
) -> None:
    """申请实例 → 装运行时 → 下权重 → 起服务 → 建隧道 → 冒烟。"""
    p = get(preset)
    if context:
        p = replace(p, context=context)
    chosen = backend or p.backend
    if chosen not in ("strata", "llama", "dsv41", "seppia"):
        raise typer.Exit(f"未知后端 {chosen!r}：可选 strata|llama|dsv41|seppia")
    p = replace(p, backend=chosen)
    tier = GPU_TIERS[p.gpu]
    session = session or f"cpl-{p.name}"
    local_port = local_port or p.remote_port

    if not yes:
        typer.echo(
            f"将申请 {tier.name}（{tier.vram_gib} GiB）实例 {session!r}，"
            f"下载 {p.weights_gb} GB 权重。\n"
            "实例运行期间会消耗 Colab 计算单元。继续？[y/N] ",
            nl=False,
        )
        if input().strip().lower() not in ("y", "yes"):
            raise typer.Exit("已取消。")

    try:
        state.acquire_lock()
    except state.Busy as exc:
        raise typer.Exit(str(exc))

    st = state.State.load()
    st.owner_pid = os.getpid()
    st.preset, st.session = p.name, session
    st.remote_port, st.local_port = p.remote_port, local_port
    st.save()

    try:
        st.advance("provisioning")
        provision.ensure(session, tier)
        name, total, _ = remote.gpu(session)
        st.gpu_name = name
        typer.echo(f"实例就绪：{name}（{total} MiB）")

        st.advance("provisioning", f"准备运行时（{p.backend}）")
        sm = _prepare_backend(session, p, p.backend)
        typer.echo(f"运行时就绪（{p.backend}）")

        st.advance("downloading")
        models.download(session, p)
        typer.echo("权重就绪")

        st.advance("serving")
        port = remote.pick_port(session, p.remote_port)
        st.remote_port = port
        _start_service(session, p, port, p.backend, sm)
        remote.wait_http(session, port)
        typer.echo("服务已就绪")

        st.advance("tunneled")
        proc = tunnel.start(session, local_port, port)
        info = tunnel.wait_ready(local_port)
        st.model_id = info["data"][0]["id"]
        st.context = info["data"][0].get("meta", {}).get("n_ctx", 0) or p.context
        st.pid = proc.pid

        result = tunnel.smoke(local_port, st.model_id)
        state.advance_if_owner(st, "ready", st.model_id)
        typer.echo(
            f"\n可用：http://127.0.0.1:{local_port}/v1\n"
            f"模型：{st.model_id}  上下文：{st.context:,}\n"
            f"冒烟：{result['latency_s']}s  {result['answer']!r}\n"
            f"收工记得 cpl down。"
        )
    except (RuntimeError, remote.RemoteError, OSError) as exc:
        state.advance_if_owner(st, "failed", str(exc)[:200])
        typer.echo(f"\n失败：{exc}", err=True)
        typer.echo("现场保留，修好后重跑 cpl up 会从断点继续。", err=True)
        raise typer.Exit(1)


@app.command("down")
def cmd_down(
    all_sessions: bool = typer.Option(False, "--all", help="停掉所有 cpl-* 会话"),
) -> None:
    """停服务、释放实例、关隧道。"""
    st = state.State.load()
    targets = []
    if all_sessions:
        targets = [r["name"] for r in provision.sessions() if r["name"].startswith("cpl-")]
    elif st.session:
        targets = [st.session]

    for name in targets:
        typer.echo(f"释放 {name} …")
        provision.stop(name)
    st.clear()
    typer.echo("已释放。" if targets else "没有要释放的实例。")


def main() -> None:  # pragma: no cover
    app()


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
