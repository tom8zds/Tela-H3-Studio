#!/usr/bin/env python3
"""Replay realistic Tela progress streams for Studio/HUD acceptance and Rust parity checks.

Modes:
  new     Original 5-line ANSI HUD embedded in truecolor half-block sampling
          preview rows: cursor hide/show, CR+ESC[K calibrate status, full-frame
          redraws (`ESC[NA\\r`, `ESC[K\\n`), stage changes encode -> step 1..N ->
          decode -> done, speed/elapsed/sampling ETA/VRAM/resident.
  legacy  Old engine plain-text swap progress (`Swap i/6 sigma=... block b/50`),
          no ANSI HUD, no sampling preview and no completion metrics.

Examples (pipe into a Rust parser/PTY harness):
  python3 tools/replay_tela_hud.py --mode new --crlf --chunk-size 7 --delay-ms 20
  python3 tools/replay_tela_hud.py --mode legacy --delay-ms 0
  python3 tools/replay_tela_hud.py --mode new --fail
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path
from typing import Iterable, Iterator

RESET = "\x1b[0m"
BONE = "\x1b[38;2;244;239;231m"
BONE_BOLD = "\x1b[1;38;2;244;239;231m"
SMOKE = "\x1b[38;2;128;123;119m"
SMOKE_DIM = "\x1b[38;2;90;86;82m"
MARK = "\x1b[38;2;198;160;110m◍"
SEP = f" {SMOKE_DIM}·{RESET} "
GLYPHS = ("·", "░", "▒", "▓", "█")


def sfumato_bar(fraction: float, width: int = 24) -> str:
    fraction = max(0.0, min(1.0, float(fraction)))
    if fraction <= 0.0001:
        return "\x1b[38;2;57;52;49m" + "·" * width + RESET
    if fraction >= 0.9999:
        return BONE + "█" * width + RESET
    lead = fraction * width
    out: list[str] = []
    prev = -1
    tones = (
        "\x1b[38;2;57;52;49m",
        "\x1b[38;2;90;86;82m",
        "\x1b[38;2;128;123;119m",
        "\x1b[38;2;190;184;176m",
        BONE,
    )
    for i in range(width):
        d = lead - i - 0.5
        lv = 4 if d > 1.5 else 3 if d > 0.5 else 2 if d > -0.5 else 1 if d > -1.5 else 0
        if lv != prev:
            out.append(tones[lv])
            prev = lv
        out.append(GLYPHS[lv])
    out.append(RESET)
    return "".join(out)


def _preview_pixels(frame: int, rows: int, cols: int) -> list[list[tuple[int, int, int]]]:
    pixels: list[list[tuple[int, int, int]]] = []
    for y in range(rows * 2):
        row: list[tuple[int, int, int]] = []
        for x in range(cols):
            phase = (frame * 19 + x * 23 + y * 11) % 256
            r = 24 + phase
            g = 40 + (phase * 3 + frame * 17) % 180
            b = 70 + (phase * 5 + y * 9) % 160
            row.append((r, g, b))
        pixels.append(row)
    return pixels


def _halfblock_row(pixels: list[tuple[int, int, int]], y: int) -> str:
    top = pixels[y * 2]
    bot = pixels[y * 2 + 1]
    parts: list[str] = []
    for (tr, tg, tb), (br, bg, bb) in zip(top, bot):
        parts.append(
            f"\x1b[38;2;{tr};{tg};{tb}m\x1b[48;2;{br};{bg};{bb}m▀"
        )
    parts.append(RESET)
    return "".join(parts)


def format_hud_lines(
    *,
    phase: str,
    step: int = 0,
    steps: int = 6,
    block: int = 50,
    blocks: int = 50,
    elapsed: float = 0.0,
    eta: float | None = None,
    speed: float = 3.5,
    tops: int = 424,
    output: str = "out.mp4",
    done: bool = False,
) -> list[str]:
    line1 = (
        f"{MARK} {BONE_BOLD}tela{RESET}  0.92 MP{SEP}{SMOKE}73f{SEP}"
        f"{SMOKE}Simulated GPU (sm_89){SEP}{SMOKE}quant{RESET}"
    )
    timing = f"{BONE}{elapsed:5.1f} s{RESET}"
    if phase == "calibrate":
        frac = block / max(1, blocks)
        stage_lbl = "calibrate"
        bar = sfumato_bar(frac, 24)
        timing = f"{BONE}{block}/{blocks}{RESET} {SMOKE}{elapsed:.1f} s"
        if 0 < block < blocks and eta is not None:
            timing += f" / ~{eta:.0f} s"
        timing += RESET
    elif phase == "encode":
        stage_lbl = "encode"
        bar = sfumato_bar(0.45 + 0.02 * (int(elapsed * 10) % 20), 24)
    elif phase == "sample":
        stage_lbl = f"step {step}/{steps}"
        bar = sfumato_bar(min(0.96, step / max(1, steps)), 24)
    elif phase == "decode":
        stage_lbl = "decode"
        bar = sfumato_bar(0.94, 24)
    else:
        stage_lbl = f"done {steps}/{steps}"
        bar = sfumato_bar(1.0, 24)
    if phase == "sample" and eta is not None:
        timing += f" {SMOKE}/ ~{eta:.0f} s{RESET}"
    line2 = f"{BONE}{stage_lbl:<10}{RESET} {bar}   {timing}"
    line3 = (
        f"{SMOKE}{'vram':<10}{RESET} {BONE}7.0 / 24.0 GB{SEP}"
        f"{SMOKE}50/50 res{SEP}{SMOKE}ring active{RESET}"
    )
    line4 = (
        f"{SMOKE}{'compute':<10}{RESET} {BONE}spark 20%{SEP}"
        f"{SMOKE}{speed:.1f} s/step{SEP}{BONE}{tops} TOPS{RESET}"
    )
    marker = "✓" if done else "→"
    done_dec = f"{elapsed:.1f} s" if done else "--"
    line5 = (
        f"{BONE}{marker} {output}{RESET}  {SMOKE}(enc 1.9 s · dit {speed * steps:.1f} s · dec {done_dec}){RESET}"
    )
    return [line1, line2, line3, line4, line5]


def format_hud_frame(
    *,
    rows: int = 12,
    cols: int = 6,
    frame_index: int = 0,
    redraw: bool = False,
    crlf: bool = False,
    **hud_kwargs,
) -> str:
    hud_lines = format_hud_lines(**hud_kwargs)
    pixels = _preview_pixels(frame_index, rows, cols)
    out: list[str] = [f"\x1b[{rows}A\r" if redraw else "\x1b[?25l"]
    top_pad = max(0, (rows - 9) // 2)
    eol = "\r\n" if crlf else "\n"
    for r in range(rows):
        out.append(_halfblock_row(pixels, r))
        rel = r - top_pad
        if 0 <= rel < 9 and rel % 2 == 0:
            out.append("  ")
            out.append(hud_lines[rel // 2])
        out.append("\x1b[K" + eol)
    return "".join(out)


def format_calibrate_status(
    block: int,
    blocks: int,
    elapsed: float,
    *,
    eta: float | None = None,
    label: str = "calibrate",
) -> str:
    frac = block / max(1, blocks)
    eta_txt = f" / ~{eta:.0f} s" if 0 < block < blocks and eta is not None else ""
    suffix = f" {SMOKE_DIM}·{RESET} {SMOKE}{label}{RESET}" if label else ""
    return (
        f"\r{MARK} {BONE}loading  {RESET}  {sfumato_bar(frac, 24)}   "
        f"{BONE}{block}/{blocks}{RESET} {SMOKE}blocks{RESET} {BONE}{elapsed:.1f} s{RESET}"
        f"{SMOKE}{eta_txt}{RESET}{suffix}\x1b[K"
    )


def iter_events(
    mode: str = "new",
    *,
    rows: int = 12,
    cols: int = 6,
    crlf: bool = False,
    delay_ms: int = 0,
    pause_ms: int = 0,
    steps: int = 6,
    fail: bool = False,
    wrap_legacy: bool = False,
) -> Iterator[tuple[float, str]]:
    """Yield (delay_seconds_before_chunk, text)."""
    delay = max(0, int(delay_ms)) / 1000.0
    pause = max(0, int(pause_ms)) / 1000.0
    if mode == "legacy":
        if wrap_legacy:
            yield (0.0, "\x1b[?25l")
        lines = ["Swap 1/6 sigma=1.000000 block 0/50"]
        lines += ["Swap 2/6 sigma=0.990476 block 10/50",
                  "Swap 2/6 sigma=0.990476 block 20/50",
                  "Swap 2/6 sigma=0.990476 block 30/50",
                  "Swap 2/6 sigma=0.990476 block 40/50",
                  "Swap 2/6 sigma=0.990476 block 50/50"]
        lines += [f"Swap {s}/6 sigma=0.990476 block 50/50" for s in range(3, 6)]
        lines += ["Swap 6/6 done 6/6"]
        for idx, line in enumerate(lines):
            yield (delay if idx else 0.0, line + "\n")
            if pause and idx == 4:
                yield (pause, "")
        if wrap_legacy:
            yield (delay, "\x1b[?25h\n")
        return

    # mode == "new" (default)
    eol = "\r\n" if crlf else "\n"
    yield (0.0, format_calibrate_status(6, 50, 0.6, eta=5.0, label="calibrate"))
    yield (delay, format_calibrate_status(25, 50, 1.2, eta=2.4, label="calibrate"))
    yield (delay, format_calibrate_status(50, 50, 1.8, eta=None, label="calibrate"))
    yield (delay, "\r\x1b[K")
    yield (delay, format_hud_frame(rows=rows, cols=cols, frame_index=0, redraw=False, crlf=crlf,
                                   phase="encode", elapsed=2.0, speed=3.5, steps=steps))
    if pause:
        yield (delay + pause, "")
    total_elapsed = 14.7
    for st in range(1, steps + 1):
        eta = total_elapsed + (steps - st) * 3.1
        yield (delay, format_hud_frame(rows=rows, cols=cols, frame_index=st, redraw=True, crlf=crlf,
                                       phase="sample", step=st, steps=steps, elapsed=total_elapsed,
                                       eta=eta, speed=3.1))
        total_elapsed += 3.1
    yield (delay, format_hud_frame(rows=rows, cols=cols, frame_index=steps + 1, redraw=True, crlf=crlf,
                                   phase="decode", elapsed=total_elapsed, speed=3.0, steps=steps))
    yield (delay, format_hud_frame(rows=rows, cols=cols, frame_index=steps + 2, redraw=True, crlf=crlf,
                                   phase="done", step=steps, steps=steps, elapsed=total_elapsed + 2.0,
                                   speed=3.0, done=True))
    yield (delay, "\x1b[?25h" + eol)


def stream_text(mode: str = "new", **kwargs) -> str:
    return "".join(text for _, text in iter_events(mode=mode, **kwargs))


def read_rust_fixture(path: str | Path) -> str:
    """Read the Rust HudCore ANSI fixture without newline translation."""
    return Path(path).read_bytes().decode("utf-8")


def split_rust_fixture(text: str) -> list[str]:
    """Split a recorded Rust HUD stream before each full-frame redraw prefix."""
    return [part for part in re.split(r"(?=\x1b\[\d+A\r)", text) if part]


def emit_rust_fixture(
    stream,
    fixture_path: str | Path,
    *,
    delay_ms: int = 0,
    crlf: bool = False,
    chunk_size: int = 0,
) -> None:
    """Replay the recorded Rust HUD bytes frame-by-frame (optionally CRLF/chunked)."""
    text = read_rust_fixture(fixture_path)
    if crlf:
        text = text.replace("\r\n", "\n").replace("\n", "\r\n")
    delay = max(0, int(delay_ms)) / 1000.0
    for index, chunk in enumerate(split_rust_fixture(text)):
        if index and delay:
            time.sleep(delay)
        if chunk_size and chunk_size > 0:
            for i in range(0, len(chunk), chunk_size):
                stream.write(chunk[i:i + chunk_size])
                stream.flush()
        else:
            stream.write(chunk)
            stream.flush()


def write_chunks(stream, chunks: Iterable[str], *, delay_ms: int = 0, chunk_size: int = 0, flush=None) -> None:
    """Write stream pieces; split into arbitrary char chunks for partial-packet tests."""
    flush = flush or getattr(stream, "flush", lambda: None)
    delay = max(0, int(delay_ms)) / 1000.0
    for chunk in chunks:
        if not chunk:
            continue
        if chunk_size and chunk_size > 0:
            if delay:
                time.sleep(delay)
            for i in range(0, len(chunk), chunk_size):
                stream.write(chunk[i:i + chunk_size])
                flush()
        else:
            if delay:
                time.sleep(delay)
            stream.write(chunk)
            flush()


def emit(
    stream=None,
    *,
    mode: str = "new",
    chunk_size: int = 0,
    delay_ms: int = 0,
    pause_ms: int = 0,
    crlf: bool = False,
    rows: int = 12,
    cols: int = 6,
    steps: int = 6,
    pause_between_events: bool = True,
    **kwargs,
) -> None:
    """Emit replay events to a text stream (defaults to sys.stdout)."""
    stream = stream or sys.stdout
    events = list(iter_events(mode=mode, rows=rows, cols=cols, crlf=crlf, delay_ms=delay_ms,
                              pause_ms=pause_ms, steps=steps, **kwargs))
    if pause_between_events and delay_ms <= 0:
        # Emit each logical event once without artificial sleeps.
        chunks = [text for _, text in events]
        write_chunks(stream, chunks, chunk_size=chunk_size)
        return
    for wait, text in events:
        if wait:
            time.sleep(wait)
        if text:
            write_chunks(stream, [text], chunk_size=chunk_size)
    if hasattr(stream, "flush"):
        stream.flush()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Replay synthetic Tela HUD / legacy swap progress streams")
    parser.add_argument("--mode", choices=("new", "legacy", "rust"), default="new")
    parser.add_argument("--fixture", default="", help="Rust fixture path for --mode rust")
    parser.add_argument("--crlf", action="store_true")
    parser.add_argument("--chunk-size", type=int, default=0)
    parser.add_argument("--delay-ms", type=int, default=0)
    parser.add_argument("--pause-ms", type=int, default=0)
    parser.add_argument("--rows", type=int, default=12)
    parser.add_argument("--cols", type=int, default=6)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--wrap-legacy", action="store_true")
    parser.add_argument("--fail", action="store_true", help="exit 1 after emitting (failure-path replay)")
    parser.add_argument("--to-stderr", action="store_true", help="write stream to stderr (new HUD stderr parity)")
    parser.add_argument("--out", default="", help="write UTF-8 stream to file instead of stdout/stderr")
    args = parser.parse_args(argv)
    stream = (open(args.out, "w", encoding="utf-8", newline="") if args.out
              else (sys.stderr if args.to_stderr else sys.stdout))
    if args.mode == "rust":
        if not args.fixture:
            parser.error("--mode rust requires --fixture")
        try:
            emit_rust_fixture(stream, args.fixture, delay_ms=args.delay_ms,
                              crlf=args.crlf, chunk_size=args.chunk_size)
        finally:
            if args.out:
                stream.close()
        return 1 if args.fail else 0
    try:
        emit(stream, mode=args.mode, crlf=args.crlf, chunk_size=args.chunk_size,
             delay_ms=args.delay_ms, pause_ms=args.pause_ms, rows=args.rows, cols=args.cols,
             steps=args.steps, wrap_legacy=args.wrap_legacy)
    finally:
        if args.out:
            stream.close()
    return 1 if args.fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
