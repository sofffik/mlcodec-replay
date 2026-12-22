"""Markdown tables from the logs of gradient_coder.py, recording.py and without_recompute.py: python tables.py LOG [LOG ...]
Written by OpenCode from a specification, reviewed and corrected. Copyright (c) 2026 Sofia Budman (LICENSE.md)."""
import json
import os
import re
import sys
from statistics import median


def fail(path, lineno, message):
    print("tables.py: {}:{}: malformed RES line: {}".format(path, lineno, message), file=sys.stderr)
    sys.exit(1)


def is_num(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def fmt(value, decimals):
    return "-" if value is None else ("{:.%df}" % decimals).format(value)


def med(values):
    return median(values) if values else None


def esc(value):
    return str(value).replace("|", "\\|").replace("\n", " ")


def md_table(headers, rows):
    lines = ["| " + " | ".join(esc(h) for h in headers) + " |",
             "|" + "|".join("---" for _ in headers) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(esc(c) for c in row) + " |")
    return "\n".join(lines)


def parse_job_package(line):
    args = line[3:].strip().split("|", 1)[0].strip()
    match = re.search(r"--package(?:=|\s+)(?:\"([^\"]+)\"|'([^']+)'|(\S+))", args)
    if not match:
        return None
    for group in match.groups():
        if group is not None:
            return group
    return None


def load(paths):
    records = []
    for path in paths:
        try:
            handle = open(path, encoding="utf-8-sig")
        except OSError as exc:
            print("tables.py: {}: cannot read: {}".format(path, exc), file=sys.stderr)
            sys.exit(1)
        pending = []
        with handle:
            for lineno, raw in enumerate(handle, 1):
                line = raw.rstrip("\r\n").lstrip()
                if line == "RES" or line.startswith("RES ") or line.startswith("RES\t"):
                    payload = line[3:].strip()
                    try:
                        obj = json.loads(payload)
                    except Exception as exc:
                        fail(path, lineno, str(exc))
                    if not isinstance(obj, dict) or not isinstance(obj.get("stage"), str):
                        fail(path, lineno, 'expected a JSON object with a string "stage"')
                    rec = {"data": obj, "file": path, "line": lineno, "job_package": None}
                    records.append(rec)
                    pending.append(rec)
                elif line == "JOB" or line.startswith("JOB ") or line.startswith("JOB\t"):
                    package = parse_job_package(line)
                    for rec in pending:
                        rec["job_package"] = package
                    pending = []
    return records


def folder_name(path):
    text = str(path).replace("\\", "/").rstrip("/")
    return os.path.basename(text) or text


VARIANT_ORDER = ["bf16", "clip", "accum4", "fp32"]


def kind1(records):
    rows = {}
    variants = []
    for rec in records:
        d = rec["data"]
        stage = d["stage"]
        if stage not in ("code", "others"):
            continue
        variant = d.get("variant")
        if variant is None:
            continue
        variant = str(variant)
        if variant not in variants:
            variants.append(variant)
        package = d.get("package") or rec.get("job_package")
        if stage == "code":
            label = folder_name(package) if package else "code"
            key = ("code", str(package) if package else "")
        else:
            name = d.get("name") or d.get("method") or "others"
            key = ("others", str(name), str(package) if package else "")
            label = "{} ({})".format(name, folder_name(package)) if package else str(name)
        if key not in rows:
            rows[key] = {"label": label, "cells": {}}
        bpp = d.get("bpp")
        bpp = float(bpp) if is_num(bpp) else None
        enc = d.get("enc_s")
        if isinstance(enc, list):
            values = [float(x) for x in enc if is_num(x)]
            enc = median(values) if values else None
        elif is_num(enc):
            enc = float(enc)
        else:
            enc = None
        rows[key]["cells"][variant] = {"bpp": bpp, "enc_s": enc}
    if not rows:
        return None
    ordered = [v for v in VARIANT_ORDER if v in variants]
    ordered += [v for v in variants if v not in VARIANT_ORDER]
    out = ["## Gradient coder: bytes per parameter"]
    body = []
    for row in rows.values():
        body.append([row["label"]] + [fmt(row["cells"].get(v, {}).get("bpp"), 3) for v in ordered])
    out.append(md_table(["method"] + ordered, body))
    out.append("")
    out.append("## Gradient coder: encode seconds (enc_s)")
    body = []
    for row in rows.values():
        body.append([row["label"]] + [fmt(row["cells"].get(v, {}).get("enc_s"), 2) for v in ordered])
    out.append(md_table(["method"] + ordered, body))
    out.append("")
    out.append("### Smallest method and best stream/package row vs planes+zstd1")
    for variant in ordered:
        entries = []
        for key, row in rows.items():
            cell = row["cells"].get(variant)
            if cell and cell["bpp"] is not None:
                entries.append((row["label"], cell["bpp"], key[0] == "code"))
        if not entries:
            out.append("- {}: no data".format(variant))
            continue
        small_label, small_bpp, _ = min(entries, key=lambda item: item[1])
        base = next((item for item in entries if item[0] == "planes+zstd1"), None)
        others = [item for item in entries if item[2]]      # our coder only
        if base is None:
            out.append("- {}: smallest method {} ({:.3f}); no planes+zstd1 baseline".format(
                variant, small_label, small_bpp))
            continue
        if not others:
            out.append("- {}: smallest method {} ({:.3f}); no stream/package row to compare with planes+zstd1 ({:.3f})".format(
                variant, small_label, small_bpp, base[1]))
            continue
        best_label, best_bpp, _ = min(others, key=lambda item: item[1])
        zstd = base[1]
        pct = 100.0 * (1.0 - best_bpp / zstd) if zstd else 0.0
        if round(pct, 2) < 0:
            comparison = "is LARGER than planes+zstd1 ({:.3f}) by {:.2f}%".format(zstd, -pct)
        else:
            comparison = "is {:.2f}% smaller than planes+zstd1 ({:.3f})".format(pct, zstd)
        out.append("- {}: smallest method {} ({:.3f}); best stream/package row {} ({:.3f}) {}".format(
            variant, small_label, small_bpp, best_label, best_bpp, comparison))
    return "\n".join(out)


def kind2(records):
    runs = []
    profiles = []
    run = None
    current_file = None
    for rec in records:
        d = rec["data"]
        stage = d["stage"]
        if rec["file"] != current_file:
            current_file = rec["file"]
            run = None
        if stage == "setup":
            run = {"setup": d, "blocks": [], "restores": [], "summary": None}
            runs.append(run)
        elif stage in ("block", "restore", "summary", "profile"):
            if stage == "profile":
                profiles.append((d, run, len(runs)))
            if run is not None:
                if stage == "block":
                    run["blocks"].append(d)
                elif stage == "restore":
                    run["restores"].append(d)
                elif stage == "summary":
                    run["summary"] = d
    if not runs and not profiles:
        return None
    out = []
    if runs:
        out.append("## Recording runs")
        headers = ["mode", "variant", "work", "plain ms", "recorded ms", "added ms",
                   "added %", "bytes per parameter", "extra VRAM MB", "misses", "restored exact"]
        body = []
        for run in runs:
            setup = run["setup"] or {}
            summary = run["summary"] or {}
            mode = setup.get("mode")
            if mode is None:
                mode = summary.get("mode")
            variant = setup.get("variant")
            if variant is None:
                variant = summary.get("variant")
            work = setup.get("work")
            plains, recs, diffs, pcts, bpps, vrams, misses = [], [], [], [], [], [], []
            for block in run["blocks"]:
                plain = block.get("plain_ms")
                plain = float(plain) if is_num(plain) else None
                if plain is not None and is_num(block.get("plain_after_ms")):
                    plain = (plain + float(block["plain_after_ms"])) / 2      # the percentage is taken the same way
                if plain is not None:
                    plains.append(plain)
                recorded = block.get("recorded_ms")
                if not is_num(recorded):
                    recorded = block.get("other_ms")
                recorded = float(recorded) if is_num(recorded) else None
                if recorded is not None:
                    recs.append(recorded)
                if plain is not None and recorded is not None:
                    diffs.append(recorded - plain)
                if is_num(block.get("added_percent")):
                    pcts.append(float(block["added_percent"]))
                elif plain is not None and recorded is not None and plain != 0:
                    pcts.append(100.0 * (recorded - plain) / plain)
                if is_num(block.get("bytes_per_param")):
                    bpps.append(float(block["bytes_per_param"]))
                if is_num(block.get("extra_vram_mb")):
                    vrams.append(float(block["extra_vram_mb"]))
                if is_num(block.get("misses")):
                    misses.append(block["misses"])
            if pcts:
                pct_text = "{:.2f} [{:.2f}-{:.2f}]".format(median(pcts), min(pcts), max(pcts))
            else:
                pct_text = "-"
            if misses:
                total_misses = sum(misses)
                miss_text = str(int(total_misses)) if float(total_misses).is_integer() else str(total_misses)
            else:
                miss_text = "-"
            if run["restores"]:
                exact_text = "yes" if all(x.get("exact") is True for x in run["restores"]) else "NO"
            else:
                exact_text = "-"
            body.append([
                "-" if mode is None else mode,
                "-" if variant is None else variant,
                "-" if work is None else work,
                fmt(med(plains), 1), fmt(med(recs), 1), fmt(med(diffs), 1),
                pct_text, fmt(med(bpps), 3), fmt(max(vrams) if vrams else None, 1),
                miss_text, exact_text,
            ])
        out.append(md_table(headers, body))
    for index, (profile, run, run_no) in enumerate(profiles, 1):
        items = []
        parts = profile.get("parts_ms")
        kernels = profile.get("kernels_ms")
        if isinstance(parts, dict):
            items.extend(parts.items())
        if isinstance(kernels, dict):
            items.extend(kernels.items())
        items = [(str(name), float(ms)) for name, ms in items if is_num(ms)]
        items.sort(key=lambda item: item[1], reverse=True)
        tag = ""
        if run is not None:
            setup = run["setup"] or {}
            bits = ["run {}".format(run_no)]
            if setup.get("mode") is not None:
                bits.append(str(setup.get("mode")))
            if setup.get("variant") is not None:
                bits.append(str(setup.get("variant")))
            tag = " (" + ", ".join(bits) + ")"
        out.append("")
        out.append("### Profile {}{}".format(index, tag))
        out.append(md_table(["part", "ms"], [[name, "{:.2f}".format(ms)] for name, ms in items]))
    return "\n".join(out)


KIND3_STAGES = {"recompute", "restore without model, data and GPU", "recorded"}


def kind3(records):
    body = []
    for rec in records:
        d = rec["data"]
        stage = d["stage"]
        if stage not in KIND3_STAGES:
            continue
        condition = d.get("condition")
        if condition is None or condition == "":
            condition = stage
        exact = "-" if "exact" not in d else "yes" if d["exact"] is True else "NO"
        seconds = d.get("seconds")
        seconds_text = fmt(float(seconds), 2) if is_num(seconds) else "-"
        body.append([condition, exact, seconds_text])
    if not body:
        return None
    return "## Recompute and restore checks\n" + md_table(["condition", "exact", "seconds"], body)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    if len(sys.argv) < 2:
        print("usage: python tables.py LOG [LOG ...]", file=sys.stderr)
        sys.exit(2)
    records = load(sys.argv[1:])
    chunks = []
    for build in (kind1, kind2, kind3):
        text = build(records)
        if text:
            chunks.append(text)
    if chunks:
        print("\n\n".join(chunks))


if __name__ == "__main__":
    main()
