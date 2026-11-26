"""Render one CI comparison as an offline dashboard and a GitHub job summary."""
import sys
import tarfile
from pathlib import Path

from .history import ARCHIVE, member, read_run, render


def area_changes(comparison):
    changes = {}
    for line in comparison.splitlines():
        fields = line.split()
        if len(fields) == 4 and fields[-1] in ("better", "worse", "same", "traded"):
            area, ratio, _, status = fields
            changes[area] = f"{(float(ratio) - 1) * 100:+.2f}% · {status}"
        elif len(fields) == 2 and fields[-1] in ("new", "missing"):
            changes[fields[0]] = fields[1]
    return changes


def summary(run, comparisons):
    default, private = (area_changes(text) for text in comparisons)
    lines = ["## Benchmark comparison", "",
             f"Default seed **{run['verdict']}** · Private seed **{run['seeded'] or 'no result'}**", ""]
    if run["base"]:
        lines.append(f"Baseline `{run['base'][:8]}` → candidate `{run['commit'][:8]}`.")
    if run["failed"]:
        lines.append("Failed correctness checks for " + ", ".join(f"`{name}`" for name in run["failed"]) + ".")
    areas = sorted(default.keys() | private.keys())
    regressions = [name for name in areas if any(
        changes.get(name, "").endswith(("worse", "missing")) for changes in (default, private))]
    if regressions:
        lines.append("Regressions in " + ", ".join(f"`{name}`" for name in regressions) + ".")
    if areas:
        for label, changes in (("Default", default), ("Private", private)):
            if changes:
                counts = [f"{count} {status}" for status in ("better", "same", "traded", "worse", "new", "missing")
                          if (count := sum(v.endswith(status) for v in changes.values()))]
                lines.extend(["", f"{label} seed areas — " + ", ".join(counts) + "."])
        lines.extend(["", "<details><summary>Changes by area</summary>", "",
                      f"Change from baseline. Lower is better. CPU measured in {run['unit'].replace('cpu_s', 'seconds')}.", "",
                      "| Area | Default seed | Private seed |", "|---|---:|---:|"])
        for name in areas:
            lines.append(f"| `{name}` | {default.get(name, '—')} | {private.get(name, '—')} |")
        lines.extend(["", "</details>"])
    else:
        lines.extend(["", "Comparison incomplete. See the Compare step for the last workload reached."])
    return "\n".join(lines)


def main():
    archive, output = map(Path, sys.argv[1:])
    match = ARCHIVE.fullmatch(f"{archive.parent.name}/{archive.name}")
    run = read_run(archive, match)
    with tarfile.open(archive, "r:gz") as report:
        comparisons = [run["comparison"], member(report, "compare-seed.txt").decode()]
    output.write_text(render({"runs": [run], "errors": []}))
    print(summary(run, comparisons))


if __name__ == "__main__":
    main()
