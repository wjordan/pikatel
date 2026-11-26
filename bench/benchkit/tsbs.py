"""TSBS influx lines on stdin to one JSON object per series on stdout: labels and values in time order.

    tsbs_generate_data --use-case=devops --seed=123 --scale=100 --log-interval=10s --format=influx \\
        --timestamp-start=2023-06-11T00:00:00Z --timestamp-end=2023-06-11T01:00:00Z \\
      | python3 -m benchkit.tsbs | gzip -9n > testdata/tsbs-devops.jsonl.gz

A series is one field of one measurement of one host, named `<measurement>_<field>` with the
row's tags as labels, as TSBS's own Prometheus and VictoriaMetrics loaders name it.
"""
import json
import sys


def main():
    series = {}
    for line in sys.stdin:
        head, fields, _ = line.rstrip("\n").split(" ")
        measurement, *tags = head.split(",")
        for field in fields.split(","):
            name, value = field.split("=")
            series.setdefault((measurement + "_" + name, *tags), []).append(float(value.rstrip("i")))
    for (name, *tags), values in series.items():
        labels = {"__name__": name, **dict(tag.split("=", 1) for tag in tags)}
        print(json.dumps({"l": labels, "v": [int(v) if v == int(v) else v for v in values]}, separators=(",", ":")))


if __name__ == "__main__":
    main()
