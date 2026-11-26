"""Deterministic metric controls; seed and generation rules are part of corpus identity."""
import math
import random


def generate_metrics(kind, nseries, points):
    rows = []
    for i in range(nseries):
        rng = random.Random(20261105 + i)
        mode = kind if kind != "mixed" else ["counter", "gauge", "histogram", "constant"][i % 4]
        name = {"counter": "http_requests_total", "gauge": "sensor_temperature_celsius",
                "histogram": "request_duration_seconds_bucket", "constant": "process_up"}[mode]
        labels = [("__name__", name), ("instance", f"node-{i:05d}:9100"),
                  ("job", "application"), ("region", ["east", "west", "central"][i % 3])]
        if mode == "histogram":
            labels[1] = ("instance", f"node-{i // 10:05d}:9100")
            labels = [(k, ["east", "west", "central"][(i // 10) % 3] if k == "region" else v)
                      for k, v in labels]
            labels.append(("le", ["0.005", "0.01", "0.025", "0.05", "0.1", "0.25", "0.5", "1", "2.5", "+Inf"][i % 10]))
            rng = random.Random(20261105 + i // 10)
        labels.sort()
        value = float(i * 10) if mode == "counter" else 0.0
        gauge = 20.0 + i % 10
        samples = []
        for j in range(points):
            t = 1790856000000 + j * 15000
            if mode == "counter":
                if j == 317: value = 0.0
                value += rng.randrange(11)
            elif mode == "gauge":
                gauge = .985 * gauge + .015 * (20 + i % 10) + (rng.random() - .5) * .4
                value = round(gauge, 3) if i % 2 else gauge
            elif mode == "histogram":
                value += int(rng.randrange(101) * (i % 10 + 1) / 10)
            else:
                value = 1.0
            samples.append((t, value))
        rows.append((labels, samples))
    return rows


LE = ("0.005", "0.01", "0.025", "0.05", "0.1", "0.25", "0.5", "1", "2.5", "5", "10", "+Inf")
REQUESTS = (("200", "GET", 60), ("200", "POST", 20), ("404", "GET", 6), ("404", "POST", 2), ("500", "GET", 3), ("500", "POST", 1))


def generate_fleet(instances, points):
    """A fleet of services as Prometheus scrapes it, 15 s apart, 30 series an instance:
    request counters by code and method, a latency histogram with its count and sum,
    gauges and constants. Three processes in ten restart, which resets their counters;
    a tenth of the instances leave halfway and as many join, so some series cover only
    part of the range."""
    start, churn, rows = 1790856000000, instances // 10, []
    for i in range(instances + churn):
        rng = random.Random(20261117 + i)
        first, last = (points // 2, points) if i >= instances else (0, points // 2 if i < churn else points)
        common = [("instance", f"node-{i:04d}:9100"), ("job", ("api", "worker", "db")[i % 3]),
                  ("region", ("east", "west", "central")[i // 3 % 3])]
        series = {}

        def put(name, value, *extra):
            series.setdefault((name, extra), []).append((stamp, float(value)))

        restart = rng.randrange(first + 1, last) if rng.random() < 0.3 else -1
        load, median, phase = rng.uniform(5, 60), rng.uniform(0.02, 0.4), rng.random() * 6.283
        requests, buckets, received = [0] * len(REQUESTS), [0] * len(LE), [0, 0]
        seconds = cpu = 0.0
        memory, load1, heat, routines = rng.uniform(1e8, 2e9), rng.uniform(0.1, 4), 20.0 + i % 10, rng.randrange(20, 400)
        started = start // 1000 + first * 15 - rng.randrange(1, 10**6)
        for j in range(first, last):
            stamp = start + j * 15000
            if j == restart:
                requests, buckets, received, seconds, cpu, started = [0] * len(REQUESTS), [0] * len(LE), [0, 0], 0.0, 0.0, stamp // 1000 - 7
            busy = load * (1 + 0.5 * math.sin(j / 38.2 + phase))
            new = 0
            for k, (code, method, share) in enumerate(REQUESTS):
                n = rng.randrange(int(busy * share / 50) + 2)
                requests[k] += n
                new += n
                put("http_requests_total", requests[k], ("code", code), ("method", method))
            # latencies are log-normal about a median that drifts; a bucket holds its share of the new requests
            now = median * (1 + 0.3 * math.sin(j / 19.1 + phase))
            for k, le in enumerate(LE):
                share = 1.0 if le == "+Inf" else 0.5 * (1 + math.erf(math.log(float(le) / now) / 1.2))
                buckets[k] += int(new * share)
                put("http_request_duration_seconds_bucket", buckets[k], ("le", le))
            seconds += new * now * rng.uniform(1.0, 1.3)
            put("http_request_duration_seconds_count", buckets[-1])
            put("http_request_duration_seconds_sum", round(seconds, 6))
            cpu += busy * rng.uniform(0.001, 0.003)
            put("process_cpu_seconds_total", round(cpu, 2))
            for k, device in enumerate(("eth0", "eth1")):
                received[k] += rng.randrange(int(busy * 900) + 1)
                put("node_network_receive_bytes_total", received[k], ("device", device))
            memory = max(1e7, memory + rng.uniform(-1, 1.05) * 4e6)
            load1 = 0.9 * load1 + 0.1 * busy / 15 + (rng.random() - 0.5) * 0.1
            heat = 0.985 * heat + 0.015 * (20 + i % 10) + (rng.random() - 0.5) * 0.4
            routines = max(8, routines + rng.randrange(-3, 4))
            put("process_resident_memory_bytes", int(memory) // 4096 * 4096)
            put("node_load1", round(max(0.0, load1), 2))
            put("sensor_temperature_celsius", round(heat, 3))
            put("go_goroutines", routines)
            put("up", 1)
            put("build_info", 1, ("version", f"1.{i % 4}.{i % 7}"))
            put("process_start_time_seconds", started)
        for (name, extra), samples in series.items():
            rows.append((sorted([("__name__", name), *common, *extra]), samples))
    return rows
