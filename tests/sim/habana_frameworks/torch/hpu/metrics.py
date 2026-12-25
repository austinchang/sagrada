class _Metric:
    def __init__(self):
        self.count = 0

    def stats(self):
        return [("TotalNumber", self.count), ("TotalTime", 0), ("AvgTime", 0)]


_metrics = {"graph_compilation": _Metric()}


def metric_global(name):
    return _metrics[name]
