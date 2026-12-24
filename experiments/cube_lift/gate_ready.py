"""Check whether the registered development rule can be resolved."""

from .analyze import coverage_labels, read_routing
from .design import ROOT
from experiments.pusht.design import read


def main():
    cases = {r["id"]: r for r in read(ROOT / "design.json")["cases"]}
    routing, info = read_routing(ROOT, "val", cases)
    _, tally = coverage_labels(ROOT, "val", cases, routing)
    print("Coverage labels", tally["measured"], "of", tally["possible"],
          "whole-development gain range", tally["minimum_gain"], tally["maximum_gain"], flush=True)
    decision_ready = info["lower_routed"] > 0 or tally["minimum_gain"] >= .10 or tally["maximum_gain"] < .10
    return 0 if decision_ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
