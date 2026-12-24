"""Separate exploratory tests without a direct action path. Never included in selection."""

from .report import *

rows = []
for a in ["cpa", "mse"]:

    def get(k):
        return stack("endpoint/runs/{}_" + a + ".npz", k)

    s = get("paireds")[:, 512:]
    r = test(s.reshape(Q.shape), Q)
    r["shifted"] = val(own(Q.reshape(3, -1, 16)), own(s).argmax(-1)).mean(1)
    r["native"] = val(truth[:, 300:], get("reals")[:, 300:].argmax(-1)).mean(1)
    rows += per(r, a)
write("endpoint", rows)
