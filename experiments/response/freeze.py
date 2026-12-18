"""Plan precision and fix randomized whole-policy weights using development only."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import norm

p = Path("docs/mh_peira/conditional/response")
cal, pilot = [pd.read_csv(p / "evidence" / (k+"_scarce.csv")) for k in ("cal", "pilot")]
controls = "H1 KeepH KeepC RH Hist All Perm HeadH HeadC".split()
sd = {}
for k in ("obj", "regret"):
    y = cal.pivot(index="seed",columns="method",values=k)
    sd[k] = y[controls].sub(y.RC,axis=0).std().max()
required = int(np.ceil((norm.ppf(1-.025/18)+norm.ppf(.80))**2*max(sd["obj"]/.1,sd["regret"]/.02)**2))
arms = cal.groupby("method").arm.mean().to_dict()
arms.update(pilot.groupby("method").arm.mean()[["Light03","Light06"]].to_dict())
mix = {}
for a in ["RC",*controls]:
    b = "H1" if arms[a]<.97 else "Light03"
    w = (.97-arms[b])/(arms[a]-arms[b])
    assert 0<=w<=1
    mix[a]={a:w,b:1-w}
mix["capacity"]={"H1":(.97-arms["Light06"])/(arms["H1"]-arms["Light06"])}
mix["capacity"]["Light06"]=1-mix["capacity"]["H1"]
policy = dict(eta=.15,sd=sd,required=required,n=max(128,min(256,required)),matched=mix,controls=controls)
(p/"policy.json").write_text(json.dumps(policy,indent=2)+"\n")
print(sd, required, policy["n"])
