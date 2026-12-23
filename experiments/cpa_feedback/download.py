from pathlib import Path
import json, hashlib, subprocess, sys, concurrent.futures

d = json.load(open(sys.argv[1]))


def get(item):
    f = item["rfilename"]
    p = Path(sys.argv[2]) / f
    p.parent.mkdir(exist_ok=True, parents=True)

    def verified():
        if not p.exists():
            return False
        b = p.read_bytes()
        return (
            hashlib.sha256(b).hexdigest() == item["lfs"]["sha256"]
            if "lfs" in item
            else hashlib.sha1(f"blob {len(b)}\0".encode() + b).hexdigest()
            == item["blobId"]
        )

    if verified():
        return
    for rev in [d["sha"], "main"]:
        r = subprocess.run(
            [
                "curl",
                "-fsSL",
                "--connect-timeout",
                "6",
                "--max-time",
                "50",
                "-o",
                str(p),
                f'https://{sys.argv[3]}/{d["id"]}/resolve/{rev}/{f}',
            ]
        )
        if not r.returncode and verified():
            print("OK", f, flush=True)
            return
    raise RuntimeError(f)


with concurrent.futures.ThreadPoolExecutor(10) as ex:
    list(
        ex.map(
            get,
            sorted(
                [
                    i
                    for i in d["siblings"]
                    if ("/pusht/" in i["rfilename"] and "single_task" in i["rfilename"])
                    or i["rfilename"].startswith("INTACT/")
                    or (
                        d["id"] == "quentinll/lewm-pusht"
                        and i["rfilename"] in ["config.json", "weights.pt"]
                    )
                ],
                key=lambda i: ("3072" not in i["rfilename"], i["rfilename"]),
            ),
        )
    )
