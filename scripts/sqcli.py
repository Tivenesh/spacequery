"""Tiny CLI over the API (dev helper).  python scripts/sqcli.py upload FILE... | scenes | search SCENE "text" | job JOB | events JOB"""
import json, sys
import httpx

API = "http://127.0.0.1:8100"


def main(a):
    c = httpx.Client(base_url=API, timeout=120)
    cmd = a[0]
    if cmd == "upload":
        files = [("files", (p.split("/")[-1], open(p, "rb"))) for p in a[1:]]
        r = c.post("/scenes", files=files, data={"name": "cli upload"})
        print(r.status_code, r.text)
    elif cmd == "scenes":
        print(json.dumps(c.get("/scenes").json(), indent=1))
    elif cmd == "search":
        r = c.post(f"/scenes/{a[1]}/search", json={"query": a[2], "top_k": int(a[3]) if len(a) > 3 else 5, "threshold": 0.0}).json()
        print("took_ms", r.get("took_ms"), r.get("detail", ""))
        for x in r.get("results", []):
            print(x["obj_id"], x["relevancy"], x["cosine"], x["n_gaussians"], x["crops"][:1])
    elif cmd == "job":
        print(json.dumps(c.get(f"/jobs/{a[1]}").json(), indent=1, default=str))
    elif cmd == "events":
        with c.stream("GET", f"/jobs/{a[1]}/events") as r:
            for line in r.iter_lines():
                if line.startswith(("event:", "data:")):
                    print(line[:160])
    elif cmd == "ops":
        print(json.dumps(c.get("/ops/summary").json(), indent=1, default=str)[:4000])


main(sys.argv[1:])
