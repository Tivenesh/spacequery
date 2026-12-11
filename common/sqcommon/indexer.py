"""objects.json (phase-1 export) -> rows in `objects` with a pgvector embedding. Idempotent: replaces the scene's rows."""
import base64, json
from pathlib import Path
import numpy as np
from .db import vec


def read_objects(objects_json: Path):
    d = json.loads(Path(objects_json).read_text())
    out = []
    for o in d["objects"]:
        e = np.frombuffer(base64.b64decode(o["embedding_b64"]), np.float16).astype(np.float32)
        e = e / max(float(np.linalg.norm(e)), 1e-9)
        out.append((o, e))
    return d, out


def index_scene(conn, scene_id, scene_dir: Path) -> int:
    d, objs = read_objects(Path(scene_dir) / "objects.json")
    with conn.transaction():
        conn.execute("DELETE FROM objects WHERE scene_id = %s", (scene_id,))
        with conn.cursor() as cur:
            cur.executemany(
                """INSERT INTO objects (scene_id, obj_id, n_gaussians, n_views, box_min, box_max, center, embedding, crops)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s::vector,%s)""",
                [(scene_id, o["id"], o["n_gaussians"], o.get("n_views", 0), o["box_min"], o["box_max"], o["center"], vec(e),
                  [Path(c).name for c in o.get("crops", []) if (Path(scene_dir) / c).exists()]) for o, e in objs])
        conn.execute("UPDATE scenes SET n_objects = %s, splat_file = %s WHERE id = %s", (len(objs), "splat_web.ply" if (Path(scene_dir) / "splat_web.ply").exists() else d.get("splat", "splat.ply"), scene_id))
    return len(objs)
