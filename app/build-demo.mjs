// Static demo build: `npm run build:demo` -> out/ (deploy anywhere that serves files; ~25 MB incl. two precomputed scenes).
import { spawnSync } from "node:child_process";
const r = spawnSync("npx", ["next", "build"], { stdio: "inherit", shell: true, env: { ...process.env, NEXT_PUBLIC_DEMO: "1" } });
process.exit(r.status ?? 1);
