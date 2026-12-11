// Real load progress for the preloader: weighted stages that the page reports as they actually finish.
// Nothing here is a timer. The preloader only smooths the number and decides when the door opens.
export type Stage = "hydrate" | "fonts" | "regions" | "splat";
export const STAGES: { id: Stage; weight: number }[] = [
  { id: "hydrate", weight: 0.08 },
  { id: "fonts", weight: 0.07 },
  { id: "regions", weight: 0.15 },
  { id: "splat", weight: 0.7 },
];
/** mono labels, in the order the first unfinished stage shows them */
export const LABELS = ["Starting up", "Connecting", "Loading", "Ready"] as const;

const parts: Record<Stage, number> = { hydrate: 0, fonts: 0, regions: 0, splat: 0 };
export function report(stage: Stage, frac = 1) {
  const v = Math.min(1, Math.max(parts[stage], frac)); // never goes backwards
  if (v === parts[stage]) return;
  parts[stage] = v;
}
export function progress(): { value: number; label: number } {
  let value = 0;
  for (const s of STAGES) value += s.weight * parts[s.id];
  const label = parts.hydrate < 1 || parts.fonts < 1 ? 0 : parts.regions < 1 ? 1 : parts.splat < 1 ? 2 : 3;
  return { value, label };
}

// The door: opens when the preloader has finished. The hero reveal and the camera intro wait for it.
let open = false;
const waiters: (() => void)[] = [];
export function openDoor() {
  if (open) return;
  open = true;
  waiters.splice(0).forEach((f) => f());
  document.documentElement.dataset.door = "open";
}
export function whenDoorOpen(): Promise<void> {
  return open ? Promise.resolve() : new Promise((r) => waiters.push(r));
}
