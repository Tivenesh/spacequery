import Client from "./client";

// Static export (demo build) needs the ids up front; the live app resolves any id on demand.
export function generateStaticParams() {
  return process.env.NEXT_PUBLIC_DEMO === "1" ? [{ id: "teatime" }, { id: "figurines" }] : [];
}
export default function Page() { return <Client />; }
