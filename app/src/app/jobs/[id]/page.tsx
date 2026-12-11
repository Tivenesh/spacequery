import Client from "./client";

export function generateStaticParams() {
  return process.env.NEXT_PUBLIC_DEMO === "1" ? [{ id: "none" }] : [];   // the demo has no jobs; the route only has to exist for the export
}
export default function Page() { return <Client />; }
