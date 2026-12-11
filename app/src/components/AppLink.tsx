import NextLink from "next/link";
import type { ComponentProps } from "react";
import { DEMO } from "@/lib/demo";

/** next/link in the live app. In the static demo, a plain <a>: Next 16's exported per-segment RSC files do not
 *  match the names its client router fetches, so client-side navigation renders a blank page on a static host. */
export default function Link({ href, prefetch: _p, ...rest }: ComponentProps<typeof NextLink>) {
  if (DEMO) {
    const h = typeof href === "string" ? href : href.pathname ?? "/";
    return <a href={h === "/" || h.endsWith("/") ? h : `${h}/`} {...rest} />;
  }
  return <NextLink href={href} {...rest} />;
}
