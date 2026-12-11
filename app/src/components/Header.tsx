"use client";
// Header ported from tesseracqlabs.com (see tesseracq3d/site/src/components/Header.tsx): fixed bar, TL mark + wordmark,
// ghost nav buttons, scrim over the scene. Simplified to route links; solid bar after 80 px of scroll.
import Link from "@/components/AppLink";
import { usePathname } from "next/navigation";
import { useEffect, useRef } from "react";
import { LogoMark } from "./LogoMark";

const NAV = [
  { href: "/", label: "Scenes" },
  { href: "/ops", label: "Ops" },
];

export default function Header() {
  const ref = useRef<HTMLElement>(null);
  const path = usePathname();
  useEffect(() => {
    const h = ref.current;
    if (!h) return;
    const update = () => h.setAttribute("data-solid", String(scrollY > 80));
    update();
    addEventListener("scroll", update, { passive: true });
    return () => removeEventListener("scroll", update);
  }, []);
  return (
    <header ref={ref} className="tq-header" data-solid="false" data-hidden="false">
      <div className="tq-bar">
        <Link href="/" className="tq-brand" aria-label="SpaceQuery home">
          <LogoMark className="tq-brand-mark" />
          <span className="tq-brand-word">Tesseracq Labs</span>
          <span className="tq-brand-product t-meta" aria-hidden="true">SpaceQuery</span>
        </Link>
        <nav aria-label="Pages" className="tq-tools">
          {NAV.map((n) => (
            <Link key={n.href} href={n.href} className="tq-btn" data-variant="ghost" aria-current={path === n.href ? "page" : undefined}>
              <span className="tq-btn__shape" aria-hidden="true"><span className="tq-btn__slab" /></span>
              <span style={path === n.href ? { color: "var(--c-accent)" } : undefined}>{n.label}</span>
            </Link>
          ))}
        </nav>
      </div>
    </header>
  );
}
