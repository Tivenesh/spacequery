import Link from "@/components/AppLink";
import type { ButtonHTMLAttributes, ReactNode } from "react";

const inner = (children: ReactNode) => (
  <>
    <span className="tq-btn__shape" aria-hidden="true"><span className="tq-btn__slab" /></span>
    <span>{children}</span>
  </>
);

type Common = { variant?: "primary" | "outline" | "ghost"; size?: "sm"; children: ReactNode };

export function Btn({ variant = "primary", size, children, ...rest }: Common & ButtonHTMLAttributes<HTMLButtonElement>) {
  return <button type="button" className="tq-btn" data-variant={variant} data-size={size} {...rest}>{inner(children)}</button>;
}

export function LinkBtn({ href, variant = "primary", size, children }: Common & { href: string }) {
  return <Link href={href} className="tq-btn" data-variant={variant} data-size={size}>{inner(children)}</Link>;
}
