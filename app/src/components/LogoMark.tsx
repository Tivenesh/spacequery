// The Tesseracq mark (ported from tesseracqlabs.com components/site/shell/logo-mark.tsx):
// two parallelograms slanted 12 degrees. The viewBox is cropped to the mark's own box.
export const MARK_T = "M10 10 H90 V30 H62 L58 52 H32 L36 30 H10 Z";
export const MARK_L = "M28 58 H54 L50 80 H90 V100 H20 Z";
export const MARK_SKEW = "translate(50 50) skewX(-12) translate(-50 -50)";
export const MARK_VIEWBOX = "9.37 10 89.13 90";
export const MARK_AR = 89.13 / 90;

export function LogoMark({ className }: { className?: string }) {
  return (
    <svg className={`tq-mark ${className ?? ""}`} viewBox={MARK_VIEWBOX} aria-hidden="true" focusable="false">
      <g transform={MARK_SKEW}>
        <path className="tq-mark-t" d={MARK_T} />
        <path className="tq-mark-l" d={MARK_L} />
      </g>
    </svg>
  );
}
