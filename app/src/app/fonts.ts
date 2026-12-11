import { Archivo, Geist, Geist_Mono } from "next/font/google"

// The three public-site families (DESIGN.md §3 Type). Latin, variable, swap.
// Archivo is always drawn at font-stretch 118 %, which next/font's automatic
// fallback (sized for normal width) does not match: headings rewrapped on swap
// (measured CLS 0.024–0.145 on /lab/ui). The width-matched fallbacks are the
// "Archivo * Fallback" @font-face rules in app/globals.css.
export const archivo = Archivo({
  subsets: ["latin"],
  axes: ["wdth"],
  variable: "--font-archivo",
  display: "swap",
  adjustFontFallback: false,
  fallback: ["Archivo Arial Fallback", "Archivo Roboto Fallback", "Arial", "sans-serif"],
})

export const geist = Geist({
  subsets: ["latin"],
  variable: "--font-geist",
  display: "swap",
})

export const geistMono = Geist_Mono({
  subsets: ["latin"],
  variable: "--font-geist-mono",
  display: "swap",
})

/** Put on the element that carries `.tq-root` (or an ancestor). */
export const fontVars = [archivo.variable, geist.variable, geistMono.variable].join(" ")
