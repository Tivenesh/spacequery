import type { Metadata, Viewport } from "next";
import { fontVars } from "./fonts";
import Preloader from "@/components/Preloader";
import Header from "@/components/Header";
import "./globals.css";

export const metadata: Metadata = {
  title: "SpaceQuery by Tesseracq Labs: upload a scan, search it in words",
  description: "Upload a video of a room, get an indexed 3D Gaussian splat, then search objects in it with plain language.",
};
export const viewport: Viewport = { themeColor: "#0b0b0a", colorScheme: "dark" };

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={fontVars}>
      <body className="tq-root">
        <Preloader />
        <Header />
        {children}
      </body>
    </html>
  );
}
