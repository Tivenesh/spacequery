import type { NextConfig } from "next";

// DEMO=1 (NEXT_PUBLIC_DEMO=1): static export to out/ (no server, no API).
const demo = process.env.NEXT_PUBLIC_DEMO === "1";

const nextConfig: NextConfig = {
  images: { unoptimized: true },
  ...(demo ? { output: "export", trailingSlash: true } : {}),
  turbopack: {
    root: import.meta.dirname,
    rules: { "*.css": { loaders: ["@tailwindcss/turbopack"], as: "*.css" } },
  },
};

export default nextConfig;
