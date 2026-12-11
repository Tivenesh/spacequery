/** Static demo build (NEXT_PUBLIC_DEMO=1): no API, no GPU, no LLM at runtime. Everything below reads files under /demo/. */
export const DEMO = process.env.NEXT_PUBLIC_DEMO === "1";
