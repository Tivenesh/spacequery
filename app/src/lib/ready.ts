"use client";
import { useEffect } from "react";
import { report } from "./load-progress";

/** Pages that have nothing heavy to wait for tell the preloader they are ready. */
export function useReady() {
  useEffect(() => { report("regions"); report("splat"); }, []);
}
