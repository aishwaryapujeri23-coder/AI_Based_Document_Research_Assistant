import { useSyncExternalStore } from "react";

export type Route = "dashboard" | "documents" | "chat";
export const ROUTES: { route: Route; label: string }[] = [
  { route: "chat", label: "Ask" },
  { route: "documents", label: "Documents" },
  { route: "dashboard", label: "Dashboard" },
];

function subscribe(callback: () => void): () => void {
  window.addEventListener("hashchange", callback);
  return () => window.removeEventListener("hashchange", callback);
}

export function parseRoute(hash: string): Route {
  const name = hash.replace(/^#\/?/, "");
  return name === "documents" || name === "dashboard" || name === "chat" ? name : "chat";
}

export function useHashRoute(): Route {
  return parseRoute(useSyncExternalStore(subscribe, () => window.location.hash, () => ""));
}
