import { useCallback, useEffect, useState } from "react";
import { ApiError } from "../api/client";

export interface Resource<T> {
  status: "loading" | "ready" | "error";
  data: T | undefined; // kept while reloading so the UI does not flash empty
  error: ApiError | null;
  reload: () => void;
}

/** Loads data when mounted and on reload(). `fetcher` must be referentially stable (module-level or useCallback). */
export function useResource<T>(fetcher: (signal: AbortSignal) => Promise<T>): Resource<T> {
  const [state, setState] = useState<Pick<Resource<T>, "status" | "data" | "error">>({ status: "loading", data: undefined, error: null });
  const [nonce, setNonce] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    fetcher(controller.signal).then(
      (data) => setState({ status: "ready", data, error: null }),
      (error: unknown) => {
        if (controller.signal.aborted) return;
        setState((previous) => ({ status: "error", data: previous.data, error: error instanceof ApiError ? error : new ApiError(0, "unknown", "Something went wrong.") }));
      },
    );
    return () => controller.abort();
  }, [fetcher, nonce]);

  const reload = useCallback(() => {
    setState((previous) => ({ ...previous, status: "loading" }));
    setNonce((n) => n + 1);
  }, []);

  return { ...state, reload };
}
