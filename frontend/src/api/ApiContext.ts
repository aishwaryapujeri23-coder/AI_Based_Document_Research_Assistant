import { createContext, useContext } from "react";
import { api, type ApiClient } from "./client";

/** Components get the API through context, so tests can inject a fake client without module mocking. */
export const ApiContext = createContext<ApiClient>(api);
export const useApi = (): ApiClient => useContext(ApiContext);
