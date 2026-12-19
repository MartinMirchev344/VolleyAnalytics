import type { components } from "./schema";

/** Response and request shapes, generated from the API (see `npm run api-types`). */
export type Schemas = components["schemas"];

export class ApiError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

type Method = "GET" | "POST" | "PUT" | "PATCH" | "DELETE";

function describe(detail: unknown): string | null {
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    // FastAPI's validation errors: [{loc: [...], msg: "..."}]
    return detail.map((item) => (item as { msg?: string }).msg ?? String(item)).join("; ");
  }
  return null;
}

/** A JSON request to the API. Changes go as JSON, which other sites cannot send. */
export async function request<T>(path: string, method: Method = "GET", body?: unknown): Promise<T> {
  const headers: Record<string, string> = { Accept: "application/json" };
  if (body !== undefined) headers["Content-Type"] = "application/json";
  const response = await fetch(path, {
    method,
    headers,
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!response.ok) {
    let message = `${response.status} ${response.statusText}`.trim();
    try {
      message = describe(((await response.json()) as { detail?: unknown }).detail) ?? message;
    } catch {
      // Not JSON: keep the status line.
    }
    throw new ApiError(response.status, message);
  }
  return (await response.json()) as T;
}

const match = (id: string) => `/api/matches/${encodeURIComponent(id)}`;

export const api = {
  health: () => request<Schemas["Health"]>("/api/health"),
  matches: () => request<Schemas["MatchSummary"][]>("/api/matches"),
  match: (id: string) => request<Schemas["MatchDetail"]>(match(id)),
  boxScore: (id: string, reviewedOnly: boolean) =>
    request<Schemas["BoxScore"]>(`${match(id)}/boxscore?reviewed_only=${reviewedOnly}`),
  videoUrl: (id: string) => `${match(id)}/video`,
  rallies: (id: string) => request<Schemas["RallyList"]>(`${match(id)}/rallies`),
  decide: (id: string, rallyId: string, decision: string | null) =>
    request<Schemas["RallyList"]>(
      `${match(id)}/rallies/${encodeURIComponent(rallyId)}/decision`,
      "PUT",
      { decision } satisfies Schemas["Decision"],
    ),
  touches: (id: string) => request<Schemas["TouchList"]>(`${match(id)}/touches`),
  boxes: (id: string) => request<Record<string, Schemas["PlayerBoxes"]>>(`${match(id)}/touches/boxes`),
  assignJersey: (id: string, touchId: string, jersey: number | null) =>
    request<Schemas["TouchList"]>(`${match(id)}/touches/${encodeURIComponent(touchId)}/jersey`, "PUT", {
      jersey_number: jersey,
    } satisfies Schemas["JerseyChange"]),
  changeTouch: (id: string, touchId: string, change: Schemas["TouchChange"]) =>
    request<Schemas["TouchList"]>(`${match(id)}/touches/${encodeURIComponent(touchId)}`, "PATCH", change),
  removeTouch: (id: string, touchId: string) =>
    request<Schemas["TouchList"]>(`${match(id)}/touches/${encodeURIComponent(touchId)}`, "DELETE"),
  addTouch: (id: string, touch: Schemas["NewTouch"]) =>
    request<Schemas["TouchList"]>(`${match(id)}/touches`, "POST", touch),
  checkSet: (id: string, set: number, checked: boolean) =>
    request<Schemas["TouchList"]>(`${match(id)}/sets/${set}/checked`, "PUT", {
      checked,
    } satisfies Schemas["SetCheck"]),
  changeMatch: (id: string, change: Schemas["MatchChange"]) =>
    request<Schemas["MatchDetail"]>(match(id), "PATCH", change),
  renameTeam: (id: string, side: "home" | "away", name: string) =>
    request<Schemas["MatchDetail"]>(`${match(id)}/teams/${side}`, "PATCH", { name } satisfies Schemas["TeamChange"]),
  changePlayer: (id: string, jersey: number, change: Schemas["PlayerChange"]) =>
    request<Schemas["TouchList"]>(`${match(id)}/roster/${jersey}`, "PATCH", change),
};
