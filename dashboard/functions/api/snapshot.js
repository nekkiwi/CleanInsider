// GET /api/snapshot[?variant=A] -> the latest daemon snapshot from Workers KV
// (key "snapshot:<variant>", written by src/live/dashboard.py).
//
// Verifies the Cloudflare Access JWT itself (lib/access.js) even though Access
// already guards the whole site: if Access is ever misconfigured, the data
// endpoint still answers 401. Responses are never cached.
//
// X-Server-Time: Cloudflare's clock (ms since epoch) when the response is sent.
// The page uses it instead of the visitor's computer clock for "x min ago",
// staleness and "market open now" (public/app.js, nowMs()).

import { jsonResponse, requireAccess, SECURITY_HEADERS } from "../../lib/access.js";

export async function onRequestGet(context) {
  const { request, env } = context;
  const denied = await requireAccess(request, env);
  if (denied) return denied;

  const variant = (new URL(request.url).searchParams.get("variant") || "A").toUpperCase();
  if (!/^[A-Z]$/.test(variant)) return jsonResponse(400, { error: "bad variant" });
  if (!env.SNAPSHOTS) return jsonResponse(500, { error: "KV binding SNAPSHOTS missing" });

  const body = await env.SNAPSHOTS.get(`snapshot:${variant}`);
  if (body === null) return jsonResponse(404, { error: "no snapshot yet" });
  return new Response(body, {
    status: 200,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "X-Server-Time": String(Date.now()),
      ...SECURITY_HEADERS,
    },
  });
}
