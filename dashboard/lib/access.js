// Cloudflare Access JWT verification for the dashboard's Pages Functions.
//
// Defence in depth: Cloudflare Access in front of the whole Pages project is
// the primary gate. Every data endpoint ALSO verifies the signed assertion
// Access adds to each request (header Cf-Access-Jwt-Assertion), so a
// misconfigured / missing Access application still cannot leak data:
//
//   * RS256 signature against the team's public keys
//     (https://<team>.cloudflareaccess.com/cdn-cgi/access/certs, cached 1 h,
//     refetched once on an unknown key id = key rotation)
//   * iss == https://<team>.cloudflareaccess.com
//   * aud contains one of the allowed Application Audience (AUD) tags
//   * exp in the future, nbf / iat not in the future (60 s clock skew)
//
// Configuration (dashboard/wrangler.toml [vars]; legacy fallback names
// ACCESS_TEAM_DOMAIN / ACCESS_AUD as Pages dashboard secrets):
//   ACCESS_TEAM         "<team>" or "<team>.cloudflareaccess.com" (https:// optional)
//   ACCESS_AUDIENCES    AUD tag; several comma-separated tags are allowed (e.g.
//                       one Access app for <project>.pages.dev and one for the
//                       preview deployments *.<project>.pages.dev)
// Missing / invalid configuration fails CLOSED (401).
//
// No dependencies, no build step: WebCrypto only (Workers runtime, Node >= 20).

const CERTS_TTL_MS = 60 * 60 * 1000;
const SKEW_S = 60;
const TEAM_RE = /^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$/;

const certCache = new Map(); // certs URL -> { at, keys }

export function normalizeTeamDomain(raw) {
  if (typeof raw !== "string") return null;
  let s = raw.trim().toLowerCase();
  s = s.replace(/^https:\/\//, "").replace(/\/+$/, "");
  if (s.endsWith(".cloudflareaccess.com")) s = s.slice(0, -".cloudflareaccess.com".length);
  // only a bare team label: the keys URL can never point anywhere else
  if (!TEAM_RE.test(s)) return null;
  return `https://${s}.cloudflareaccess.com`;
}

export function parseAudiences(raw) {
  if (typeof raw !== "string") return [];
  return raw
    .split(",")
    .map((s) => s.trim())
    .filter((s) => /^[A-Za-z0-9_-]{8,128}$/.test(s));
}

function b64urlToBytes(s) {
  if (typeof s !== "string" || !/^[A-Za-z0-9_-]*$/.test(s)) throw new Error("b64");
  const pad = s.length % 4 === 2 ? "==" : s.length % 4 === 3 ? "=" : s.length % 4 === 0 ? "" : null;
  if (pad === null) throw new Error("b64");
  const bin = atob(s.replace(/-/g, "+").replace(/_/g, "/") + pad);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

function decodeJson(part) {
  const v = JSON.parse(new TextDecoder().decode(b64urlToBytes(part)));
  if (!v || typeof v !== "object" || Array.isArray(v)) throw new Error("json");
  return v;
}

async function fetchKeys(teamUrl, fetchImpl, force) {
  const url = `${teamUrl}/cdn-cgi/access/certs`;
  const hit = certCache.get(url);
  if (!force && hit && Date.now() - hit.at < CERTS_TTL_MS) return hit.keys;
  const resp = await fetchImpl(url, { headers: { accept: "application/json" } });
  if (!resp.ok) throw new Error("certs http");
  const body = await resp.json();
  const keys = Array.isArray(body && body.keys) ? body.keys : [];
  certCache.set(url, { at: Date.now(), keys });
  return keys;
}

export function _clearCertCache() {
  certCache.clear();
}

/**
 * Verify an Access JWT. Returns { ok: true, payload } or { ok: false, reason }.
 * Never throws.
 */
export async function verifyAccessJwt(token, opts) {
  const { teamDomain, audiences, fetchImpl = fetch, nowMs = Date.now() } = opts || {};
  try {
    const team = normalizeTeamDomain(teamDomain);
    const auds = Array.isArray(audiences) ? audiences : parseAudiences(audiences);
    if (!team || auds.length === 0) return { ok: false, reason: "config" };
    if (typeof token !== "string" || token.length > 16384) return { ok: false, reason: "missing" };
    const parts = token.split(".");
    if (parts.length !== 3) return { ok: false, reason: "format" };
    const [h, p, sig] = parts;
    const header = decodeJson(h);
    if (header.alg !== "RS256") return { ok: false, reason: "alg" };
    if (typeof header.kid !== "string" || !header.kid) return { ok: false, reason: "kid" };

    let keys = await fetchKeys(team, fetchImpl, false);
    let jwk = keys.find((k) => k && k.kid === header.kid);
    if (!jwk) {
      keys = await fetchKeys(team, fetchImpl, true); // key rotation
      jwk = keys.find((k) => k && k.kid === header.kid);
    }
    if (!jwk || jwk.kty !== "RSA") return { ok: false, reason: "unknown_key" };
    const key = await crypto.subtle.importKey(
      "jwk",
      { kty: "RSA", n: jwk.n, e: jwk.e, alg: "RS256", ext: true },
      { name: "RSASSA-PKCS1-v1_5", hash: "SHA-256" },
      false,
      ["verify"],
    );
    const valid = await crypto.subtle.verify(
      "RSASSA-PKCS1-v1_5",
      key,
      b64urlToBytes(sig),
      new TextEncoder().encode(`${h}.${p}`),
    );
    if (!valid) return { ok: false, reason: "signature" };

    const payload = decodeJson(p);
    const now = Math.floor(nowMs / 1000);
    if (payload.iss !== team) return { ok: false, reason: "iss" };
    const tokenAud = Array.isArray(payload.aud) ? payload.aud : [payload.aud];
    if (!tokenAud.some((a) => typeof a === "string" && auds.includes(a))) {
      return { ok: false, reason: "aud" };
    }
    if (typeof payload.exp !== "number" || payload.exp <= now) return { ok: false, reason: "exp" };
    if (typeof payload.nbf === "number" && payload.nbf > now + SKEW_S) return { ok: false, reason: "nbf" };
    if (typeof payload.iat === "number" && payload.iat > now + SKEW_S) return { ok: false, reason: "iat" };
    return { ok: true, payload };
  } catch (_e) {
    return { ok: false, reason: "invalid" };
  }
}

export const SECURITY_HEADERS = {
  "Cache-Control": "no-store, private",
  "X-Content-Type-Options": "nosniff",
  "Referrer-Policy": "no-referrer",
  "X-Robots-Tag": "noindex, nofollow",
};

export function jsonResponse(status, body) {
  return new Response(typeof body === "string" ? body : JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json; charset=utf-8", ...SECURITY_HEADERS },
  });
}

/**
 * null when the request carries a valid Access assertion, else a 401 response.
 * The response carries only a short reason code (config / missing / aud / iss /
 * signature / exp ...) for setup debugging: it reveals no data, and reaching
 * this function at all already requires passing Cloudflare Access.
 */
export async function requireAccess(request, env, opts = {}) {
  const token = request.headers.get("Cf-Access-Jwt-Assertion");
  const res = await verifyAccessJwt(token, {
    // wrangler.toml [vars] names first; the older dashboard-secret names are
    // only a fallback (a binding name cannot be both a var and a secret)
    teamDomain: env && (env.ACCESS_TEAM || env.ACCESS_TEAM_DOMAIN),
    audiences: env && (env.ACCESS_AUDIENCES || env.ACCESS_AUD),
    ...opts,
  });
  if (res.ok) return null;
  return jsonResponse(401, { error: "unauthorized", reason: res.reason });
}
