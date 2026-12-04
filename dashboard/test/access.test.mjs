// node --test dashboard/test/   (Node >= 20; no dependencies)
import assert from "node:assert/strict";
import { beforeEach, test } from "node:test";

import {
  _clearCertCache,
  normalizeTeamDomain,
  parseAudiences,
  requireAccess,
  verifyAccessJwt,
} from "../lib/access.js";
import { onRequestGet } from "../functions/api/snapshot.js";

const TEAM = "https://demo-team.cloudflareaccess.com";
const AUD = "aud0000000000000000000000000000000000000000000000000000000000001";
const NOW = 1_800_000_000_000;

const enc = (o) => Buffer.from(JSON.stringify(o)).toString("base64url");

async function keypair(kid) {
  const kp = await crypto.subtle.generateKey(
    { name: "RSASSA-PKCS1-v1_5", modulusLength: 2048, publicExponent: new Uint8Array([1, 0, 1]), hash: "SHA-256" },
    true,
    ["sign", "verify"],
  );
  const jwk = await crypto.subtle.exportKey("jwk", kp.publicKey);
  return { kp, jwk: { kid, kty: "RSA", alg: "RS256", use: "sig", n: jwk.n, e: jwk.e } };
}

async function sign(kp, header, payload) {
  const h = enc(header);
  const p = enc(payload);
  const sig = await crypto.subtle.sign("RSASSA-PKCS1-v1_5", kp.privateKey, new TextEncoder().encode(`${h}.${p}`));
  return `${h}.${p}.${Buffer.from(sig).toString("base64url")}`;
}

const goodClaims = (over = {}) => ({
  iss: TEAM,
  aud: [AUD],
  email: "someone@example.invalid",
  sub: "u1",
  iat: NOW / 1000 - 10,
  nbf: NOW / 1000 - 10,
  exp: NOW / 1000 + 3600,
  ...over,
});

let K1;
let calls;
const fetchImpl = (keys) => async (url) => {
  calls.push(url);
  return { ok: true, json: async () => ({ keys }) };
};

beforeEach(async () => {
  _clearCertCache();
  calls = [];
  K1 = K1 || (await keypair("k1"));
});

const opts = (keys, over = {}) => ({ teamDomain: "demo-team", audiences: AUD, fetchImpl: fetchImpl(keys), nowMs: NOW, ...over });

test("valid token passes and keys come from the team certs URL", async () => {
  const tok = await sign(K1.kp, { alg: "RS256", kid: "k1" }, goodClaims());
  const r = await verifyAccessJwt(tok, opts([K1.jwk]));
  assert.equal(r.ok, true);
  assert.deepEqual(calls, [`${TEAM}/cdn-cgi/access/certs`]);
});

test("rejects wrong aud, iss, expired, future nbf", async () => {
  for (const [claims, reason] of [
    [goodClaims({ aud: ["other-aud-000000000"] }), "aud"],
    [goodClaims({ iss: "https://evil.cloudflareaccess.com" }), "iss"],
    [goodClaims({ exp: NOW / 1000 - 1 }), "exp"],
    [goodClaims({ exp: undefined }), "exp"],
    [goodClaims({ nbf: NOW / 1000 + 600 }), "nbf"],
  ]) {
    const tok = await sign(K1.kp, { alg: "RS256", kid: "k1" }, claims);
    const r = await verifyAccessJwt(tok, opts([K1.jwk]));
    assert.deepEqual(r, { ok: false, reason });
  }
});

test("rejects tampered payload, foreign key, alg none/HS256, unknown kid", async () => {
  const tok = await sign(K1.kp, { alg: "RS256", kid: "k1" }, goodClaims());
  const [h, , s] = tok.split(".");
  const forged = `${h}.${enc(goodClaims({ email: "attacker@example.invalid" }))}.${s}`;
  assert.equal((await verifyAccessJwt(forged, opts([K1.jwk]))).reason, "signature");

  const K2 = await keypair("k1"); // same kid, different key
  const other = await sign(K2.kp, { alg: "RS256", kid: "k1" }, goodClaims());
  assert.equal((await verifyAccessJwt(other, opts([K1.jwk]))).reason, "signature");

  const none = `${enc({ alg: "none", kid: "k1" })}.${enc(goodClaims())}.`;
  assert.equal((await verifyAccessJwt(none, opts([K1.jwk]))).reason, "alg");
  const hs = `${enc({ alg: "HS256", kid: "k1" })}.${enc(goodClaims())}.abc`;
  assert.equal((await verifyAccessJwt(hs, opts([K1.jwk]))).reason, "alg");

  const unk = await sign(K1.kp, { alg: "RS256", kid: "nope" }, goodClaims());
  assert.equal((await verifyAccessJwt(unk, opts([K1.jwk]))).reason, "unknown_key");
  assert.equal(calls.length, 2); // refetched once for rotation
});

test("missing token / config fails closed; garbage never throws", async () => {
  assert.equal((await verifyAccessJwt(null, opts([K1.jwk]))).reason, "missing");
  const tok = await sign(K1.kp, { alg: "RS256", kid: "k1" }, goodClaims());
  assert.equal((await verifyAccessJwt(tok, opts([K1.jwk], { audiences: "" }))).reason, "config");
  assert.equal((await verifyAccessJwt(tok, opts([K1.jwk], { teamDomain: "evil.com/x" }))).reason, "config");
  for (const junk of ["a.b.c", "....", "x", "a.b", "%%%.%%%.%%%"]) {
    assert.equal((await verifyAccessJwt(junk, opts([K1.jwk]))).ok, false);
  }
});

test("team domain and audience parsing", () => {
  assert.equal(normalizeTeamDomain("Demo-Team"), TEAM);
  assert.equal(normalizeTeamDomain("demo-team.cloudflareaccess.com"), TEAM);
  assert.equal(normalizeTeamDomain("https://demo-team.cloudflareaccess.com/"), TEAM);
  assert.equal(normalizeTeamDomain("evil.example.com"), null);
  assert.equal(normalizeTeamDomain("a.cloudflareaccess.com.evil.com"), null);
  assert.deepEqual(parseAudiences(` ${AUD}, ,short, ${AUD.replace("1", "2")}`), [AUD, AUD.replace("1", "2")]);
});

function kv(store) {
  return { get: async (k) => (k in store ? store[k] : null) };
}

test("snapshot endpoint: 401 without valid JWT, 200 + no-store with it, 404 when empty", async () => {
  globalThis.fetch = fetchImpl([K1.jwk]);
  const env = { ACCESS_TEAM_DOMAIN: "demo-team", ACCESS_AUD: AUD, SNAPSHOTS: kv({ "snapshot:A": '{"schema_version":1}' }) };
  const anon = await onRequestGet({ request: new Request("https://x.pages.dev/api/snapshot"), env });
  assert.equal(anon.status, 401);
  assert.equal(anon.headers.get("cache-control"), "no-store, private");
  assert.doesNotMatch(await anon.text(), /schema_version/);

  // real wall-clock token for the endpoint (it uses Date.now())
  const now = Date.now() / 1000;
  const tok = await sign(K1.kp, { alg: "RS256", kid: "k1" }, goodClaims({ iat: now, nbf: now, exp: now + 600 }));
  const req = (path) => new Request(`https://x.pages.dev${path}`, { headers: { "Cf-Access-Jwt-Assertion": tok } });
  const ok = await onRequestGet({ request: req("/api/snapshot"), env });
  assert.equal(ok.status, 200);
  assert.equal(ok.headers.get("cache-control"), "no-store, private");
  assert.equal(await ok.text(), '{"schema_version":1}');
  assert.equal((await onRequestGet({ request: req("/api/snapshot?variant=B"), env })).status, 404);
  assert.equal((await onRequestGet({ request: req("/api/snapshot?variant=../x"), env })).status, 400);
  assert.equal((await requireAccess(req("/"), { ...env, ACCESS_AUD: undefined }))?.status, 401);
});
