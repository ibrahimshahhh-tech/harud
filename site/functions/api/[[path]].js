// harud.tech API: forwards speech and chat to the online Harud brain (Kaggle). The brain's address and key live in KV,
// written by the Mac's brain watcher; visitors never see the key. Light per-visitor limits protect the free brain.
const LIMITS = { say: [12, 600], chat: [20, 600] };            // requests per window (seconds), per visitor IP
const VOICE_RE = /^Kashmiri \((?:(Male|Female)( \d{1,2})?|Singer|HF Studio|Valley HF)\)$/;
const EMOTIONS = new Set(["", "happy", "sad", "anger", "fear", "surprise", "disgust", "singing"]);
const RESTING = "Harud is resting right now. Please try again in a few minutes.";
const j = (code, obj) => new Response(JSON.stringify(obj), { status: code, headers: { "Content-Type": "application/json; charset=utf-8", "Cache-Control": "no-store" } });

async function overLimit(request, kind) {
  const ip = request.headers.get("CF-Connecting-IP") || "unknown";
  const key = new Request(`https://limits.harud.tech/${kind}/${ip}`);
  const hit = await caches.default.match(key);
  const n = hit ? parseInt(await hit.text(), 10) || 0 : 0;
  const [max, win] = LIMITS[kind];
  if (n >= max) return true;
  await caches.default.put(key, new Response(String(n + 1), { headers: { "Cache-Control": `max-age=${win}` } }));
  return false;
}

export async function onRequest({ request, env, params }) {
  const path = (params.path || []).join("/");
  const brain = await env.HARUD.get("brain", { type: "json" });
  if (!brain) return j(503, { error: RESTING });
  const H = { "X-Key": brain.key, "Content-Type": "application/json" };
  try {
    if (path === "brain" && request.method === "GET") {
      const r = await fetch(brain.url + "/", { headers: H, signal: AbortSignal.timeout(15000) });
      if (!r.ok) return j(503, { error: RESTING });
      return j(200, await r.json());
    }
    if (request.method !== "POST") return j(405, { error: "Use POST for this address." });
    const body = await request.json().catch(() => null);
    if (!body) return j(400, { error: "The request was not valid JSON." });

    if (path === "say") {
      const text = String(body.text || "").trim(), voice = String(body.voice || "Kashmiri (Male)"), emotion = String(body.emotion || "");
      if (!text) return j(400, { error: "Type something for Harud to say." });
      if (text.length > 400) return j(400, { error: "That is longer than 400 characters. Split it into shorter sentences." });
      if (!VOICE_RE.test(voice) || !EMOTIONS.has(emotion)) return j(400, { error: "Pick a voice and mood from the lists." });
      if (await overLimit(request, "say")) return j(429, { error: "That is a lot of speech in a short time. Wait a few minutes, then try again." });
      const r = await fetch(brain.url + "/say", { method: "POST", headers: H, body: JSON.stringify({ text, voice, emotion }) });
      if (!r.ok) return j(502, { error: "Harud could not speak that. Try a shorter sentence." });
      return new Response(r.body, { headers: { "Content-Type": "audio/wav", "X-Harud-Info": r.headers.get("X-Harud-Info") || "{}", "Cache-Control": "no-store" } });
    }

    if (path === "chat") {
      const msgs = (Array.isArray(body.messages) ? body.messages : []).slice(-8)
        .map(m => ({ role: m.role === "assistant" ? "assistant" : "user", content: String(m.content || "").slice(0, 1200), english: m.english ? String(m.english).slice(0, 1200) : undefined }));
      if (!msgs.length || !msgs[msgs.length - 1].content.trim()) return j(400, { error: "Type a question first." });
      if (await overLimit(request, "chat")) return j(429, { error: "That is a lot of questions in a short time. Wait a few minutes, then try again." });
      const lang = body.lang === "en" ? "en" : "ks";
      const r = await fetch(brain.url + "/chat", { method: "POST", headers: H, body: JSON.stringify({ messages: msgs, lang }) });
      if (!r.ok) return j(502, { error: "Harud could not answer that. Try asking another way." });
      return j(200, await r.json());
    }
    return j(404, { error: "No such address." });
  } catch (e) {
    return j(503, { error: RESTING });
  }
}
