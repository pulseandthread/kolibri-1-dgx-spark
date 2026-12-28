const U = Deno.args[0] ?? "http://localhost:8001/v1/chat/completions";
const base = Array.from({ length: 400 }, (_, i) => `Paragraph ${i + 1}. A mixture-of-experts model routes each token to a few of many expert networks, so only a fraction of its parameters work on any one token.`).join("\n");
function filler(chars: number) { let s = ""; while (s.length < chars) s += base + "\n"; return s.slice(0, chars); }
async function run(label: string, promptChars: number, maxTokens: number, thinking: boolean) {
  const sys = promptChars > 0 ? [{ role: "system", content: "Reference notes:\n" + filler(promptChars) }] : [];
  const body: any = { model: "kolibri-1", messages: [...sys, { role: "user", content: "In about 150 words, explain what a mixture-of-experts model is." }],
    max_tokens: maxTokens, temperature: 1.0, top_p: 0.97, top_k: 128, stream: true, stream_options: { include_usage: true },
    chat_template_kwargs: thinking ? { reasoning_effort: "low" } : { enable_thinking: false } };
  const t0 = performance.now(); let tFirst = 0, n = 0, usage: any = null;
  const r = await fetch(U, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  if (!r.ok) throw new Error(`HTTP ${r.status} ${r.statusText}: ${await r.text()}`);
  const reader = r.body!.getReader(); const dec = new TextDecoder(); let buf = "";
  while (true) { const { done, value } = await reader.read(); if (done) break; buf += dec.decode(value, { stream: true });
    const lines = buf.split("\n"); buf = lines.pop()!;
    for (const l of lines) { if (!l.startsWith("data:")) continue; const d = l.slice(5).trim(); if (d === "[DONE]") continue;
      const j = JSON.parse(d); if (j.usage) usage = j.usage; const delta = j.choices?.[0]?.delta;
      if (delta && (delta.content || delta.reasoning_content || delta.reasoning)) { if (!tFirst) tFirst = performance.now(); n++; } } }
  const tEnd = performance.now(); const ttft = (tFirst - t0) / 1000; const dec_s = (tEnd - tFirst) / 1000;
  const comp = usage?.completion_tokens ?? n; const pt = usage?.prompt_tokens ?? 0;
  console.log(`${label.padEnd(26)} prompt ${String(pt).padStart(6)} tok | TTFT ${ttft.toFixed(2).padStart(6)} s | prefill ${pt && ttft ? (pt/ttft).toFixed(0).padStart(5) : "    -"} tok/s | decode ${(comp/dec_s).toFixed(1).padStart(5)} tok/s (${comp} tok)`);
  return { pt, ttft, comp, dec_s };
}
await run("warmup", 0, 64, false);
for (const [label, chars] of [["short", 0], ["4k", 16000], ["16k", 64000], ["64k", 256000], ["128k", 512000]] as [string, number][]) await run(label, chars, 256, false);
await run("short, thinking low", 0, 512, true);
console.log("--- 4 concurrent streams, 256 tokens each, short prompts:");
const t0 = performance.now(); const rs = await Promise.all([1,2,3,4].map(i => run(`stream ${i}`, 0, 256, false)));
const tot = rs.reduce((a, r) => a + r.comp, 0); console.log(`aggregate: ${tot} tokens in ${((performance.now()-t0)/1000).toFixed(1)} s = ${(tot/((performance.now()-t0)/1000)).toFixed(1)} tok/s`);
