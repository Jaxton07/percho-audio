// Evaluation only. The native library, thread count, and frontend stay fixed.
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { resolve } from "node:path";

const { OfflineTts, writeWave } = createRequire(import.meta.url)("sherpa-onnx-node");
const [pack, out, corpus, limit] = process.argv.slice(2);
if (!corpus || !pack || !out) throw Error("Usage: render.mjs PACK OUTPUT CORPUS [COUNT]");
const file = (name) => resolve(pack, name);
const cases = [];
const seen = new Set();
let group;
for (const line of readFileSync(corpus, "utf8").split(/\r?\n/)) {
	const item = line.trim();
	if (!item) continue;
	if (item.startsWith("[")) {
		group = item.slice(1, -1);
		continue;
	}
	if (!group || (!group.startsWith("repeat.") && seen.has(item)))
		throw Error(`Invalid/duplicate case: ${item}`);
	seen.add(item);
	cases.push({
		file: `${cases.length}.wav`,
		reference: item,
		lang: group.startsWith("repeat.") ? "zh" : group.split(".")[0],
		group,
	});
	if (limit && cases.length === Number(limit)) break;
}
if (!cases.length) throw Error("Empty corpus");
mkdirSync(out, { recursive: true });
const start = performance.now();
const noiseScale = Number(process.env.MATCHA_NOISE ?? "0.667");
if (!Number.isFinite(noiseScale) || noiseScale <= 0 || noiseScale > 1)
	throw Error("noise scale must be in (0, 1]");
const engine = new OfflineTts({
	model: {
		matcha: {
			noiseScale,
			acousticModel: file("model-steps-3.onnx"),
			vocoder: file("vocos-16khz-univ.onnx"),
			lexicon: file("lexicon.txt"),
			tokens: file("tokens.txt"),
		},
		numThreads: 2,
		provider: "cpu",
		debug: false,
	},
	ruleFsts: ["date-zh.fst", "phone-zh.fst", "number-zh.fst"].map(file).join(","),
	maxNumSentences: 1,
});
const load = performance.now() - start;
for (const c of cases) {
	const t = performance.now();
	const wave = engine.generate({
		text: c.reference,
		enableExternalBuffer: false,
		generationConfig: { sid: 0, speed: 0.95, silenceScale: 0.45 },
	});
	c.ms = performance.now() - t;
	if (wave.sampleRate !== 16000 || !wave.samples.length || !wave.samples.every(Number.isFinite))
		throw Error(`Invalid audio: ${c.file}`);
	c.samples = wave.samples.length;
	writeWave(resolve(out, c.file), wave);
}
const result = {
	noiseScale,
	count: cases.length,
	load,
	first: load + cases[0].ms,
	total: cases.reduce((s, r) => s + r.ms, 0),
	seconds: cases.reduce((s, r) => s + r.samples, 0) / 16000,
	peak: process.resourceUsage().maxRSS / 1024,
};
writeFileSync(resolve(out, "score.json"), JSON.stringify(cases, null, 2));
writeFileSync(resolve(out, "stats.json"), JSON.stringify(result));
console.log(pack, result);
