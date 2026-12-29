// Render identical inputs through the production native engine. No microphone or playback.
import { mkdirSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { join, resolve } from "node:path";

const { OfflineTts, writeWave } = createRequire(import.meta.url)("sherpa-onnx-node");
const [pack, zh, en, output, count] = process.argv.slice(2);
if (!pack || !zh || !en || !output)
	throw new Error("Usage: kokoro-bench.mjs PACK ZH_SID EN_SID OUTPUT [COUNT]");
const texts = [
	"早上好，今天想先做点什么？",
	"Good morning! Where would you like to start?",
	"新的功能已经准备好了，你想试一下吗？",
	"We can pick up right where we left off.",
	"听起来怎么样？",
	"Can you hear the difference?",
	"刚才那段话，我想再听一遍。",
	"First, check the file. Then save your changes.",
	"等一下，这里好像有点问题。",
	"The meeting starts at nine tomorrow morning.",
	"语音输入已经结束，请确认文字。",
	"It works on my computer, but not on yours.",
];
const items = texts.slice(0, count ? Number(count) : texts.length);
const voice = [Number(zh), Number(en)];
const file = (name) => resolve(pack, name);
const rss = () => Math.round(process.memoryUsage.rss() / 1048576);
mkdirSync(output, { recursive: true });
const start = performance.now();
const tts = new OfflineTts({
	model: {
		kokoro: {
			model: file("model.int8.onnx"),
			voices: file("voices.bin"),
			tokens: file("tokens.txt"),
			lexicon: ["lexicon-us-en.txt", "lexicon-zh.txt"].map(file).join(","),
		},
		numThreads: 2,
		provider: "cpu",
		debug: false,
	},
	maxNumSentences: 1,
	ruleFsts: ["date-zh.fst", "phone-zh.fst", "number-zh.fst"].map(file).join(","),
});
const load = Math.round(performance.now() - start);
if (!voice.every((i) => Number.isInteger(i) && i >= 0 && i < tts.numSpeakers))
	throw new Error("Speaker ID out of range");
const result = { pack, voice, load, rss: rss(), speakers: tts.numSpeakers, parts: [] };
for (const [i, text] of items.entries()) {
	const sid = voice[i % 2],
		before = performance.now();
	const wave = tts.generate({
		text,
		enableExternalBuffer: false,
		generationConfig: { sid, speed: 0.95, silenceScale: 0.45 },
	});
	const ms = Math.round(performance.now() - before);
	if (wave.sampleRate !== 24000 || !wave.samples.length || !wave.samples.every(Number.isFinite))
		throw new Error("Invalid samples");
	result.parts.push({ text, ms, samples: wave.samples.length, rss: rss() });
	writeWave(join(output, `${i}.wav`), wave);
	writeFileSync(
		join(output, `${i}.f32`),
		Buffer.from(wave.samples.buffer, wave.samples.byteOffset, wave.samples.byteLength),
	);
}
result.peak = Math.round(process.resourceUsage().maxRSS / 1024);
writeFileSync(join(output, "results.json"), JSON.stringify(result, null, 2));
console.log(
	pack,
	voice,
	"load ms",
	load,
	"peak MiB",
	result.peak,
	"compute ms",
	result.parts.reduce((n, x) => n + x.ms, 0),
);
