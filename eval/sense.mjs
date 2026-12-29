// Independent non-streaming reader. Disable numeric normalization in both languages.

import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";

const [dir, manifest] = process.argv.slice(2);
const sp = createRequire(import.meta.url)("sherpa-onnx-node");
const engine = new sp.OfflineRecognizer({
	featConfig: { sampleRate: 16000, featureDim: 80 },
	modelConfig: {
		senseVoice: { model: join(dir, "model.int8.onnx"), language: "auto", useInverseTextNormalization: 0 },
		tokens: join(dir, "tokens.txt"),
		numThreads: 2,
		provider: "cpu",
		debug: 0,
	},
	decodingMethod: "greedy_search",
});
for (const { file, reference } of JSON.parse(readFileSync(manifest, "utf8"))) {
	const stream = engine.createStream();
	const wave = sp.readWave(join(dirname(manifest), file));
	if (wave.sampleRate !== 16000) throw Error("Expected 16 kHz");
	stream.acceptWaveform(wave);
	engine.decode(stream);
	const text = engine
		.getResult(stream)
		.text.replace(/<\|.*?\|>/g, "")
		.trim();
	console.log(JSON.stringify({ file, reference, text }));
}
