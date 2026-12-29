// Independent CPU benchmark. The calibration inputs are never scored.
import { existsSync, mkdirSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { join, resolve } from "node:path";
import { loadDictionary } from "./matcha-tokens.mjs";

const { OfflineTts, writeWave } = createRequire(import.meta.url)("sherpa-onnx-node");
const [pack, output, mode = "test"] = process.argv.slice(2);
if (!pack || !output || !["test", "calibrate", "smoke", "holdout", "paired"].includes(mode))
	throw new Error("Usage: matcha-bench.mjs PACK OUTPUT [test|calibrate|smoke|holdout|paired]");
const calibration = [
	"请把昨天的会议记录放到桌面上。",
	"The project should be ready for review soon.",
	"天快黑了，回家的路上小心一点。",
	"Should we walk to the station together?",
	"我们可以从第一章开始读起。",
	"Please open the window and close the door.",
	"这份报告还有几处需要调整。",
	"After lunch, I will call you back.",
	"天气预报说明天可能会下小雨。",
	"How much time do we have before dinner?",
	"前方路口左转，沿着河边直走。",
	"Some people prefer tea and others enjoy coffee.",
	"把灯关掉以后就能看到星星。",
	"I found some useful information in this book.",
	"请稍等片刻，我正在查找资料。",
	"The train will arrive in a few minutes.",
];
const test = [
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
	"如果你正在听这段话，说明声音已经可以正常播放了。",
	"You can listen to this message again, or move on to the next one.",
	"这个地方的语气听起来有点奇怪，你觉得呢？",
	"Are you sure you want to keep the original version?",
	"最后一次测试已经结束，所有结果都保存在本地。",
	"The test is complete and the results are saved on your computer.",
	"今天有一个 new feature 需要测试。",
	"请打开 settings 看一下 audio 的选项。",
];
const holdout = [
	"文件保存后可以直接关闭窗口。",
	"There is no need to restart your computer.",
	"这次更新修复了几个常见的问题。",
	"Please read this part a little more slowly.",
	"明天上午十点，我们在图书馆门口见。",
	"We have enough time to finish before lunch.",
	"请注意，前面还有一段没有读完。",
	"Could you check that the sound is working?",
	"我刚刚听了一遍，感觉声音很清楚。",
	"I found a small mistake in the first line.",
	"如果网络断开了，你还可以继续使用语音输入。",
	"When you are ready, press the button and try again.",
	"重新打开应用以后，之前的设置仍然有效。",
	"You can choose a different voice in the menu.",
	"要不要把下一段也读给你听？",
	"Everything you need is already on this device.",
];
const texts = { calibrate: calibration, smoke: test.slice(0, 2), paired: test.slice(0, 12), test, holdout }[
	mode
];
const file = (name) => resolve(pack, name);
const rss = () => Math.round(process.memoryUsage.rss() / 1048576);
mkdirSync(output, { recursive: true });
const start = performance.now();
const tokenize = existsSync(file("lexicon.bin"))
	? loadDictionary(file("lexicon.bin"), file("tokens.txt"))
	: null;
const tts = new OfflineTts({
	model: {
		matcha: {
			acousticModel: file("model-steps-3.onnx"),
			vocoder: file("vocos-16khz-univ.onnx"),
			tokens: file("tokens.txt"),
			lexicon: tokenize ? "" : file("lexicon.txt"),
		},
		numThreads: 2,
		provider: "cpu",
		debug: mode === "calibrate",
	},
	maxNumSentences: 1,
	ruleFsts: tokenize ? "" : ["date-zh.fst", "phone-zh.fst", "number-zh.fst"].map(file).join(","),
});
const load = Math.round(performance.now() - start);
const parts = [];
let total = 0;
for (const [i, text] of texts.entries()) {
	const before = performance.now();
	const wave = tts.generate({
		text,
		enableExternalBuffer: false,
		generationConfig: {
			sid: 0,
			speed: 0.95,
			silenceScale: 0.45,
			...(tokenize ? { tokens: tokenize(text) } : {}),
		},
	});
	const ms = Math.round(performance.now() - before);
	if (wave.sampleRate !== 16000 || !wave.samples.length || !wave.samples.every(Number.isFinite))
		throw new Error("Invalid synthesis");
	total += ms;
	parts.push({ text, ms, samples: wave.samples.length, rss: rss() });
	if (mode !== "calibrate") writeWave(join(output, `${i}.wav`), wave);
}
const peak = Math.round(process.resourceUsage().maxRSS / 1024);
const result = {
	load,
	peak,
	cold: load + parts[0].ms,
	total,
	seconds: parts.reduce((n, p) => n + p.samples, 0) / 16000,
};
console.log(pack, result);
writeFileSync(join(output, "results.json"), JSON.stringify({ ...result, parts }, null, 2));
writeFileSync(
	join(output, "score.json"),
	JSON.stringify(
		parts
			.slice(0, 18)
			.map(({ text }, i) => ({ file: `${i}.wav`, reference: text, lang: i % 2 ? "en" : "zh" })),
	),
);
