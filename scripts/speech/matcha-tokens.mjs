// Experimental front end for normalized text. Keep the dictionary as one
// buffer and decode only the entries that occur in this utterance.
import { readFileSync } from "node:fs";

export function loadDictionary(binary, tokens) {
	const bytes = readFileSync(binary);
	const count = bytes.readUInt32LE(0);
	const offset = (i) => 8 + 4 * count + bytes.readUInt32LE(4 + 4 * i);
	if (offset(count) !== bytes.length) throw new Error("Invalid dictionary size");
	const labels = [];
	for (const line of readFileSync(tokens, "utf8").trimEnd().split("\n")) {
		const split = line.lastIndexOf(" ");
		labels[Number(line.slice(split + 1))] = line.slice(0, split);
	}
	function find(word) {
		const key = Buffer.from(word);
		let left = 0,
			right = count;
		while (left < right) {
			const mid = (left + right) >>> 1;
			const start = offset(mid);
			const end = bytes.indexOf(0, start);
			const order = key.compare(bytes, start, end);
			if (order < 0) right = mid;
			else if (order > 0) left = mid + 1;
			else {
				const phones = [];
				for (let j = end + 1; j < offset(mid + 1); j++) {
					let id = bytes[j];
					if (id >= 128) id = (id & 127) + (bytes[++j] << 7);
					if (!labels[id]) throw new Error("Invalid phoneme ID");
					phones.push(labels[id]);
				}
				return phones;
			}
		}
	}
	return (text) => {
		const result = [];
		const normalized = text
			.toLowerCase()
			.replace(
				/[，。！？；：]/gu,
				(x) => ({ "，": ",", "。": ".", "！": "!", "？": "?", "；": ";", "：": ":" })[x],
			)
			.replace(/([,.?!;:])\s+/gu, "$1")
			.trim();
		const units = normalized.match(/[a-z]+(?:'[a-z]+)*|\p{Script=Han}+|\s+|./gu) ?? [];
		for (const unit of units) {
			if (/^\s+$/u.test(unit)) result.push(" ");
			else if (/^[,.?!;:]$/.test(unit)) result.push(unit);
			else if (/^\p{Script=Han}/u.test(unit)) {
				let pos = 0;
				while (pos < unit.length) {
					let end = Math.min(pos + 10, unit.length);
					let phones;
					while (end > pos) {
						phones = find(unit.slice(pos, end));
						if (phones) break;
						end--;
					}
					if (!phones) throw new Error(`Unknown character at ${unit.slice(pos)}`);
					result.push(...phones);
					pos = end;
				}
			} else {
				const phones = find(unit);
				if (!phones) throw new Error(`Normalize or provide a pronunciation for ${unit}`);
				result.push(...phones);
			}
		}
		return [result];
	};
}
