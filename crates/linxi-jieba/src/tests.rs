use super::*;

fn compare(text: &str, compact: &Jieba, full: &upstream::Jieba) {
    for hmm in [false, true] {
        assert_eq!(compact.cut(text, hmm), full.cut(text, hmm), "{text}");
        let tagged = compact.tag(text, hmm);
        let pairs: Vec<_> = tagged.iter().map(|t| (t.word, t.tag.as_str())).collect();
        let expected: Vec<_> = full
            .tag(text, hmm)
            .into_iter()
            .map(|t| (t.word, t.tag))
            .collect();
        assert_eq!(pairs, expected, "{text}");
    }
}

#[test]
fn omitted_words_still_affect_the_best_path() {
    // Without 外's frequency, the best cut would be 中 / 国.
    let data = "中 10 n\n中国 1 ns\n国 10 n\n外 10000 n";
    let compact = Jieba::with_dict(&mut data.as_bytes()).unwrap();
    let full = upstream::Jieba::with_dict(&mut data.as_bytes()).unwrap();
    assert_eq!(compact.cut("中国", false).len(), 1);
    compare("中国中国", &compact, &full);
    compare("中国外", &compact, &full);
}

#[test]
fn overlapping_words_missing_prefixes_unknowns_and_unicode_boundaries() {
    let data = "AI 5 eng\n南京市 20 ns\n市长 12 n\n江 3 n\n长江 40 ns\n长江大桥 44 ns\n";
    let compact = Jieba::with_dict(&mut data.as_bytes()).unwrap();
    let full = upstream::Jieba::with_dict(&mut data.as_bytes()).unwrap();
    for word in [
        "",
        "AI",
        "南京",
        "南京市",
        "长江",
        "长江大桥",
        "长江大桥上",
        "𠮷",
    ] {
        assert_eq!(compact.has_word(word), full.has_word(word), "{word}");
    }
    for text in [
        "",
        "南京市长江大桥",
        "江江江",
        "小明在南京市，AI 42.3%！𠮷",
        "A+B\n兰溪市长来了。",
    ] {
        compare(text, &compact, &full);
    }
}

#[test]
fn incompatible_dictionaries_are_rejected() {
    for bad in [
        "",
        "b 1 n\na 2 n",
        "a 1 n\na 2 v",
        "a 0 n",
        "a bogus n",
        "a 1",
        "a 1 n\n\n",
    ] {
        assert!(Jieba::with_dict(&mut bad.as_bytes()).is_err(), "{bad:?}");
    }
}

#[test]
#[ignore = "set LINXI_DICT to Mili's decompressed jieba_dict.zlib"]
fn complete_linxi_dictionary() {
    let data = std::fs::read_to_string(std::env::var("LINXI_DICT").unwrap()).unwrap();
    let compact = Jieba::with_dict(&mut data.as_bytes()).unwrap();
    let full = upstream::Jieba::with_dict(&mut data.as_bytes()).unwrap();
    let words: Vec<_> = data
        .lines()
        .map(|r| r.split_whitespace().next().unwrap())
        .collect();
    assert_eq!(words.len(), 349_045);
    assert_eq!(compact.total, 60_101_964);
    for word in &words {
        assert!(compact.has_word(word), "{word}");
    }
    for mut seed in [7u32, 20261231] {
        for _ in 0..1000 {
            let mut text = String::new();
            for _ in 0..8 {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                text.push_str(words[seed as usize % words.len()]);
            }
            compare(&text, &compact, &full);
        }
    }
}
