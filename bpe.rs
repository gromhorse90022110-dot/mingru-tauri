use serde::{Deserialize, Serialize};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::sync::{Mutex, OnceLock};
use unicode_normalization::UnicodeNormalization;

pub const PAD: usize = 0;
pub const UNK: usize = 1;
pub const BOS: usize = 2;
pub const EOS: usize = 3;
pub const SEP: usize = 4;
pub const N_SPECIAL: usize = 5;
pub const SPECIALS: [&str; N_SPECIAL] = ["<pad>", "<unk>", "<bos>", "<eos>", "<sep>"];
const CACHE_CAP: usize = 20000;

type Pair = (usize, usize);

/// Аналог preprocessText из исходника
pub fn preprocess(s: &str) -> String {
    let t: String = s.nfkc().map(|c| match c {
        '\u{2018}'..='\u{201B}' => '\'',
        '\u{201C}' | '\u{201D}' | '«' | '»' => '"',
        '\u{2013}'..='\u{2015}' => '-',
        // JS \s включает BOM
        '\u{FEFF}' => ' ',
        c => c,
    }).collect();
    t.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[derive(Default)]
struct Cache {
    tick: u64,
    map: HashMap<String, (u64, Vec<usize>)>,
}

#[derive(Serialize, Deserialize, Default)]
pub struct Bpe {
    pub i2t: Vec<String>,
    pub merges: Vec<(usize, usize, usize)>,
    #[serde(default)]
    pub pre: bool,
    #[serde(skip)]
    t2i: OnceLock<HashMap<String, usize>>,
    #[serde(skip)]
    ranks: OnceLock<HashMap<Pair, usize>>,
    #[serde(skip)]
    cache: Mutex<Cache>,
}

impl Clone for Bpe {
    fn clone(&self) -> Self {
        Bpe { i2t: self.i2t.clone(), merges: self.merges.clone(), pre: self.pre, ..Default::default() }
    }
}

fn merge(ids: &[usize], a: usize, b: usize, n: usize) -> Vec<usize> {
    let mut out = Vec::with_capacity(ids.len());
    let mut i = 0;
    while i < ids.len() {
        if i + 1 < ids.len() && ids[i] == a && ids[i + 1] == b {
            out.push(n);
            i += 2;
        } else {
            out.push(ids[i]);
            i += 1;
        }
    }
    out
}

/// Счётчики пар, куча с ленивым удалением и индекс "пара -> последовательности"
#[derive(Default)]
struct PairIndex {
    count: HashMap<Pair, usize>,
    heap: BinaryHeap<(usize, Reverse<Pair>)>,
    at: HashMap<Pair, HashSet<usize>>,
}

impl PairIndex {
    fn add(&mut self, pair: Pair, seq: usize, weight: usize) {
        let c = self.count.entry(pair).or_insert(0);
        *c += weight;
        self.heap.push((*c, Reverse(pair)));
        self.at.entry(pair).or_default().insert(seq);
    }

    fn sub(&mut self, pair: Pair, weight: usize) {
        let Some(c) = self.count.get_mut(&pair) else { return };
        if *c > weight {
            *c -= weight;
            self.heap.push((*c, Reverse(pair)));
        } else {
            self.count.remove(&pair);
        }
    }

    /// Самая частая пара (>= 2); при равенстве берётся меньшая
    fn pop_best(&mut self) -> Option<Pair> {
        while let Some((c, Reverse(pair))) = self.heap.pop() {
            if self.count.get(&pair) == Some(&c) {
                return (c >= 2).then_some(pair);
            }
        }
        None
    }
}

impl Bpe {
    fn norm(&self, s: &str) -> String {
        if self.pre { preprocess(s) } else { s.to_string() }
    }

    fn t2i(&self) -> &HashMap<String, usize> {
        self.t2i.get_or_init(|| self.i2t.iter().cloned().enumerate().map(|(i, t)| (t, i)).collect())
    }

    fn ranks(&self) -> &HashMap<Pair, usize> {
        self.ranks.get_or_init(|| self.merges.iter().enumerate().map(|(r, &(a, b, _))| ((a, b), r)).collect())
    }

    pub fn vocab_size(&self) -> usize {
        self.i2t.len()
    }

    pub fn train(texts: &[String], target: usize, pre: bool) -> Self {
        Self::train_with(texts, target, pre, |_, _| true).unwrap_or_default()
    }

    /// progress(сделано, всего) вызывается каждые 8 слияний; false останавливает обучение
    pub fn train_with(
        texts: &[String],
        target: usize,
        pre: bool,
        mut progress: impl FnMut(usize, usize) -> bool,
    ) -> Result<Self, String> {
        let mut bpe = Bpe { pre, ..Default::default() };
        bpe.i2t = SPECIALS.iter().map(|s| s.to_string()).collect();
        let texts: Vec<String> = texts.iter().map(|t| bpe.norm(t)).collect();

        let mut chars: HashMap<char, usize> = HashMap::new();
        for c in texts.iter().flat_map(|t| t.chars()) {
            chars.entry(c).or_insert_with(|| {
                bpe.i2t.push(c.to_string());
                bpe.i2t.len() - 1
            });
        }

        // одинаковые тексты объединяются с весом, порядок первого появления сохраняется
        let mut seen: HashMap<&str, usize> = HashMap::new();
        let mut uniq: Vec<(&str, usize)> = Vec::new();
        for t in &texts {
            let i = *seen.entry(t).or_insert_with(|| {
                uniq.push((t, 0));
                uniq.len() - 1
            });
            uniq[i].1 += 1;
        }
        let (mut seqs, weights): (Vec<Vec<usize>>, Vec<usize>) = uniq.iter()
            .map(|&(t, w)| (t.chars().map(|c| chars[&c]).collect::<Vec<_>>(), w))
            .filter(|(s, _)| s.len() > 1)
            .unzip();

        let mut index = PairIndex::default();
        for (si, s) in seqs.iter().enumerate() {
            for p in s.windows(2) {
                index.add((p[0], p[1]), si, weights[si]);
            }
        }

        let max = target.saturating_sub(bpe.i2t.len());
        for m in 0..max {
            if m % 8 == 0 && !progress(m, max) {
                return Err("BPE stopped by user".into());
            }
            let Some((a, b)) = index.pop_best() else { break };
            let id = bpe.i2t.len();
            let token = format!("{}{}", bpe.i2t[a], bpe.i2t[b]);
            bpe.i2t.push(token);
            bpe.merges.push((a, b, id));
            for si in index.at.remove(&(a, b)).unwrap_or_default() {
                if !seqs[si].windows(2).any(|p| p[0] == a && p[1] == b) {
                    continue;
                }
                for p in seqs[si].windows(2) {
                    index.sub((p[0], p[1]), weights[si]);
                }
                seqs[si] = merge(&seqs[si], a, b, id);
                for p in seqs[si].windows(2) {
                    index.add((p[0], p[1]), si, weights[si]);
                }
            }
            index.count.remove(&(a, b));
        }
        progress(max, max);
        Ok(bpe)
    }

    /// Кодирование уже нормализованного фрагмента
    pub fn encode_piece(&self, norm: &str, drop_p: f32) -> Vec<usize> {
        let t2i = self.t2i();
        let mut buf = [0u8; 4];
        let mut ids: Vec<usize> = norm.chars()
            .map(|c| *t2i.get(&*c.encode_utf8(&mut buf)).unwrap_or(&UNK))
            .collect();
        let ranks = self.ranks();
        while ids.len() > 1 {
            let best = ids.windows(2)
                .filter_map(|p| ranks.get(&(p[0], p[1])).copied())
                .filter(|_| drop_p <= 0.0 || rand::random::<f32>() >= drop_p)
                .min();
            let Some(r) = best else { break };
            let (a, b, n) = self.merges[r];
            ids = merge(&ids, a, b, n);
        }
        ids
    }

    pub fn encode(&self, text: &str, drop_p: f32) -> Vec<usize> {
        // при dropout результат случаен, поэтому кэш не используется
        if drop_p > 0.0 {
            return self.encode_piece(&self.norm(text), drop_p);
        }
        {
            let mut guard = self.cache.lock().unwrap();
            let c = &mut *guard;
            c.tick += 1;
            if let Some((used, ids)) = c.map.get_mut(text) {
                *used = c.tick;
                return ids.clone();
            }
        }
        let ids = self.encode_piece(&self.norm(text), 0.0);
        let mut c = self.cache.lock().unwrap();
        if c.map.len() >= CACHE_CAP {
            let mut ticks: Vec<u64> = c.map.values().map(|v| v.0).collect();
            ticks.sort_unstable();
            let limit = ticks[CACHE_CAP / 4];
            c.map.retain(|_, v| v.0 >= limit);
        }
        let tick = c.tick;
        c.map.insert(text.to_string(), (tick, ids.clone()));
        ids
    }

    pub fn decode(&self, ids: &[usize]) -> String {
        ids.iter().filter_map(|&i| self.i2t.get(i)).map(String::as_str).collect()
    }

    pub fn decode_clean(&self, ids: &[usize]) -> String {
        ids.iter()
            .filter(|&&i| i >= N_SPECIAL)
            .filter_map(|&i| self.i2t.get(i))
            .map(String::as_str)
            .collect()
    }

    /// {"i2t": [...], "merges": [[a,b,id], ...], "pre": bool}
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({ "i2t": self.i2t, "merges": self.merges, "pre": self.pre })
    }

    pub fn from_json(value: serde_json::Value) -> Result<Self, String> {
        let bpe: Bpe = serde_json::from_value(value).map_err(|e| e.to_string())?;
        let n = bpe.i2t.len();
        if n < N_SPECIAL || bpe.merges.iter().any(|&(a, b, id)| a >= n || b >= n || id >= n) {
            return Err("Повреждённый словарь BPE".into());
        }
        Ok(bpe)
    }
}
