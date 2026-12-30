use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::hash::{BuildHasherDefault, Hasher};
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

/// Внутри модуля id хранятся в u32: вдвое меньше памяти и промахов кэша
type Pair = (u32, u32);

/// Свой FxHash (без новых крейтов). Только для коротких числовых ключей
#[derive(Default)]
struct FxHasher(u64);

impl Hasher for FxHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(b as u64);
        }
    }
    #[inline]
    fn write_u32(&mut self, x: u32) {
        self.write_u64(x as u64);
    }
    #[inline]
    fn write_u64(&mut self, x: u64) {
        self.0 = (self.0.rotate_left(5) ^ x).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
}

type FxMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;

/// Прямая таблица покрывает латиницу, кириллицу и общую пунктуацию (48 КБ)
const DENSE: usize = 0x3000;

struct CharTable {
    dense: Vec<u32>,
    sparse: FxMap<char, u32>,
}

impl CharTable {
    #[inline]
    fn get(&self, c: char) -> u32 {
        match self.dense.get(c as usize) {
            Some(&id) => id,
            None => self.sparse.get(&c).copied().unwrap_or(UNK as u32),
        }
    }
}

/// Аналог preprocessText из исходника
pub fn preprocess(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut space = false;
    for c in s.nfkc() {
        let c = match c {
            '\u{2018}'..='\u{201B}' => '\'',
            '\u{201C}' | '\u{201D}' | '«' | '»' => '"',
            '\u{2013}'..='\u{2015}' => '-',
            // JS \s включает BOM
            '\u{FEFF}' => ' ',
            c => c,
        };
        if c.is_whitespace() {
            // пробелы по краям отбрасываются, серии схлопываются в один
            space = !out.is_empty();
        } else {
            if space {
                out.push(' ');
                space = false;
            }
            out.push(c);
        }
    }
    out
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
    chars: OnceLock<CharTable>,
    #[serde(skip)]
    ranks: OnceLock<FxMap<Pair, u32>>,
    #[serde(skip)]
    cache: Mutex<Cache>,
}

impl Clone for Bpe {
    fn clone(&self) -> Self {
        Bpe { i2t: self.i2t.clone(), merges: self.merges.clone(), pre: self.pre, ..Default::default() }
    }
}

/// Слияние всех вхождений (a, b) слева направо без аллокаций
fn merge_in_place(ids: &mut Vec<usize>, a: usize, b: usize, n: usize) {
    let (mut r, mut w) = (0, 0);
    while r < ids.len() {
        if r + 1 < ids.len() && ids[r] == a && ids[r + 1] == b {
            ids[w] = n;
            r += 2;
        } else {
            ids[w] = ids[r];
            r += 1;
        }
        w += 1;
    }
    ids.truncate(w);
}

/// Счётчики пар, куча с ленивым удалением и индекс "пара -> последовательности"
#[derive(Default)]
struct PairIndex {
    count: FxMap<Pair, usize>,
    heap: BinaryHeap<(usize, Reverse<Pair>)>,
    at: FxMap<Pair, Vec<usize>>,
    /// пары, чьи счётчики изменились после последнего flush
    dirty: Vec<Pair>,
}

impl PairIndex {
    fn add(&mut self, pair: Pair, seq: usize, weight: usize) {
        *self.count.entry(pair).or_insert(0) += weight;
        self.dirty.push(pair);
        // последовательности обходятся по возрастанию, поэтому дубли стоят рядом
        let list = self.at.entry(pair).or_default();
        if list.last() != Some(&seq) {
            list.push(seq);
        }
    }

    fn sub(&mut self, pair: Pair, weight: usize) {
        let Some(c) = self.count.get_mut(&pair) else { return };
        if *c > weight {
            *c -= weight;
            self.dirty.push(pair);
        } else {
            self.count.remove(&pair);
        }
    }

    /// Каждая изменённая пара попадает в кучу один раз за слияние
    fn flush(&mut self) {
        self.dirty.sort_unstable();
        self.dirty.dedup();
        for pair in self.dirty.drain(..) {
            if let Some(&c) = self.count.get(&pair) {
                if c >= 2 {
                    self.heap.push((c, Reverse(pair)));
                }
            }
        }
    }

    /// Заменяет (a, b) на id за один проход, обновляя только соседние пары
    fn merge_seq(&mut self, s: &mut Vec<u32>, (a, b): Pair, id: u32, seq: usize, weight: usize) {
        let len = s.len();
        let (mut r, mut w) = (0, 0);
        let mut prev_old = None;
        while r < len {
            let x = s[r];
            if x == a && r + 1 < len && s[r + 1] == b {
                if let Some(p) = prev_old {
                    self.sub((p, a), weight);
                }
                if w > 0 {
                    self.add((s[w - 1], id), seq, weight);
                }
                s[w] = id;
                r += 2;
                // если дальше снова (a, b), правую границу учтёт следующий шаг
                if r < len && !(s[r] == a && r + 1 < len && s[r + 1] == b) {
                    self.sub((b, s[r]), weight);
                    self.add((id, s[r]), seq, weight);
                }
                prev_old = Some(b);
            } else {
                s[w] = x;
                r += 1;
                prev_old = Some(x);
            }
            w += 1;
        }
        s.truncate(w);
    }

    /// Самая частая пара (>= 2); при равенстве берётся меньшая
    fn pop_best(&mut self) -> Option<Pair> {
        while let Some((c, Reverse(pair))) = self.heap.pop() {
            if self.count.get(&pair) == Some(&c) {
                return Some(pair);
            }
        }
        None
    }
}

/// Узел двусвязного списка токенов
struct Node {
    tok: u32,
    prev: u32,
    next: u32,
}

const NIL: u32 = u32::MAX;

impl Bpe {
    fn norm<'a>(&self, s: &'a str) -> Cow<'a, str> {
        if self.pre { Cow::Owned(preprocess(s)) } else { Cow::Borrowed(s) }
    }

    fn chars(&self) -> &CharTable {
        self.chars.get_or_init(|| {
            let mut table = CharTable { dense: vec![UNK as u32; DENSE], sparse: FxMap::default() };
            for (i, t) in self.i2t.iter().enumerate() {
                let mut it = t.chars();
                if let (Some(c), None) = (it.next(), it.next()) {
                    match table.dense.get_mut(c as usize) {
                        Some(slot) => *slot = i as u32,
                        None => {
                            table.sparse.insert(c, i as u32);
                        }
                    }
                }
            }
            table
        })
    }

    fn ranks(&self) -> &FxMap<Pair, u32> {
        self.ranks.get_or_init(|| {
            self.merges.iter().enumerate().map(|(r, &(a, b, _))| ((a as u32, b as u32), r as u32)).collect()
        })
    }

    /// Слияния без dropout за O(N log N): список токенов + куча (ранг, позиция)
    fn merge_ranked(&self, norm: &str) -> Vec<usize> {
        let table = self.chars();
        let mut nodes: Vec<Node> = Vec::with_capacity(norm.len());
        for c in norm.chars() {
            let i = nodes.len() as u32;
            nodes.push(Node { tok: table.get(c), prev: i.wrapping_sub(1), next: i + 1 });
        }
        // для первого узла prev уже равен NIL
        match nodes.last_mut() {
            Some(last) => last.next = NIL,
            None => return Vec::new(),
        }

        let ranks = self.ranks();
        let rank_at = |nodes: &[Node], i: u32| -> Option<Reverse<(u32, u32)>> {
            let node = &nodes[i as usize];
            let next = nodes.get(node.next as usize)?;
            ranks.get(&(node.tok, next.tok)).map(|&r| Reverse((r, i)))
        };
        let init: Vec<_> = (0..nodes.len() as u32).filter_map(|i| rank_at(&nodes, i)).collect();
        let mut heap = BinaryHeap::from(init);
        let mut batch: Vec<u32> = Vec::new();
        let mut changed: Vec<u32> = Vec::new();

        while let Some(&Reverse((rank, _))) = heap.peek() {
            // сначала все позиции этого ранга слева направо, как в полном проходе
            batch.clear();
            while let Some(&Reverse((r, i))) = heap.peek() {
                if r != rank {
                    break;
                }
                heap.pop();
                if batch.last() != Some(&i) {
                    batch.push(i);
                }
            }
            let (a, b, n) = self.merges[rank as usize];
            let (a, b, n) = (a as u32, b as u32, n as u32);
            changed.clear();
            for &i in &batch {
                let Node { tok, next: j, .. } = nodes[i as usize];
                // запись в куче могла устареть; у удалённых узлов tok == NIL
                if tok != a || j == NIL || nodes[j as usize].tok != b {
                    continue;
                }
                let k = nodes[j as usize].next;
                nodes[j as usize].tok = NIL;
                nodes[i as usize].tok = n;
                nodes[i as usize].next = k;
                if k != NIL {
                    nodes[k as usize].prev = i;
                }
                changed.push(i);
            }
            // новые пары добавляются только после прохода
            for &i in &changed {
                let prev = nodes[i as usize].prev;
                if prev != NIL {
                    heap.extend(rank_at(&nodes, prev));
                }
                heap.extend(rank_at(&nodes, i));
            }
        }

        // нулевой узел никогда не удаляется: слияние всегда убирает правый
        let mut out = Vec::with_capacity(nodes.len());
        let mut i = 0;
        while let Some(node) = nodes.get(i as usize) {
            out.push(node.tok as usize);
            i = node.next;
        }
        out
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
        let texts: Vec<Cow<str>> = texts.iter().map(|t| bpe.norm(t)).collect();

        let mut chars: FxMap<char, u32> = FxMap::default();
        for c in texts.iter().flat_map(|t| t.chars()) {
            chars.entry(c).or_insert_with(|| {
                bpe.i2t.push(c.to_string());
                (bpe.i2t.len() - 1) as u32
            });
        }

        // одинаковые тексты объединяются с весом, порядок первого появления сохраняется
        let mut seen: HashMap<&str, usize> = HashMap::new();
        let mut uniq: Vec<(&str, usize)> = Vec::new();
        for t in texts.iter().map(|t| &**t) {
            let i = *seen.entry(t).or_insert_with(|| {
                uniq.push((t, 0));
                uniq.len() - 1
            });
            uniq[i].1 += 1;
        }
        let (mut seqs, weights): (Vec<Vec<u32>>, Vec<usize>) = uniq.iter()
            .map(|&(t, w)| (t.chars().map(|c| chars[&c]).collect::<Vec<_>>(), w))
            .filter(|(s, _)| s.len() > 1)
            .unzip();

        let mut index = PairIndex::default();
        for (si, s) in seqs.iter().enumerate() {
            for p in s.windows(2) {
                index.add((p[0], p[1]), si, weights[si]);
            }
        }
        index.flush();

        let max = target.saturating_sub(bpe.i2t.len());
        for m in 0..max {
            if m % 8 == 0 && !progress(m, max) {
                return Err("BPE stopped by user".into());
            }
            let Some((a, b)) = index.pop_best() else { break };
            let id = bpe.i2t.len();
            let (ia, ib) = (a as usize, b as usize);
            let token = format!("{}{}", bpe.i2t[ia], bpe.i2t[ib]);
            bpe.i2t.push(token);
            bpe.merges.push((ia, ib, id));
            for si in index.at.remove(&(a, b)).unwrap_or_default() {
                index.merge_seq(&mut seqs[si], (a, b), id as u32, si, weights[si]);
            }
            index.count.remove(&(a, b));
            index.flush();
        }
        progress(max, max);
        Ok(bpe)
    }

    /// Кодирование уже нормализованного фрагмента
    pub fn encode_piece(&self, norm: &str, drop_p: f32) -> Vec<usize> {
        if drop_p <= 0.0 {
            return self.merge_ranked(norm);
        }
        // С dropout кандидаты разыгрываются заново на каждом шаге: алгоритм прежний
        let table = self.chars();
        let mut ids: Vec<usize> = norm.chars().map(|c| table.get(c) as usize).collect();
        let ranks = self.ranks();
        while ids.len() > 1 {
            let best = ids.windows(2)
                .filter_map(|p| ranks.get(&(p[0] as u32, p[1] as u32)).copied())
                .filter(|_| rand::random::<f32>() >= drop_p)
                .min();
            let Some(r) = best else { break };
            let (a, b, n) = self.merges[r as usize];
            merge_in_place(&mut ids, a, b, n);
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
            // O(n) вместо полной сортировки, порог тот же
            let limit = *ticks.select_nth_unstable(CACHE_CAP / 4).1;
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
