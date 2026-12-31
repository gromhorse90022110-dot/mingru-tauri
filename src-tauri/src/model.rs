use crate::bpe::{preprocess, Bpe, BOS, EOS, N_SPECIAL, PAD, SEP, UNK};
use crate::gpu::GpuTrainer;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

const LAYER_KEYS: [&str; 9] = ["ln1w", "Wz", "bz", "Wh", "ln2w", "W1", "b1", "W2", "b2"];
const LN1W: usize = 0;
const WZ: usize = 1;
const BZ: usize = 2;
const WH: usize = 3;
const LN2W: usize = 4;
const W1: usize = 5;
const B1: usize = 6;
const W2: usize = 7;
const B2: usize = 8;
const NO_DECAY: [&str; 7] = ["ln1w", "ln2w", "lnfw", "bz", "b1", "b2", "tokEmb"];
const LION_B1: f32 = 0.9;
const LION_B2: f32 = 0.99;

pub type Params = Vec<Vec<f32>>;
pub type Pools = Vec<Vec<Vec<usize>>>;

pub struct Rng(u32);

impl Rng {
    pub fn new(seed: u32) -> Self {
        Rng(if seed == 0 { 1 } else { seed })
    }
    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_add(0x6D2B_79F5);
        let a = self.0;
        let mut t = (a ^ (a >> 15)).wrapping_mul(1 | a);
        t = t.wrapping_add((t ^ (t >> 7)).wrapping_mul(61 | t)) ^ t;
        t ^ (t >> 14)
    }
    pub fn next(&mut self) -> f64 {
        self.next_u32() as f64 / 4294967296.0
    }
    fn randn(&mut self, s: f64) -> f32 {
        let (mut u, mut v) = (0.0, 0.0);
        while u == 0.0 {
            u = self.next();
        }
        while v == 0.0 {
            v = self.next();
        }
        ((-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos() * s) as f32
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() * n as f64) as usize
    }
    fn shuffle<T>(&mut self, a: &mut [T]) {
        for i in (1..a.len()).rev() {
            let j = self.below(i + 1);
            a.swap(i, j);
        }
    }
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Config {
    pub d: usize,
    #[serde(rename = "L")]
    pub l: usize,
    #[serde(rename = "T")]
    pub t: usize,
    #[serde(rename = "V")]
    pub v: usize,
    pub ff: usize,
    #[serde(rename = "ffMult", default)]
    pub ff_mult: f64,
    #[serde(rename = "shareLayers", default)]
    pub share_layers: bool,
    #[serde(rename = "uniqueLayers", default)]
    pub unique_layers: usize,
    #[serde(default)]
    pub pre: bool,
}

impl Config {
    pub fn unique_count(&self) -> usize {
        if self.share_layers {
            self.unique_layers.min(self.l).max(1)
        } else {
            self.l
        }
    }
    fn owner(&self, l: usize, k: usize) -> usize {
        if k == LN1W || k == LN2W {
            l
        } else {
            l % self.unique_count()
        }
    }
    fn layer_len(&self, k: usize) -> usize {
        match k {
            WZ | WH => self.d * self.d,
            W1 => self.d * self.ff,
            W2 => self.ff * self.d,
            B1 => self.ff,
            _ => self.d,
        }
    }
}

#[derive(Clone)]
pub struct TransformerLM {
    pub cfg: Config,
    pub names: Vec<String>,
    pub params: Params,
    idx: Vec<[usize; 9]>,
}

struct LayerCache {
    x_in: Vec<f32>,
    r1: Vec<f32>,
    ln1o: Vec<f32>,
    g: Vec<f32>,
    ht: Vec<f32>,
    h: Vec<f32>,
    xa: Vec<f32>,
    r2: Vec<f32>,
    ln2o: Vec<f32>,
    z: Vec<f32>,
    a: Vec<f32>,
    msk1: Option<Vec<f32>>,
    msk2: Option<Vec<f32>>,
}

pub struct ForwardCache {
    lens: Vec<usize>,
    row_ids: Vec<usize>,
    layers: Vec<LayerCache>,
    lnf_in: Vec<f32>,
    rf: Vec<f32>,
    m_row: Vec<usize>,
    m_idx: Vec<usize>,
    hm: Vec<f32>,
    pub logits: Vec<f32>,
}

/// Скалярное произведение с 16 независимыми аккумуляторами: такой цикл векторизуется,
/// тогда как последовательное сложение f32 компилятор переставлять не вправе.
#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (ca, cb) = (a[..n].chunks_exact(16), b[..n].chunks_exact(16));
    let tail: f32 = ca.remainder().iter().zip(cb.remainder()).map(|(x, y)| x * y).sum();
    let mut acc = [0.0f32; 16];
    for (a, b) in ca.zip(cb) {
        for i in 0..16 {
            acc[i] += a[i] * b[i];
        }
    }
    acc.iter().sum::<f32>() + tail
}

/// Сумма f(x) по срезу на 16 дорожках (векторизуется).
#[inline(always)]
fn lane_sum(x: &[f32], f: impl Fn(f32) -> f32) -> f32 {
    let chunks = x.chunks_exact(16);
    let tail: f32 = chunks.remainder().iter().map(|&v| f(v)).sum();
    let mut acc = [0.0f32; 16];
    for c in chunks {
        for i in 0..16 {
            acc[i] += f(c[i]);
        }
    }
    acc.iter().sum::<f32>() + tail
}

/// Максимум по срезу из конечных чисел.
#[inline]
fn lane_max(x: &[f32]) -> f32 {
    let max = |a: f32, b: f32| if b > a { b } else { a };
    let chunks = x.chunks_exact(16);
    let tail = chunks.remainder().iter().copied().fold(f32::NEG_INFINITY, max);
    let mut acc = [f32::NEG_INFINITY; 16];
    for c in chunks {
        for i in 0..16 {
            acc[i] = max(acc[i], c[i]);
        }
    }
    acc.iter().copied().fold(tail, max)
}

/// Минимум строк C, при котором умножение делится между потоками rayon.
const PAR_MIN_ROWS: usize = 48;
/// Массивы короче этого обрабатываются в вызывающем потоке.
const PAR_MIN_LEN: usize = 2048;

/// Глобальный пул из 4 потоков; если пул уже создан, вызов ничего не меняет.
/// Привязку к конкретным ядрам rayon не задаёт: этим управляет планировщик ОС.
fn init_pool() {
    rayon::ThreadPoolBuilder::new().num_threads(4).build_global().ok();
}

/// C (m×n, строки подряд) = A·B + beta·C. A (m×k) и B (k×n) задаются шагами по строкам и столбцам.
#[allow(clippy::too_many_arguments)]
fn gemm(
    m: usize,
    k: usize,
    n: usize,
    a: &[f32],
    rsa: usize,
    csa: usize,
    b: &[f32],
    rsb: usize,
    csb: usize,
    beta: f32,
    c: &mut [f32],
) {
    if m == 0 || k == 0 || n == 0 {
        return;
    }
    // Проверки границ для unsafe-вызова sgemm.
    assert!((m - 1) * rsa + (k - 1) * csa < a.len());
    assert!((k - 1) * rsb + (n - 1) * csb < b.len());
    let c = &mut c[..m * n];
    let run = |first: usize, out: &mut [f32]| {
        let a = &a[first * rsa..];
        // SAFETY: границы A и B проверены выше, out содержит ровно rows×n элементов.
        unsafe {
            matrixmultiply::sgemm(
                out.len() / n,
                k,
                n,
                1.0,
                a.as_ptr(),
                rsa as isize,
                csa as isize,
                b.as_ptr(),
                rsb as isize,
                csb as isize,
                beta,
                out.as_mut_ptr(),
                n as isize,
                1,
            );
        }
    };
    if m < PAR_MIN_ROWS {
        run(0, c);
        return;
    }
    // Две банды на поток (для разных ядер big.LITTLE), высота кратна 8 (микроядро).
    let band = m.div_ceil(rayon::current_num_threads() * 2).next_multiple_of(8);
    c.par_chunks_mut(band * n).enumerate().for_each(|(i, out)| run(i * band, out));
}

fn mm(a: &[f32], b: &[f32], k: usize, n: usize) -> Vec<f32> {
    if k == 0 || n == 0 {
        return Vec::new();
    }
    let m = a.len() / k;
    let mut c = vec![0.0; m * n];
    gemm(m, k, n, a, k, 1, b, n, 1, 0.0, &mut c);
    c
}

fn mm_abt(a: &[f32], b: &[f32], n: usize, k: usize) -> Vec<f32> {
    if k == 0 || n == 0 {
        return Vec::new();
    }
    let m = a.len() / k;
    let mut c = vec![0.0; m * n];
    gemm(m, k, n, a, k, 1, b, 1, k, 0.0, &mut c);
    c
}

fn atb_acc(c: &mut [f32], a: &[f32], acols: usize, b: &[f32], bcols: usize) {
    if acols == 0 || bcols == 0 {
        return;
    }
    let rows = (a.len() / acols).min(b.len() / bcols);
    gemm(acols, rows, bcols, a, 1, acols, b, bcols, 1, 1.0, c);
}

/// Логиты одного токена: hf (1×d) · embᵀ (d×V).
/// Прямые скалярные произведения: GEMM с одной строкой тратит время на упаковку и неполное микроядро.
fn vocab_logits_into(hf: &[f32], emb: &[f32], out: &mut [f32]) {
    const MIN_BAND: usize = 256;
    // Ниже этого объёма пробуждение потоков дороже самого умножения (эвристика).
    const PAR_MIN_MACS: usize = 1 << 19;
    let (d, v) = (hf.len(), out.len());
    if v == 0 || d == 0 {
        return;
    }
    assert!(emb.len() >= v * d);
    let run = |first: usize, o: &mut [f32]| {
        for (o, row) in o.iter_mut().zip(emb[first * d..].chunks_exact(d)) {
            *o = dot(hf, row);
        }
    };
    if v * d < PAR_MIN_MACS {
        run(0, out);
    } else {
        let band = v.div_ceil(rayon::current_num_threads() * 2).max(MIN_BAND);
        out.par_chunks_mut(band).enumerate().for_each(|(i, o)| run(i * band, o));
    }
}

/// out (n) = u (k) · w (k×n). Без аллокаций; внутренний цикл векторизуется в NEON.
fn vec_mat(u: &[f32], w: &[f32], out: &mut [f32]) {
    let n = out.len();
    assert!(w.len() >= u.len() * n);
    out.fill(0.0);
    // По 4 строки за проход: вчетверо меньше чтений и записей out, порядок сложения прежний.
    for (a, block) in u.chunks_exact(4).zip(w[..u.len() * n].chunks_exact(4 * n)) {
        let (r0, rest) = block.split_at(n);
        let (r1, rest) = rest.split_at(n);
        let (r2, r3) = rest.split_at(n);
        let (r1, r2, r3) = (&r1[..n], &r2[..n], &r3[..n]);
        for j in 0..n {
            out[j] = out[j] + a[0] * r0[j] + a[1] * r1[j] + a[2] * r2[j] + a[3] * r3[j];
        }
    }
    for (&a, row) in u.iter().zip(w.chunks_exact(n)).skip(u.len() / 4 * 4) {
        for (o, &w) in out.iter_mut().zip(row) {
            *o += a * w;
        }
    }
}

/// LayerNorm одной строки в готовый буфер.
fn norm_into(x: &[f32], w: &[f32], out: &mut [f32]) {
    let r = 1.0 / (dot(x, x) / x.len() as f32 + 1e-5).sqrt();
    for ((o, x), w) in out.iter_mut().zip(x).zip(w) {
        *o = x * r * w;
    }
}

fn add_cols(out: &mut [f32], a: &[f32]) {
    let n = out.len();
    for row in a.chunks(n) {
        let m = row.len();
        let out = &mut out[..m];
        for j in 0..m {
            out[j] += row[j];
        }
    }
}

fn add_assign(a: &mut [f32], b: &[f32]) {
    a.iter_mut().zip(b).for_each(|(a, &b)| *a += b);
}

/// Прибавляет вектор смещения к каждой строке.
fn add_rows(x: &mut [f32], bias: &[f32]) {
    let n = bias.len();
    if x.len() < PAR_MIN_LEN {
        x.chunks_mut(n).for_each(|row| add_assign(row, bias));
    } else {
        x.par_chunks_mut(n).for_each(|row| add_assign(row, bias));
    }
}

/// out = a * m поэлементно.
fn mul_into(out: &mut [f32], a: &[f32], m: &[f32]) {
    let n = out.len();
    let (a, m) = (&a[..n], &m[..n]);
    for j in 0..n {
        out[j] = a[j] * m[j];
    }
}

fn ln_fwd(x: &[f32], w: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let d = w.len();
    let mut out = vec![0.0; x.len()];
    let mut rs = vec![0.0; x.len() / d];
    let run = |((o, x), r): ((&mut [f32], &[f32]), &mut f32)| {
        *r = 1.0 / (dot(x, x) / d as f32 + 1e-5).sqrt();
        let n = o.len();
        let (x, w) = (&x[..n], &w[..n]);
        for j in 0..n {
            o[j] = x[j] * *r * w[j];
        }
    };
    if x.len() < PAR_MIN_LEN {
        out.chunks_mut(d).zip(x.chunks(d)).zip(rs.iter_mut()).for_each(run);
    } else {
        out.par_chunks_mut(d).zip(x.par_chunks(d)).zip(rs.par_iter_mut()).for_each(run);
    }
    (out, rs)
}

fn ln_bwd(dy: &[f32], x: &[f32], w: &[f32], rs: &[f32], gw: &mut [f32]) -> Vec<f32> {
    let d = w.len();
    let mut dx = vec![0.0; x.len()];
    let run = |(i, out): (usize, &mut [f32])| {
        let n = out.len();
        let (dy, x, w, r) = (&dy[i * d..i * d + n], &x[i * d..i * d + n], &w[..n], rs[i]);
        let r3 = r * r * r / d as f32;
        let mut acc = [0.0f32; 16];
        let full = n / 16 * 16;
        for ((dy, w), x) in dy.chunks_exact(16).zip(w.chunks_exact(16)).zip(x.chunks_exact(16)) {
            for j in 0..16 {
                acc[j] += dy[j] * w[j] * x[j];
            }
        }
        let mut s2: f32 = acc.iter().sum();
        for j in full..n {
            s2 += dy[j] * w[j] * x[j];
        }
        for j in 0..n {
            out[j] = r * dy[j] * w[j] - r3 * s2 * x[j];
        }
    };
    if x.len() < PAR_MIN_LEN {
        dx.chunks_mut(d).enumerate().for_each(run);
    } else {
        dx.par_chunks_mut(d).enumerate().for_each(run);
    }
    let gw = &mut gw[..d];
    for (i, &r) in rs.iter().enumerate().take(dy.len() / d) {
        let (dy, x) = (&dy[i * d..(i + 1) * d], &x[i * d..(i + 1) * d]);
        for j in 0..d {
            gw[j] += dy[j] * x[j] * r;
        }
    }
    dx
}

fn split_seqs<'a>(mut x: &'a mut [f32], lens: &[usize], d: usize) -> Vec<&'a mut [f32]> {
    let mut out = Vec::with_capacity(lens.len());
    for &n in lens {
        let (head, tail) = std::mem::take(&mut x).split_at_mut(n * d);
        out.push(head);
        x = tail;
    }
    out
}

fn starts(lens: &[usize]) -> Vec<usize> {
    lens.iter().scan(0, |s, &n| {
        let b = *s;
        *s += n;
        Some(b)
    }).collect()
}

/// e^x для x, ограниченного [-16, 16]: x = k·ln2 + r, полином 4-й степени по r.
/// Без ветвлений и вызовов libm, поэтому цикл векторизуется в NEON. NaN сохраняется.
#[inline(always)]
fn fast_exp(x: f32) -> f32 {
    exp_poly(x.clamp(-16.0, 16.0))
}

/// e^x для x ≤ 0 (softmax): широкий диапазон, чтобы хвост распределения не завышался.
#[inline(always)]
fn exp_neg(x: f32) -> f32 {
    exp_poly(x.max(-87.0))
}

/// Ядро приближения; x должен лежать в [-87, 16].
#[inline(always)]
fn exp_poly(x: f32) -> f32 {
    // ln2 разбит на две части, чтобы не терять точность при приведении диапазона.
    const LN2_HI: f32 = 0.693359375;
    const LN2_LO: f32 = -2.121_944_4e-4;
    let k = (x * std::f32::consts::LOG2_E + 0.5).floor();
    let r = x - k * LN2_HI - k * LN2_LO;
    let p = 1.0 + r * (9.999667086e-01 + r * (5.000302593e-01 + r * (1.678771049e-01 + r * 4.151351879e-02)));
    p * f32::from_bits(((k as i32 + 127) << 23) as u32)
}

#[inline(always)]
fn fast_sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + fast_exp(-x))
}

fn gru_fwd(g: &[f32], ht: &[f32], lens: &[usize], d: usize) -> Vec<f32> {
    let mut h = vec![0.0; g.len()];
    let base = starts(lens);
    let run = |(h, &b): (&mut [f32], &usize)| {
        if h.is_empty() {
            return;
        }
        let zero = vec![0.0f32; d];
        let mut z = vec![0.0f32; d];
        for t in 0..h.len() / d {
            let row = (b + t) * d;
            // Отдельный проход без зависимостей между элементами.
            for (z, &g) in z.iter_mut().zip(&g[row..row + d]) {
                *z = fast_sigmoid(g);
            }
            let (done, rest) = h.split_at_mut(t * d);
            let prev: &[f32] = if t > 0 { &done[(t - 1) * d..] } else { &zero };
            let (cur, prev, ht, z) = (&mut rest[..d], &prev[..d], &ht[row..row + d], &z[..d]);
            for col in 0..d {
                cur[col] = (1.0 - z[col]) * prev[col] + z[col] * ht[col];
            }
        }
    };
    let seqs = split_seqs(&mut h, lens, d);
    if g.len() < PAR_MIN_LEN {
        seqs.into_iter().zip(base.iter()).for_each(run);
    } else {
        seqs.into_par_iter().zip(base.par_iter()).for_each(run);
    }
    h
}

fn gru_bwd(dh: &[f32], c: &LayerCache, lens: &[usize], d: usize) -> (Vec<f32>, Vec<f32>) {
    let mut dg = vec![0.0; dh.len()];
    let mut dht = vec![0.0; dh.len()];
    let base = starts(lens);
    let run = |((dg, dht), &b): ((&mut [f32], &mut [f32]), &usize)| {
        if dg.is_empty() {
            return;
        }
        let zero = vec![0.0f32; d];
        let mut z = vec![0.0f32; d];
        let mut delta = vec![0.0f32; d];
        let mut z_next = vec![0.0f32; d];
        for t in (0..dg.len() / d).rev() {
            let j = t * d;
            let row = b * d + j;
            for (z, &g) in z.iter_mut().zip(&c.g[row..row + d]) {
                *z = fast_sigmoid(g);
            }
            let prev: &[f32] = if t > 0 { &c.h[row - d..row] } else { &zero };
            let (prev, z) = (&prev[..d], &z[..d]);
            let (dh, ht) = (&dh[row..row + d], &c.ht[row..row + d]);
            let (dg, dht) = (&mut dg[j..j + d], &mut dht[j..j + d]);
            let (delta, z_next) = (&mut delta[..d], &mut z_next[..d]);
            for col in 0..d {
                let dl = dh[col] + delta[col] * (1.0 - z_next[col]);
                delta[col] = dl;
                dht[col] = dl * z[col];
                dg[col] = dl * (ht[col] - prev[col]) * z[col] * (1.0 - z[col]);
                z_next[col] = z[col];
            }
        }
    };
    let (sg, sh) = (split_seqs(&mut dg, lens, d), split_seqs(&mut dht, lens, d));
    if dh.len() < PAR_MIN_LEN {
        sg.into_iter().zip(sh).zip(base.iter()).for_each(run);
    } else {
        sg.into_par_iter().zip(sh.into_par_iter()).zip(base.par_iter()).for_each(run);
    }
    (dg, dht)
}

fn dropout_mask(len: usize, rng: &mut Rng, p: f32, row_of: &[Option<usize>], d: usize) -> Vec<f32> {
    let scale = 1.0 / (1.0 - p);
    let thr = p as f64 * 4294967296.0;
    let mut local = Rng((rng.next() * 4294967296.0) as u32);
    let mut mask = vec![0.0; len];
    for row in row_of {
        for j in 0..d {
            let r = local.next_u32() as f64;
            if let Some(cr) = row {
                if r >= thr {
                    mask[cr * d + j] = scale;
                }
            }
        }
    }
    mask
}

fn dropout(x: &mut [f32], rng: &mut Rng, p: f32, row_of: &[Option<usize>], d: usize) -> Vec<f32> {
    let mask = dropout_mask(x.len(), rng, p, row_of, d);
    x.iter_mut().zip(&mask).for_each(|(x, m)| *x *= m);
    mask
}

impl TransformerLM {
    pub fn new(cfg: Config, rng: &mut Rng) -> Self {
        let (d, ff, v) = (cfg.d, cfg.ff, cfg.v);
        let mut names = vec!["tokEmb".to_string()];
        let mut params: Params = vec![(0..v * d).map(|_| rng.randn(0.02)).collect()];
        let ws = 0.02 / (2.0 * cfg.l.max(1) as f64).sqrt();
        let mut idx: Vec<[usize; 9]> = Vec::with_capacity(cfg.l);
        for l in 0..cfg.l {
            let mut row = [0; 9];
            for k in 0..9 {
                let n = cfg.layer_len(k);
                let init: Vec<f32> = match k {
                    WZ | WH | W1 | W2 => (0..n).map(|_| rng.randn(ws)).collect(),
                    LN1W | LN2W => vec![1.0; n],
                    _ => vec![0.0; n],
                };
                let owner = cfg.owner(l, k);
                if owner < l {
                    row[k] = idx[owner][k];
                } else {
                    row[k] = params.len();
                    params.push(init);
                    names.push(format!("L{}.{}", l, LAYER_KEYS[k]));
                }
            }
            idx.push(row);
        }
        debug_assert!(ff > 0);
        names.push("lnfw".into());
        params.push(vec![1.0; d]);
        TransformerLM { cfg, names, params, idx }
    }

    pub fn count_params(&self) -> usize {
        self.params.iter().map(Vec::len).sum()
    }

    pub fn zero_grads(&self) -> Params {
        self.params.iter().map(|p| vec![0.0; p.len()]).collect()
    }

    fn lnfw(&self) -> &[f32] {
        &self.params[self.params.len() - 1]
    }

    fn p(&self, l: usize, k: usize) -> &[f32] {
        &self.params[self.idx[l][k]]
    }

    pub fn forward(&self, bt: &Batch, mut drop: Option<(&mut Rng, f32)>) -> ForwardCache {
        let (d, ff, t) = (self.cfg.d, self.cfg.ff, bt.t);
        let mut lens = Vec::with_capacity(bt.b);
        let mut row_of = vec![None; bt.b * t];
        let mut d_idx = Vec::new();
        for b in 0..bt.b {
            let len = (0..t).rev().find(|&i| bt.mask[b * t + i]).map_or(0, |i| i + 1);
            for i in 0..len {
                row_of[b * t + i] = Some(d_idx.len());
                d_idx.push(b * t + i);
            }
            lens.push(len);
        }
        let row_ids: Vec<usize> = d_idx.iter().map(|&i| bt.ids[i]).collect();
        let emb = &self.params[0];
        let mut x: Vec<f32> = row_ids.iter().flat_map(|&id| emb[id * d..(id + 1) * d].iter().copied()).collect();
        let mut layers = Vec::with_capacity(self.cfg.l);
        for l in 0..self.cfg.l {
            let (ln1o, r1) = ln_fwd(&x, self.p(l, LN1W));
            let mut g = mm(&ln1o, self.p(l, WZ), d, d);
            let bz = self.p(l, BZ);
            add_rows(&mut g, bz);
            let ht = mm(&ln1o, self.p(l, WH), d, d);
            let h = gru_fwd(&g, &ht, &lens, d);
            // Маска строится отдельно и применяется при сложении residual: копия h не нужна.
            let msk1 = match drop.as_mut() {
                Some((rng, p)) if *p > 0.0 => Some(dropout_mask(x.len(), rng, *p, &row_of, d)),
                _ => None,
            };
            let xa: Vec<f32> = match &msk1 {
                Some(m) => x.iter().zip(&h).zip(m).map(|((x, h), m)| x + h * m).collect(),
                None => x.iter().zip(&h).map(|(x, h)| x + h).collect(),
            };
            let (ln2o, r2) = ln_fwd(&xa, self.p(l, LN2W));
            let mut z = mm(&ln2o, self.p(l, W1), d, ff);
            let b1 = self.p(l, B1);
            add_rows(&mut z, b1);
            let square = |&v: &f32| if v > 0.0 { v * v } else { 0.0 };
            let a: Vec<f32> = if z.len() < PAR_MIN_LEN {
                z.iter().map(square).collect()
            } else {
                z.par_iter().map(square).collect()
            };
            let mut y = mm(&a, self.p(l, W2), ff, d);
            let b2 = self.p(l, B2);
            add_rows(&mut y, b2);
            let msk2 = match drop.as_mut() {
                Some((rng, p)) if *p > 0.0 => Some(dropout(&mut y, rng, *p, &row_of, d)),
                _ => None,
            };
            add_assign(&mut y, &xa);
            let x_in = std::mem::replace(&mut x, y);
            layers.push(LayerCache { x_in, r1, ln1o, g, ht, h, xa, r2, ln2o, z, a, msk1, msk2 });
        }
        let (hidden, rf) = ln_fwd(&x, self.lnfw());
        let (mut m_row, mut m_idx, mut hm) = (Vec::new(), Vec::new(), Vec::new());
        for (i, r) in row_of.iter().enumerate() {
            if let Some(r) = *r {
                if bt.mask[i] {
                    m_idx.push(i);
                    m_row.push(r);
                    hm.extend_from_slice(&hidden[r * d..(r + 1) * d]);
                }
            }
        }
        let logits = mm_abt(&hm, emb, self.cfg.v, d);
        ForwardCache { lens, row_ids, layers, lnf_in: x, rf, m_row, m_idx, hm, logits }
    }

    pub fn loss_and_grad(&self, c: &ForwardCache, targets: &[usize], ls: f32) -> (f32, Vec<f32>) {
        let v = self.cfg.v;
        let mut dl = vec![0.0f32; c.logits.len()];
        let row_loss = |((out, lg), &i): ((&mut [f32], &[f32]), &usize)| -> Option<f32> {
            if !lg.iter().fold(true, |ok, x| ok & x.is_finite()) {
                return None;
            }
            let mx = lane_max(lg);
            for (o, &x) in out.iter_mut().zip(lg) {
                *o = exp_neg(x - mx);
            }
            let sm = lane_sum(out, |e| e);
            let sum = lane_sum(lg, |x| x - mx);
            if !sm.is_finite() || sm <= 0.0 {
                out.fill(0.0);
                return None;
            }
            let (lsm, t) = (sm.ln(), targets[i]);
            let ls = ls.max(0.0);
            let loss = -((1.0 - ls) * (lg[t] - mx - lsm) + ls * (sum / v as f32 - lsm));
            let eps = ls / v as f32;
            out.iter_mut().for_each(|o| *o = *o / sm - eps);
            out[t] -= 1.0 - ls;
            Some(loss)
        };
        let losses: Vec<Option<f32>> = if c.logits.len() < PAR_MIN_LEN {
            dl.chunks_mut(v).zip(c.logits.chunks(v)).zip(c.m_idx.iter()).map(row_loss).collect()
        } else {
            dl.par_chunks_mut(v).zip(c.logits.par_chunks(v)).zip(c.m_idx.par_iter()).map(row_loss).collect()
        };
        let (mut loss, mut cnt) = (0.0, 0usize);
        for x in losses.into_iter().flatten() {
            loss += x;
            cnt += 1;
        }
        if cnt > 0 {
            let inv = 1.0 / cnt as f32;
            if dl.len() < PAR_MIN_LEN {
                dl.iter_mut().for_each(|x| *x *= inv);
            } else {
                dl.par_iter_mut().for_each(|x| *x *= inv);
            }
            loss /= cnt as f32;
        }
        (loss, dl)
    }

    pub fn backward(&self, c: &ForwardCache, dl: &[f32], grads: &mut Params) {
        let (d, ff, v) = (self.cfg.d, self.cfg.ff, self.cfg.v);
        let emb = &self.params[0];
        let t1m = mm(dl, emb, v, d);
        atb_acc(&mut grads[0], dl, v, &c.hm, d);
        let mut t1 = vec![0.0; c.lnf_in.len()];
        for (q, &r) in c.m_row.iter().enumerate() {
            t1[r * d..(r + 1) * d].copy_from_slice(&t1m[q * d..(q + 1) * d]);
        }
        let last = self.params.len() - 1;
        let mut dx = ln_bwd(&t1, &c.lnf_in, self.lnfw(), &c.rf, &mut grads[last]);
        // Один рабочий буфер под маскированный градиент на все слои.
        let mut masked = vec![0.0; dx.len()];
        for l in (0..self.cfg.l).rev() {
            let s = &c.layers[l];
            let id = self.idx[l];
            let dffn: &[f32] = match &s.msk2 {
                Some(m) => {
                    mul_into(&mut masked, &dx, m);
                    &masked
                }
                None => &dx,
            };
            let mut dz = mm_abt(dffn, self.p(l, W2), ff, d);
            atb_acc(&mut grads[id[W2]], &s.a, ff, dffn, d);
            add_cols(&mut grads[id[B2]], dffn);
            let gate = |(a, &z): (&mut f32, &f32)| *a = if z > 0.0 { *a * 2.0 * z } else { 0.0 };
            if dz.len() < PAR_MIN_LEN {
                dz.iter_mut().zip(s.z.iter()).for_each(gate);
            } else {
                dz.par_iter_mut().zip(s.z.par_iter()).for_each(gate);
            }
            let t2 = mm_abt(&dz, self.p(l, W1), d, ff);
            atb_acc(&mut grads[id[W1]], &s.ln2o, d, &dz, ff);
            add_cols(&mut grads[id[B1]], &dz);
            let t3 = ln_bwd(&t2, &s.xa, self.p(l, LN2W), &s.r2, &mut grads[id[LN2W]]);
            add_assign(&mut dx, &t3);
            let datt: &[f32] = match &s.msk1 {
                Some(m) => {
                    mul_into(&mut masked, &dx, m);
                    &masked
                }
                None => &dx,
            };
            let (dg, dht) = gru_bwd(datt, s, &c.lens, d);
            let mut t2 = mm_abt(&dg, self.p(l, WZ), d, d);
            // t2 += dht @ Wh^T прямо в тот же буфер (beta = 1).
            gemm(dht.len() / d, d, d, &dht, d, 1, self.p(l, WH), 1, d, 1.0, &mut t2);
            atb_acc(&mut grads[id[WZ]], &s.ln1o, d, &dg, d);
            atb_acc(&mut grads[id[WH]], &s.ln1o, d, &dht, d);
            add_cols(&mut grads[id[BZ]], &dg);
            let t3 = ln_bwd(&t2, &s.x_in, self.p(l, LN1W), &s.r1, &mut grads[id[LN1W]]);
            add_assign(&mut dx, &t3);
        }
        for (row, &tok) in dx.chunks(d).zip(&c.row_ids) {
            add_assign(&mut grads[0][tok * d..(tok + 1) * d], row);
        }
    }

    pub fn make_infer_cache(&self) -> InferCache {
        InferCache { h: vec![0.0; self.cfg.l * self.cfg.d], pos: 0, sc: InferScratch::default() }
    }

    pub fn infer_token(&self, st: &mut InferCache, id: usize, want_logits: bool) -> Option<Vec<f32>> {
        // Единственная аллокация на вызов после прогрева — возвращаемый вектор логитов.
        self.infer_into(st, id, want_logits).then(|| std::mem::take(&mut st.sc.logits))
    }

    /// Шаг инференса на рабочих буферах кэша; логиты остаются в st.sc.logits.
    fn infer_into(&self, st: &mut InferCache, id: usize, want_logits: bool) -> bool {
        let (d, ff) = (self.cfg.d, self.cfg.ff);
        let emb = &self.params[0];
        let InferCache { h, pos, sc } = st;
        let InferScratch { x, u, g, ht, z, y, logits } = sc;
        x.clear();
        x.extend_from_slice(&emb[id * d..(id + 1) * d]);
        u.resize(d, 0.0);
        g.resize(d, 0.0);
        ht.resize(d, 0.0);
        z.resize(ff, 0.0);
        y.resize(d, 0.0);
        for l in 0..self.cfg.l {
            norm_into(x, self.p(l, LN1W), u);
            vec_mat(u, self.p(l, WZ), g);
            vec_mat(u, self.p(l, WH), ht);
            let bz = self.p(l, BZ);
            let h = &mut h[l * d..(l + 1) * d];
            for c in 0..d {
                let gate = fast_sigmoid(g[c] + bz[c]);
                h[c] = (1.0 - gate) * h[c] + gate * ht[c];
                x[c] += h[c];
            }
            norm_into(x, self.p(l, LN2W), u);
            vec_mat(u, self.p(l, W1), z);
            z.iter_mut().zip(self.p(l, B1)).for_each(|(z, b)| {
                let r = *z + b;
                *z = if r > 0.0 { r * r } else { 0.0 };
            });
            vec_mat(z, self.p(l, W2), y);
            for ((x, y), b) in x.iter_mut().zip(y.iter()).zip(self.p(l, B2)) {
                *x += y + b;
            }
        }
        *pos += 1;
        if want_logits {
            norm_into(x, self.lnfw(), u);
            logits.resize(emb.len() / d, 0.0);
            vocab_logits_into(u, emb, logits);
        }
        want_logits
    }
}

/// Рабочие буферы infer_into; при клонировании кэша не копируются.
#[derive(Default)]
struct InferScratch {
    x: Vec<f32>,
    u: Vec<f32>,
    g: Vec<f32>,
    ht: Vec<f32>,
    z: Vec<f32>,
    y: Vec<f32>,
    logits: Vec<f32>,
}

pub struct InferCache {
    h: Vec<f32>,
    pub pos: usize,
    sc: InferScratch,
}

impl Clone for InferCache {
    fn clone(&self) -> Self {
        InferCache { h: self.h.clone(), pos: self.pos, sc: InferScratch::default() }
    }
}

#[derive(Serialize, Deserialize, Clone, Default, Debug)]
pub struct QaPair {
    pub q: String,
    pub a: String,
}

#[derive(Serialize, Deserialize, Clone, Default)]
#[serde(default, rename_all = "camelCase")]
pub struct TrainData {
    pub dataset: Vec<QaPair>,
    pub raw_text: String,
}

pub struct Batch {
    pub b: usize,
    pub t: usize,
    pub ids: Vec<usize>,
    pub targets: Vec<usize>,
    pub mask: Vec<bool>,
}

fn make_batch(seqs: &[&[usize]], t: usize) -> Batch {
    let b = seqs.len();
    let mut bt = Batch { b, t, ids: vec![PAD; b * t], targets: vec![PAD; b * t], mask: vec![false; b * t] };
    for (row, s) in seqs.iter().enumerate() {
        let len = s.len().saturating_sub(1).min(t);
        let sp = s.iter().position(|&x| x == SEP).unwrap_or(0);
        for i in 0..len {
            bt.ids[row * t + i] = s[i];
            bt.targets[row * t + i] = s[i + 1];
            bt.mask[row * t + i] = i >= sp;
        }
    }
    bt
}

fn sample_seqs<'a>(pools: &'a Pools, rng: &mut Rng) -> Vec<&'a [usize]> {
    pools.iter().map(|v| if v.len() > 1 { v[rng.below(v.len())].as_slice() } else { v[0].as_slice() }).collect()
}

fn split_raw(text: &str, pre: bool, max: usize) -> Vec<Vec<String>> {
    let text = text.replace("\r\n", "\n").replace('\r', "\n");
    let mut paras = vec![String::new()];
    for line in text.split('\n') {
        if line.trim().is_empty() {
            paras.push(String::new());
        } else if let Some(p) = paras.last_mut() {
            p.push_str(line);
            p.push('\n');
        }
    }
    let mut out = Vec::new();
    for para in paras {
        let t = if pre { preprocess(para.trim()) } else { para.trim().to_string() };
        if t.is_empty() {
            continue;
        }
        let c: Vec<char> = t.chars().collect();
        let mut pieces = Vec::new();
        let mut i = 0;
        while c.len() - i > max {
            let cut = (i + 1..=i + max).rev().find(|&j| c[j] == ' ' || c[j] == '\n').unwrap_or(i + max);
            pieces.push(c[i..cut].iter().collect());
            i = cut;
        }
        pieces.push(c[i..].iter().collect());
        out.push(pieces);
    }
    out
}

fn raw_tokens(bpe: &Bpe, text: &str, stop: &AtomicBool) -> Result<Vec<usize>, String> {
    let mut ids = Vec::new();
    for pieces in split_raw(text, bpe.pre, 400) {
        if stop.load(Ordering::Relaxed) {
            return Err("BPE stopped by user".into());
        }
        for piece in pieces {
            ids.extend(bpe.encode_piece(&piece, 0.0));
        }
        ids.push(EOS);
    }
    Ok(ids)
}

fn text_windows(ids: &[usize], t: usize) -> Vec<Vec<usize>> {
    let (len, stride) = (t + 1, (t / 2).max(1));
    let mut out = Vec::new();
    let mut i = 0;
    while i + 1 < ids.len() {
        out.push(ids[i..(i + len).min(ids.len())].to_vec());
        if i + len >= ids.len() {
            break;
        }
        i += stride;
    }
    out
}

fn strip_ci<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    let mut it = s.char_indices();
    for p in prefix.chars() {
        let (_, c) = it.next()?;
        if !c.to_lowercase().eq(p.to_lowercase()) {
            return None;
        }
    }
    Some(it.as_str())
}

fn lc_first(s: &str) -> String {
    let mut c = s.chars();
    match c.next() {
        Some(f) => f.to_lowercase().chain(c).collect(),
        None => String::new(),
    }
}

pub fn paraphrase_question(q: &str) -> Vec<String> {
    let clean = q.trim();
    let mut out: Vec<String> = Vec::new();
    let mut add = |s: String| {
        if s != clean && !out.contains(&s) {
            out.push(s);
        }
    };
    let take = |prefix: &str| -> Option<&str> {
        let rest = strip_ci(clean, prefix)?;
        if rest.is_empty() || rest.contains('\n') {
            return None;
        }
        let x = rest.trim_end_matches('?');
        Some(if x.is_empty() { "?" } else { x.trim() })
    };
    if let Some(x) = take("Что такое ") {
        add(format!("Расскажи про {x}"));
        add(format!("Объясни, что такое {x}"));
        add(format!("Дай определение: {x}"));
        add(format!("{x} — это что?"));
        add(format!("Что означает {x}?"));
        add(format!("Опиши {x}"));
        add(format!("Поясни, что такое {x}"));
    } else if let Some(x) = take("Что делает ") {
        add(format!("Как работает {x}?"));
        add(format!("Объясни работу {x}"));
        add(format!("Расскажи, что делает {x}"));
    } else if let Some(x) = take("Как работает ") {
        add(format!("Объясни, как работает {x}"));
        add(format!("Опиши работу {x}"));
        add(format!("Расскажи про работу {x}"));
    } else if let Some(x) = take("Почему ") {
        add(format!("Объясни, почему {x}"));
        add(format!("Расскажи, почему {x}"));
    }
    if clean.ends_with('?') {
        add(format!("Скажи, {}", lc_first(clean)));
        add(format!("Подскажи, {}", lc_first(clean)));
    }
    let mut hh = clean.encode_utf16().fold(2166136261u32, |h, c| (h ^ c as u32).wrapping_mul(16777619));
    let base = out.clone();
    for v in base {
        hh = (hh ^ (hh >> 15)).wrapping_mul(0x2c1b_3c6d);
        hh ^= hh >> 12;
        let s = format!("Пожалуйста, {}", lc_first(&v));
        if hh & 1 == 1 && s != clean && !out.contains(&s) {
            out.push(s);
        }
    }
    out
}

fn build_qa_pools(bpe: &Bpe, pairs: &[QaPair], max_len: usize, aug: bool, drop_p: f32, rng: &mut Rng) -> Pools {
    let mut pools = Vec::new();
    for p in pairs {
        let a = bpe.encode(&p.a, 0.0);
        let join = |mut q: Vec<usize>| {
            q.push(SEP);
            q.extend_from_slice(&a);
            q.push(EOS);
            q
        };
        let has_ans = |s: &[usize]| s.iter().position(|&x| x == SEP).map_or(false, |i| i + 1 < s.len());
        let mut vars = Vec::new();
        let mut push_cut = |mut s: Vec<usize>, vars: &mut Vec<Vec<usize>>| {
            s.truncate(max_len + 1);
            if has_ans(&s) {
                vars.push(s);
            }
        };
        push_cut(join(bpe.encode(&p.q, 0.0)), &mut vars);
        if aug {
            for q in paraphrase_question(&p.q).iter().take(3) {
                push_cut(join(bpe.encode(q, 0.0)), &mut vars);
            }
        }
        if drop_p > 0.0 {
            for _ in 0..4 + rng.below(3) {
                let s = join(bpe.encode(&p.q, drop_p));
                if s.len() <= max_len + 1 && has_ans(&s) {
                    vars.push(s);
                }
            }
        }
        if !vars.is_empty() {
            pools.push(vars);
        }
    }
    pools
}

#[derive(Serialize, Clone, Copy, Debug)]
pub struct EvalResult {
    pub loss: f32,
    pub acc: f32,
    pub ppl: f32,
}

fn batch_stats(m: &TransformerLM, bt: &Batch) -> (f32, usize, usize) {
    init_pool();
    let c = m.forward(bt, None);
    let v = m.cfg.v;
    let row = |(lg, &i): (&[f32], &usize)| -> (f32, bool) {
        let (mut mx, mut bi) = (f32::NEG_INFINITY, 0);
        for (v, &x) in lg.iter().enumerate() {
            if x.is_finite() && x > mx {
                mx = x;
                bi = v;
            }
        }
        let sum = lane_sum(lg, |x| if x.is_finite() { exp_neg(x - mx) } else { 0.0 });
        let t = bt.targets[i];
        let tl = if lg[t].is_finite() { lg[t] } else { f32::NEG_INFINITY };
        (-(tl - mx - sum.ln()), bi == t)
    };
    // Строки считаются параллельно, а складываются по порядку.
    let rows: Vec<(f32, bool)> = if c.logits.len() < PAR_MIN_LEN {
        c.logits.chunks(v).zip(c.m_idx.iter()).map(row).collect()
    } else {
        c.logits.par_chunks(v).zip(c.m_idx.par_iter()).map(row).collect()
    };
    let (mut loss, mut cor) = (0.0f32, 0usize);
    for (l, hit) in rows {
        loss += l;
        cor += hit as usize;
    }
    let n = c.m_idx.len();
    (if n > 0 { loss / n as f32 } else { f32::NAN }, cor, n)
}

fn run_eval(m: &TransformerLM, seqs: &[&[usize]], batch: usize) -> EvalResult {
    let (mut sum, mut en, mut cor, mut tot) = (0.0f64, 0, 0, 0);
    for chunk in seqs.chunks(batch.max(1)) {
        let (loss, c, n) = batch_stats(m, &make_batch(chunk, m.cfg.t));
        if loss.is_finite() {
            sum += loss as f64 * n as f64;
            en += n;
        }
        cor += c;
        tot += n;
    }
    let loss = if en > 0 { (sum / en as f64) as f32 } else { f32::NAN };
    let acc = if tot > 0 { cor as f32 / tot as f32 } else { 0.0 };
    EvalResult { loss, acc, ppl: if loss.is_finite() { loss.min(20.0).exp() } else { f32::NAN } }
}

pub fn eval_full(m: &TransformerLM, bpe: &Bpe, data: &TrainData, mode: &str, batch: usize) -> Result<EvalResult, String> {
    init_pool();
    let mut rng = Rng::new(42);
    let pools: Pools = if mode == "pre" {
        let ids = raw_tokens(bpe, &data.raw_text, &AtomicBool::new(false))?;
        text_windows(&ids, m.cfg.t).into_iter().map(|w| vec![w]).collect()
    } else {
        build_qa_pools(bpe, &data.dataset, m.cfg.t, false, 0.0, &mut rng)
    };
    if pools.is_empty() {
        return Err("Датасет пуст".into());
    }
    Ok(run_eval(m, &sample_seqs(&pools, &mut rng), batch))
}

#[derive(Serialize, Debug)]
#[serde(rename_all = "camelCase")]
pub struct AutoConfig {
    pub vocab: usize,
    pub d: usize,
    pub l: usize,
    pub t: usize,
    pub ff_mult: f64,
    pub dropout: f32,
    pub wd: f32,
    pub lr: f32,
    pub batch: usize,
    pub p95_chars: usize,
}

fn is_punct(c: char) -> bool {
    "!\"#%&'()*,-./:;?@[\\]_{}¡§«¶·»¿".contains(c)
        || matches!(c, '\u{2010}'..='\u{2027}' | '\u{2030}'..='\u{2043}' | '\u{2045}'..='\u{2051}' | '\u{2053}'..='\u{205E}' | '\u{3001}'..='\u{3003}' | '\u{3008}'..='\u{3011}')
}

pub fn auto_config(dataset: &[QaPair], pre: bool) -> Result<AutoConfig, String> {
    let n = dataset.len();
    if n == 0 {
        return Err("Датасет пуст — нечего анализировать".into());
    }
    let norm = |s: &str| if pre { preprocess(s) } else { s.to_string() };
    let mut chars = HashSet::new();
    let mut words = HashSet::new();
    let mut lens = Vec::with_capacity(n);
    for p in dataset {
        let (q, a) = (norm(&p.q), norm(&p.a));
        chars.extend(q.chars().chain(a.chars()));
        let qa = format!("{q} {a}");
        for w in qa.split(|c: char| c.is_whitespace() || is_punct(c)).filter(|w| !w.is_empty()) {
            words.insert(w.to_string());
        }
        lens.push(qa.chars().count());
    }
    let c = (chars.len() + N_SPECIAL) as f64;
    lens.sort_unstable();
    let p95 = lens[(n - 1).min((0.95 * n as f64) as usize)];
    let extra = (words.len() as f64 * 1.4).min((n as f64 * 6.0).max(80.0));
    let vocab = ((c + extra).min(1600.0).max((c + 10.0).max(40.0)) / 10.0).round() as usize * 10;
    let t = (((p95 as f64 / 2.2 + 4.0) / 8.0).ceil() * 8.0).clamp(16.0, 128.0) as usize;
    let (d, l, dropout, wd, lr, batch) = if n < 60 {
        (64, 2, 0.15, 0.04, 0.0008, (n / 4).clamp(2, 6))
    } else if n < 250 {
        (96, 3, 0.10, 0.03, 0.0006, 8)
    } else if n < 800 {
        (128, 4, 0.10, 0.03, 0.0005, 12)
    } else {
        (192, 4, 0.05, 0.02, 0.0004, 16)
    };
    Ok(AutoConfig { vocab, d, l, t, ff_mult: 3.0, dropout, wd, lr, batch, p95_chars: p95 })
}

#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(default, rename_all = "camelCase")]
pub struct FreezeParams {
    pub enabled: bool,
    pub immediately: bool,
    pub frac: f64,
    pub layers: String,
    pub groups: Vec<String>,
}

impl Default for FreezeParams {
    fn default() -> Self {
        FreezeParams { enabled: false, immediately: false, frac: 0.4, layers: "*".into(), groups: vec!["ffGate".into()] }
    }
}

fn freeze_plan(m: &TransformerLM, f: &FreezeParams) -> Vec<bool> {
    let layers: Option<HashSet<usize>> = (f.layers.trim() != "*").then(|| {
        f.layers.split(|c: char| c == ',' || c == ';' || c.is_whitespace()).filter_map(|x| x.parse().ok()).filter(|&x| x < m.cfg.l).collect()
    });
    m.names
        .iter()
        .map(|name| {
            let (layer, key) = match name.split_once('.') {
                Some((l, k)) => (l[1..].parse::<usize>().ok(), k),
                None => (None, name.as_str()),
            };
            let group = match key {
                "tokEmb" => "tokEmb",
                "Wz" | "bz" | "Wh" => "seqMix",
                "W1" | "b1" => "ffGate",
                "W2" | "b2" => "ffOut",
                _ => "norm",
            };
            f.enabled
                && f.groups.iter().any(|g| g == group)
                && match (layer, &layers) {
                    (Some(l), Some(set)) => set.contains(&l),
                    _ => true,
                }
        })
        .collect()
}

struct Lion {
    m: Params,
    dec: Vec<f32>,
    t: u64,
}

impl Lion {
    fn new(model: &TransformerLM, wd: f32) -> Self {
        let dec = model.names.iter().map(|n| {
            let leaf = n.rsplit('.').next().unwrap_or(n);
            if !NO_DECAY.contains(&leaf) && wd > 0.0 { wd } else { 0.0 }
        }).collect();
        Lion { m: model.zero_grads(), dec, t: 0 }
    }

    fn step(&mut self, params: &mut Params, grads: &Params, frozen: &[bool], lr: f32, scale: f32) -> usize {
        self.t += 1;
        let mut bad = 0;
        for i in 0..params.len() {
            if frozen[i] {
                continue;
            }
            let dec = self.dec[i];
            let update = |((p, m), &g): ((&mut f32, &mut f32), &f32)| -> usize {
                let g = g * scale;
                let s = LION_B1 * *m + (1.0 - LION_B1) * g;
                let u = if s > 0.0 { 1.0 } else if s < 0.0 { -1.0 } else { 0.0 };
                *m = LION_B2 * *m + (1.0 - LION_B2) * g;
                let nv = *p - lr * (u + dec * *p);
                if nv.is_finite() {
                    *p = nv;
                    0
                } else {
                    1
                }
            };
            let (w, mom, g) = (&mut params[i], &mut self.m[i], &grads[i]);
            bad += if w.len() < PAR_MIN_LEN {
                w.iter_mut().zip(mom.iter_mut()).zip(g.iter()).map(update).sum::<usize>()
            } else {
                w.par_iter_mut().zip(mom.par_iter_mut()).zip(g.par_iter()).with_min_len(512).map(update).sum::<usize>()
            };
        }
        bad
    }
}

fn sanitize(grads: &mut Params, frozen: &[bool], max_norm: f32, valid: usize) -> (usize, usize, f32, f32) {
    let (mut bad, mut total, mut sq) = (0, 0, 0.0f64);
    for (g, &f) in grads.iter_mut().zip(frozen) {
        if f {
            continue;
        }
        total += g.len();
        let mut acc = [0.0f64; 8];
        let mut nans = [0u32; 8];
        let mut chunks = g.chunks_exact_mut(8);
        for c in &mut chunks {
            for i in 0..8 {
                let ok = c[i].is_finite();
                let x = if ok { c[i] } else { 0.0 };
                c[i] = x;
                acc[i] += x as f64 * x as f64;
                nans[i] += !ok as u32;
            }
        }
        for x in chunks.into_remainder() {
            if x.is_finite() {
                sq += (*x as f64).powi(2);
            } else {
                bad += 1;
                *x = 0.0;
            }
        }
        sq += acc.iter().sum::<f64>();
        bad += nans.iter().map(|&n| n as usize).sum::<usize>();
    }
    let v = valid.max(1) as f32;
    let norm = sq.sqrt() as f32 / v;
    let mut scale = 1.0 / v;
    if max_norm > 0.0 && norm > max_norm {
        scale *= max_norm / norm;
    }
    (bad, total, norm, scale)
}

fn lr_at(sched: &str, step: usize, total: usize, warmup: usize, base: f32) -> f32 {
    if sched != "const" && step < warmup {
        return base * (step + 1) as f32 / warmup.max(1) as f32;
    }
    match sched {
        "cosine" => {
            let p = ((step as f64 - warmup as f64) / total.saturating_sub(warmup).max(1) as f64).clamp(0.0, 1.0);
            base * 0.5 * (1.0 + (std::f64::consts::PI * p).cos()) as f32
        }
        "wsd" => {
            let ds = (total as f64 * 0.8).floor() as usize;
            if step < ds {
                return base;
            }
            let p = ((step - ds) as f64 / total.saturating_sub(ds).max(1) as f64).clamp(0.0, 1.0);
            base * (1.0 - p.sqrt()).max(0.02) as f32
        }
        _ => base,
    }
}

#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(default, rename_all = "camelCase")]
pub struct TrainParams {
    pub mode: String,
    pub d: usize,
    pub l: usize,
    pub t: usize,
    pub ff_mult: f64,
    pub vocab: usize,
    pub share_layers: bool,
    pub unique_layers: usize,
    pub epochs: usize,
    pub shards: usize,
    pub batch: usize,
    pub grad_accum: usize,
    pub lr: f32,
    pub grad_clip: f32,
    pub wd: f32,
    pub sched: String,
    pub dropout: f32,
    pub bpe_dropout: bool,
    pub bpe_dropout_p: f32,
    pub label_smoothing: f32,
    pub ema_decay: f64,
    pub seed: u32,
    pub eval_every: usize,
    pub eval_max: usize,
    pub warmup: f64,
    pub val_split: bool,
    pub val_frac: f64,
    pub patience: usize,
    pub early_stopping: bool,
    pub continue_training: bool,
    pub augment: bool,
    pub preprocess: bool,
    pub no_limits: bool,
    pub freeze: FreezeParams,
    pub use_gpu: bool,
}

impl Default for TrainParams {
    fn default() -> Self {
        TrainParams {
            mode: "qa".into(), d: 64, l: 2, t: 48, ff_mult: 3.0, vocab: 220, share_layers: false, unique_layers: 1,
            epochs: 200, shards: 1, batch: 6, grad_accum: 1, lr: 0.0006, grad_clip: 1.0, wd: 0.03, sched: "wsd".into(),
            dropout: 0.1, bpe_dropout: false, bpe_dropout_p: 0.1, label_smoothing: 0.0, ema_decay: 0.99, seed: 42,
            eval_every: 8, eval_max: 0, warmup: 0.1, val_split: true, val_frac: 0.1, patience: 12, early_stopping: true,
            continue_training: true, augment: false, preprocess: false, no_limits: false, freeze: FreezeParams::default(),
            use_gpu: false,
        }
    }
}

impl TrainParams {
    fn sanitized(&self) -> Result<Self, String> {
        let mut p = self.clone();
        p.grad_accum = p.grad_accum.max(1);
        p.eval_every = p.eval_every.max(1);
        p.shards = p.shards.max(1);
        p.patience = p.patience.max(1);
        let ff = (p.ff_mult * p.d as f64).round();
        if p.no_limits {
            if [p.d, p.l, p.t, p.vocab, p.epochs, p.batch].contains(&0) || ff < 1.0 {
                return Err("Размеры, эпохи и batch должны быть целыми числами от 1".into());
            }
            if p.t < 2 {
                return Err("Макс. длина должна быть не меньше 2".into());
            }
            if !p.lr.is_finite() {
                return Err("Learning rate должен быть числом".into());
            }
            if !(p.dropout < 1.0) {
                return Err("Dropout должен быть меньше 1".into());
            }
            return Ok(p);
        }
        p.label_smoothing = p.label_smoothing.max(0.0).min(0.3);
        p.bpe_dropout_p = p.bpe_dropout_p.max(0.01).min(0.5);
        p.warmup = p.warmup.max(0.01).min(0.5);
        p.freeze.frac = p.freeze.frac.max(0.1).min(0.9);
        p.val_frac = p.val_frac.max(0.02).min(0.4);
        p.dropout = p.dropout.max(0.0).min(0.5);
        p.ema_decay = p.ema_decay.max(0.0).min(0.9999);
        let check = |ok: bool, msg: &str| if ok { Ok(()) } else { Err(format!("Некорректный конфиг: {msg}")) };
        check((8..=1024).contains(&p.d), "Embed dim должен быть в диапазоне 8..1024")?;
        check((1..=16).contains(&p.l), "Num Layers должен быть в диапазоне 1..16")?;
        check((8..=2048).contains(&p.t), "Макс. длина контекста должна быть в диапазоне 8..2048")?;
        check(ff >= 4.0, "FFN-размер слишком мал (увеличьте множитель)")?;
        check(p.vocab >= N_SPECIAL + 2, "Словарь BPE слишком мал")?;
        check((1..=256).contains(&p.batch), "Batch size должен быть в диапазоне 1..256")?;
        check(p.grad_accum <= 64, "Grad accum должен быть в диапазоне 1..64")?;
        check(p.lr > 0.0 && p.lr < 1.0, "Learning rate должен быть в интервале (0, 1)")?;
        check(p.epochs >= 1, "Число эпох должно быть ≥ 1")?;
        Ok(p)
    }
}

#[derive(Default)]
pub struct TrainControl {
    pub stop: AtomicBool,
    pub pause: AtomicBool,
    pub freeze: Mutex<Option<FreezeParams>>,
}

#[derive(Serialize, Clone, Default, Debug)]
#[serde(rename_all = "camelCase")]
pub struct Progress {
    pub stage: String,
    pub epoch: usize,
    pub epochs: usize,
    pub step: usize,
    pub total_steps: usize,
    pub loss: f32,
    pub ema: f32,
    pub lr: f32,
    pub grad_norm: f32,
    pub tokens: usize,
    pub part: usize,
    pub parts: usize,
    pub eval: Option<EvalResult>,
    pub best: Option<f32>,
    pub split: bool,
    pub frozen: usize,
    pub device: String,
}

pub struct ModelState {
    pub model: TransformerLM,
    pub bpe: Bpe,
    pub opt_m: Vec<f32>,
    pub opt_t: u64,
    pub last_loss: Option<f32>,
}

fn build_bpe(data: &TrainData, p: &TrainParams, ctl: &TrainControl, rng: &mut Rng, cb: &mut dyn FnMut(Progress)) -> Result<Bpe, String> {
    const BUDGET: usize = 8_000_000;
    let mut chunks: Vec<String> = split_raw(&data.raw_text, p.preprocess, 400).into_iter().flatten().collect();
    rng.shuffle(&mut chunks);
    let mut all = Vec::new();
    let mut seen = HashSet::new();
    let mut note = |s: &str| {
        for c in s.chars() {
            if seen.insert(c) {
                all.push(c);
            }
        }
    };
    let mut qa_total = 0;
    for x in &data.dataset {
        qa_total += x.q.chars().count() + x.a.chars().count();
        note(&x.q);
        note(&x.a);
    }
    chunks.iter().for_each(|c| note(c));
    let raw_budget = BUDGET - qa_total.min(BUDGET / 2);
    let mut texts = Vec::new();
    let mut raw_used = 0;
    for c in chunks {
        if raw_used >= raw_budget {
            break;
        }
        raw_used += c.chars().count();
        texts.push(c);
    }
    let mut qa: Vec<&QaPair> = data.dataset.iter().collect();
    rng.shuffle(&mut qa);
    let mut qa_used = 0;
    for x in qa {
        if qa_used >= BUDGET.saturating_sub(raw_used) {
            break;
        }
        qa_used += x.q.chars().count() + x.a.chars().count();
        texts.push(x.q.clone());
        texts.push(x.a.clone());
    }
    texts.push(all.into_iter().collect());
    Bpe::train_with(&texts, p.vocab, p.preprocess, |done, total| {
        cb(Progress { stage: "bpe".into(), step: done, total_steps: total, device: "CPU (NEON)".into(), ..Default::default() });
        !ctl.stop.load(Ordering::Relaxed)
    })
}

/// Создаёт GPU-тренер и переносит в него сохранённое состояние оптимизатора.
fn init_gpu(model: &TransformerLM, wd: f32, ema_decay: f64, saved: Option<&ModelState>) -> Result<GpuTrainer, String> {
    let mut gpu_trainer = GpuTrainer::new(model, wd, ema_decay)?;
    if let Some(s) = saved {
        gpu_trainer.restore_opt(&s.opt_m, s.opt_t);
    }
    Ok(gpu_trainer)
}

pub fn train(
    data: &TrainData,
    params: &TrainParams,
    prev: Option<&ModelState>,
    ctl: &TrainControl,
    mut cb: impl FnMut(Progress),
) -> Result<ModelState, String> {
    init_pool();
    let p = params.sanitized()?;
    let is_pre = p.mode == "pre";
    if is_pre && data.raw_text.trim().is_empty() {
        return Err("Нет обычного текста — добавьте его на вкладке «Данные»".into());
    }
    if !is_pre && data.dataset.is_empty() {
        return Err("Датасет пуст!".into());
    }
    let stopped = || ctl.stop.load(Ordering::Relaxed);
    let mut rng = Rng::new(p.seed);
    let prev_tok = prev.filter(|_| p.continue_training);
    let bpe = match prev_tok {
        Some(s) => s.bpe.clone(),
        None => build_bpe(data, &p, ctl, &mut rng, &mut cb)?,
    };
    if stopped() {
        return Err("Остановлено до начала обучения".into());
    }
    let mut cfg = Config {
        d: p.d,
        l: p.l,
        t: p.t,
        v: bpe.vocab_size(),
        ff: (p.ff_mult * p.d as f64).round() as usize,
        ff_mult: p.ff_mult,
        share_layers: p.share_layers,
        unique_layers: if p.share_layers { p.unique_layers.min(p.l).max(1) } else { p.l },
        pre: bpe.pre,
    };
    let drop_p = if p.bpe_dropout && !is_pre { p.bpe_dropout_p } else { 0.0 };
    let aug = p.augment && !is_pre;

    let mut windows: Vec<Vec<usize>> = Vec::new();
    let (mut train_idx, val_idx, eval_idx, split): (Vec<usize>, Vec<usize>, Vec<usize>, bool);
    if is_pre {
        let ids = raw_tokens(&bpe, &data.raw_text, &ctl.stop)?;
        let n_val = (ids.len() as f64 * p.val_frac) as usize;
        let tr = text_windows(&ids[..ids.len() - n_val], cfg.t);
        let va = text_windows(&ids[ids.len() - n_val..], cfg.t);
        split = p.val_split && va.len() >= 4 && tr.len() >= 8;
        let n_train = if split {
            let n = tr.len();
            windows = tr;
            windows.extend(va);
            n
        } else {
            windows = text_windows(&ids, cfg.t);
            windows.len()
        };
        train_idx = (0..n_train).collect();
        rng.shuffle(&mut train_idx);
        val_idx = (n_train..windows.len()).collect();
        eval_idx = if split { Vec::new() } else { (0..windows.len()).collect() };
    } else {
        let mut order: Vec<usize> = (0..data.dataset.len()).collect();
        rng.shuffle(&mut order);
        let n_val = (order.len() as f64 * p.val_frac).round() as usize;
        split = p.val_split && n_val >= 4 && order.len().saturating_sub(n_val) >= 8;
        if split {
            val_idx = order[..n_val].to_vec();
            train_idx = order[n_val..].to_vec();
            eval_idx = Vec::new();
        } else {
            val_idx = Vec::new();
            train_idx = order.clone();
            eval_idx = order;
        }
    }
    let req_t = cfg.t;
    let make_pools = |ids: &[usize], aug: bool, drop_p: f32, rng: &mut Rng| -> Pools {
        if is_pre {
            ids.iter().map(|&i| vec![windows[i].clone()]).collect()
        } else {
            let pairs: Vec<QaPair> = ids.iter().map(|&i| data.dataset[i].clone()).collect();
            build_qa_pools(&bpe, &pairs, req_t, aug, drop_p, rng)
        }
    };

    let shards = p.shards.min(train_idx.len().max(1));
    let parts: Vec<&[usize]> = (0..shards)
        .map(|s| &train_idx[s * train_idx.len() / shards..(s + 1) * train_idx.len() / shards])
        .collect();
    let mut valid_counts = Vec::new();
    let mut max_seq = 0;
    // Без BPE-dropout пулы не зависят от RNG и эпохи: строим один раз.
    let cacheable = !is_pre && drop_p == 0.0;
    let mut pool_cache: Vec<Pools> = Vec::new();
    for part in &parts {
        let pl = make_pools(part, aug, drop_p, &mut rng);
        valid_counts.push(pl.len());
        max_seq = pl.iter().flatten().map(|q| q.len().saturating_sub(1)).fold(max_seq, usize::max);
        if cacheable {
            pool_cache.push(pl);
        }
    }
    if valid_counts.iter().sum::<usize>() == 0 {
        return Err("Нет валидных последовательностей".into());
    }
    if !p.no_limits {
        cfg.t = cfg.t.min(max_seq.max(8));
    }
    let mut eval_pools = if split { make_pools(&val_idx, false, 0.0, &mut rng) } else { make_pools(&eval_idx, aug, 0.0, &mut rng) };
    if p.eval_max > 0 {
        eval_pools.truncate(p.eval_max);
    }

    let reuse = prev_tok.filter(|s| {
        let c = &s.model.cfg;
        c.d == cfg.d && c.l == cfg.l && c.ff == cfg.ff && c.v == cfg.v && c.share_layers == cfg.share_layers && c.unique_count() == cfg.unique_count()
    });
    let mut model = match reuse {
        Some(s) => {
            cfg.t = cfg.t.max(s.model.cfg.t.min(p.t));
            let mut m = s.model.clone();
            m.cfg = cfg.clone();
            m
        }
        None => TransformerLM::new(cfg.clone(), &mut rng),
    };
    let mut opt = Lion::new(&model, p.wd);
    let saved = reuse.filter(|s| s.opt_m.len() == model.count_params());
    if let Some(s) = saved {
        let mut o = 0;
        for m in opt.m.iter_mut() {
            let n = m.len();
            m.copy_from_slice(&s.opt_m[o..o + n]);
            o += n;
        }
        opt.t = s.opt_t;
    }

    let mut device = "CPU (NEON)";
    let mut gpu = None;
    if p.use_gpu {
        match init_gpu(&model, p.wd, p.ema_decay, saved) {
            Ok(gpu_trainer) => {
                gpu = Some(gpu_trainer);
                device = "GPU (Vulkan)";
            }
            Err(e) => {
                eprintln!("GPU недоступен, обучение на CPU: {e}");
                device = "CPU (fallback)";
            }
        }
    }

    let (batch, accum, t) = (p.batch, p.grad_accum, cfg.t);
    let group = batch * accum;
    let total: usize = p.epochs * valid_counts.iter().map(|&n| ((n + group - 1) / group).max(1)).sum::<usize>();
    let warmup = total.min(((total as f64 * p.warmup) as usize).max(10));
    let mut fz = p.freeze.clone();
    let mut plan = freeze_plan(&model, &fz);
    let none = vec![false; model.params.len()];
    let mut base_lr = p.lr;
    // На GPU тень EMA хранится внутри GpuTrainer.
    let mut ema_w = (p.ema_decay > 0.0 && gpu.is_none()).then(|| model.params.clone());
    let mut ema_t = 0u64;
    let (mut best, mut best_w, mut since) = (f32::INFINITY, None::<Params>, 0);
    let (mut step, mut tokens, mut ema_loss) = (0, 0, None::<f32>);

    'train: for ep in 0..p.epochs {
        if stopped() {
            break;
        }
        for (pi, part) in parts.iter().enumerate() {
            while ctl.pause.load(Ordering::Relaxed) && !stopped() {
                std::thread::sleep(std::time::Duration::from_millis(120));
            }
            if stopped() {
                break;
            }
            let fresh;
            let mut seqs: Vec<&[usize]> = if is_pre {
                // По одному варианту на окно: берём ссылки без копирования.
                part.iter().map(|&i| windows[i].as_slice()).collect()
            } else {
                let pools = match pool_cache.get(pi) {
                    Some(cached) => cached,
                    None => {
                        fresh = make_pools(part, aug, drop_p, &mut rng);
                        &fresh
                    }
                };
                sample_seqs(pools, &mut rng)
            };
            rng.shuffle(&mut seqs);
            for chunk in seqs.chunks(group) {
                while ctl.pause.load(Ordering::Relaxed) && !stopped() {
                    std::thread::sleep(std::time::Duration::from_millis(120));
                }
                if stopped() {
                    break;
                }
                if let Some(mut new) = ctl.freeze.lock().ok().and_then(|mut g| g.take()) {
                    new.frac = if p.no_limits { new.frac } else { new.frac.max(0.1).min(0.9) };
                    fz = new;
                    plan = freeze_plan(&model, &fz);
                }
                let freeze_at = if fz.immediately { 0 } else { (total as f64 * fz.frac) as usize };
                let frozen: &[bool] = if fz.enabled && step >= freeze_at { &plan } else { &none };
                let lr = lr_at(&p.sched, step, total, warmup, base_lr);
                // None — шаг пропущен; иначе (loss, grad_norm, токены, rejected).
                let outcome = match gpu.as_mut() {
                    Some(gpu_trainer) => {
                        let micro_batches: Vec<Batch> = chunk.chunks(batch).map(|micro| make_batch(micro, t)).collect();
                        let toks: usize = micro_batches.iter().map(|bt| bt.b * t).sum();
                        let step_seed = (rng.next() * 4294967296.0) as u32;
                        let (mean_loss, norm, rejected) = gpu_trainer.train_group(
                            &micro_batches, lr, p.grad_clip, p.dropout, p.label_smoothing, frozen, step_seed,
                        )?;
                        (!mean_loss.is_nan()).then_some((mean_loss, norm, toks, rejected))
                    }
                    None => {
                        let mut grads = model.zero_grads();
                        let (mut sum, mut valid, mut toks) = (0.0, 0, 0);
                        for micro in chunk.chunks(batch) {
                            let bt = make_batch(micro, t);
                            let cache = model.forward(&bt, Some((&mut rng, p.dropout)));
                            let (loss, dl) = model.loss_and_grad(&cache, &bt.targets, p.label_smoothing);
                            if !loss.is_finite() {
                                continue;
                            }
                            model.backward(&cache, &dl, &mut grads);
                            sum += loss;
                            valid += 1;
                            toks += bt.b * t;
                        }
                        if valid == 0 {
                            None
                        } else {
                            let (bad, count, norm, scale) = sanitize(&mut grads, frozen, p.grad_clip, valid);
                            if bad * 2 > count {
                                None
                            } else {
                                let rejected = opt.step(&mut model.params, &grads, frozen, lr, scale) > 0;
                                Some((sum / valid as f32, norm, toks, rejected))
                            }
                        }
                    }
                };
                step += 1;
                let Some((loss, norm, toks, rejected)) = outcome else {
                    continue;
                };
                if rejected {
                    base_lr = (base_lr * 0.5).max(1e-5);
                }
                let ema = ema_loss.map_or(loss, |e| e * 0.9 + loss * 0.1);
                ema_loss = Some(ema);
                tokens += toks;
                if !rejected && p.ema_decay > 0.0 {
                    ema_t += 1;
                    if let Some(shadow) = ema_w.as_mut() {
                        let a = 1.0 - p.ema_decay.min((1.0 + ema_t as f64) / (10.0 + ema_t as f64)) as f32;
                        for (e, w) in shadow.iter_mut().zip(&model.params) {
                            e.iter_mut().zip(w).for_each(|(e, w)| *e += a * (w - *e));
                        }
                    }
                }
                if step % 5 == 0 || step == 1 || step == total {
                    cb(Progress {
                        stage: "train".into(), epoch: ep + 1, epochs: p.epochs, step, total_steps: total, loss, ema, lr,
                        grad_norm: norm, tokens, part: pi + 1, parts: shards, split,
                        best: best.is_finite().then_some(best),
                        frozen: frozen.iter().zip(&model.params).filter(|x| *x.0).map(|x| x.1.len()).sum(),
                        device: device.into(),
                        ..Default::default()
                    });
                }
            }
        }
        if (ep + 1) % p.eval_every == 0 || ep + 1 == p.epochs {
            if let Some(gpu_trainer) = gpu.as_mut() {
                gpu_trainer.sync_to_model(&mut model, ema_t > 0)?;
            }
            let mut raw = None;
            if let Some(shadow) = ema_w.as_ref().filter(|_| ema_t > 0) {
                raw = Some(std::mem::replace(&mut model.params, shadow.clone()));
            }
            let r = run_eval(&model, &sample_seqs(&eval_pools, &mut rng), batch);
            if r.loss < best - 1e-4 {
                best = r.loss;
                best_w = Some(model.params.clone());
                since = 0;
            } else {
                since += 1;
            }
            if let Some(w) = raw {
                model.params = w;
            }
            cb(Progress {
                stage: "eval".into(), epoch: ep + 1, epochs: p.epochs, step, total_steps: total,
                ema: ema_loss.unwrap_or(0.0), tokens, parts: shards, split, eval: Some(r),
                best: best.is_finite().then_some(best), device: device.into(), ..Default::default()
            });
            if p.early_stopping && since >= p.patience {
                break 'train;
            }
        }
    }
    let (opt_m, opt_t) = match gpu.as_mut() {
        Some(gpu_trainer) => {
            gpu_trainer.sync_to_model(&mut model, false)?;
            let (m, t) = gpu_trainer.export_opt()?;
            if t > 0 { (m, t) } else { (Vec::new(), 0) }
        }
        None if opt.t > 0 => (opt.m.concat(), opt.t),
        None => (Vec::new(), 0),
    };
    if let Some(w) = best_w {
        model.params = w;
    }
    Ok(ModelState { model, bpe, opt_m, opt_t, last_loss: best.is_finite().then_some(best) })
}

#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(default, rename_all = "camelCase")]
pub struct GenParams {
    pub mode: String,
    pub max_new: usize,
    pub temp: f32,
    pub top_p: f32,
    pub rep_penalty: f32,
    pub beam_width: usize,
    pub ngram_block: bool,
    pub seed: u32,
    pub no_limits: bool,
}

impl Default for GenParams {
    fn default() -> Self {
        GenParams { mode: "greedy".into(), max_new: 40, temp: 0.8, top_p: 0.9, rep_penalty: 1.3, beam_width: 3, ngram_block: false, seed: 42, no_limits: false }
    }
}

#[derive(Serialize, Debug)]
#[serde(rename_all = "camelCase")]
pub struct Generation {
    pub text: String,
    pub ids: Vec<usize>,
    pub prompt_len: usize,
}

fn clean_logits(l: &mut [f32]) {
    l.iter_mut().for_each(|x| {
        if !x.is_finite() {
            *x = -1e9;
        }
    });
}

fn mask_forbidden(l: &mut [f32]) {
    for i in [PAD, UNK, BOS, SEP] {
        l[i] = -1e30;
    }
}

/// Индексы k наибольших значений по убыванию; при равенстве раньше меньший индекс.
fn top_k(v: &[f32], k: usize) -> Vec<usize> {
    let order = |a: &usize, b: &usize| v[*b].total_cmp(&v[*a]).then(a.cmp(b));
    let mut idx: Vec<usize> = (0..v.len()).collect();
    if k > 0 && k < idx.len() {
        idx.select_nth_unstable_by(k - 1, order);
    }
    idx.truncate(k);
    idx.sort_unstable_by(order);
    idx
}

fn top_p_sample(logits: &[f32], temp: f32, top_p: f32, rng: &mut Rng) -> Option<usize> {
    let sc: Vec<f32> = logits.iter().map(|x| x / temp).collect();
    let mx = sc.iter().copied().fold(-1e9, f32::max);
    if !mx.is_finite() {
        return None;
    }
    let ex: Vec<f64> = sc.iter().map(|&x| ((x - mx) as f64).exp()).collect();
    let sum: f64 = ex.iter().sum();
    if !sum.is_finite() || sum <= 0.0 {
        return None;
    }
    // Сортируется только префикс (32, 64, 128…), пока не набрана масса top_p.
    // Тай-брейк по индексу повторяет порядок стабильной сортировки.
    let order = |a: &usize, b: &usize| sc[*b].total_cmp(&sc[*a]).then(a.cmp(b));
    let mut idx: Vec<usize> = (0..sc.len()).collect();
    let (mut acc, mut keep, mut sorted) = (0.0, 0, 0);
    while keep < idx.len() {
        if keep == sorted {
            let rest = &mut idx[sorted..];
            let take = sorted.max(32).min(rest.len());
            if take < rest.len() {
                rest.select_nth_unstable_by(take - 1, order);
            }
            rest[..take].sort_unstable_by(order);
            sorted += take;
        }
        acc += ex[idx[keep]] / sum;
        keep += 1;
        if acc >= top_p as f64 {
            break;
        }
    }
    let r = rng.next() * idx[..keep].iter().map(|&i| ex[i]).sum::<f64>();
    let mut c = 0.0;
    for &i in &idx[..keep] {
        c += ex[i];
        if r <= c {
            return Some(i);
        }
    }
    Some(idx[0])
}

type Trigrams = HashMap<(usize, usize), HashSet<usize>>;

fn pick_next(l: &mut [f32], g: &GenParams, ids: &[usize], seen: &HashSet<usize>, tri: &Trigrams, no_eos: bool, rng: &mut Rng) -> Option<usize> {
    clean_logits(l);
    if g.rep_penalty != 1.0 && g.rep_penalty > 0.0 {
        for &id in seen.iter().filter(|&&id| id != EOS) {
            l[id] = if l[id] > 0.0 { l[id] / g.rep_penalty } else { l[id] * g.rep_penalty };
        }
    }
    if g.ngram_block && ids.len() >= 2 {
        let len = l.len();
        if let Some(bn) = tri.get(&(ids[ids.len() - 2], ids[ids.len() - 1])) {
            for &v in bn.iter().filter(|&&v| v >= N_SPECIAL && v < len) {
                l[v] = -1e9;
            }
        }
    }
    mask_forbidden(l);
    if no_eos {
        l[EOS] = -1e30;
    }
    let (mut m, mut next) = (-1e30f32, EOS);
    for (i, &x) in l.iter().enumerate().skip(N_SPECIAL) {
        if x > m {
            m = x;
            next = i;
        }
    }
    let max_allowed = if no_eos { m } else { m.max(l[EOS]) };
    if max_allowed <= -1e29 {
        return Some(EOS);
    }
    if g.mode == "greedy" || !(g.temp > 0.0) {
        return Some(if !no_eos && l[EOS] > m { EOS } else { next });
    }
    top_p_sample(l, g.temp.max(1e-4), g.top_p, rng)
}

struct Beam {
    ids: Vec<usize>,
    score: f32,
    cache: InferCache,
    logits: Vec<f32>,
}

fn norm_score(b: &Beam) -> f32 {
    len_norm(b.score, b.ids.len())
}

fn len_norm(score: f32, len: usize) -> f32 {
    score / (len.max(1) as f32).powf(0.7)
}

/// Оставляет первый из лучших: то же, что стабильная сортировка по убыванию и взятие головы.
fn keep_best(best: &mut Option<Beam>, b: Beam) {
    if best.as_ref().map_or(true, |a| norm_score(&b).total_cmp(&norm_score(a)).is_gt()) {
        *best = Some(b);
    }
}

fn beam_search(m: &TransformerLM, prompt: &[usize], max_new: usize, width: usize) -> Vec<usize> {
    init_pool();
    let mut cache = m.make_infer_cache();
    let mut logits = Vec::new();
    for (i, &id) in prompt.iter().enumerate() {
        if let Some(l) = m.infer_token(&mut cache, id, i + 1 == prompt.len()) {
            logits = l;
        }
    }
    let mut beams = vec![Beam { ids: prompt.to_vec(), score: 0.0, cache, logits }];
    let mut best: Option<Beam> = None;
    for s in 0..max_new {
        if beams.is_empty() {
            break;
        }
        // Кандидат — (родитель, токен, score); ids и кэш создаются только для выживших.
        let mut cands: Vec<(usize, usize, f32)> = Vec::new();
        let mut parents: Vec<Beam> = Vec::new();
        for mut bm in std::mem::take(&mut beams) {
            if bm.cache.pos >= m.cfg.t {
                keep_best(&mut best, bm);
                continue;
            }
            let lp = &mut bm.logits;
            clean_logits(lp);
            mask_forbidden(lp);
            if s == 0 {
                lp[EOS] = -1e30;
            }
            let mx = lp.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let lsm = lp.iter().map(|x| (x - mx).exp()).sum::<f32>().ln();
            lp.iter_mut().for_each(|x| *x = *x - mx - lsm);
            for v in top_k(lp, width) {
                let score = bm.score + lp[v];
                if v == EOS || bm.ids.len() + 1 >= m.cfg.t {
                    let mut ids = bm.ids.clone();
                    ids.push(v);
                    keep_best(&mut best, Beam { ids, score, cache: m.make_infer_cache(), logits: Vec::new() });
                } else {
                    cands.push((parents.len(), v, score));
                }
            }
            parents.push(bm);
        }
        cands.sort_by(|a, b| {
            len_norm(b.2, parents[b.0].ids.len() + 1).total_cmp(&len_norm(a.2, parents[a.0].ids.len() + 1))
        });
        cands.truncate(width);
        let expand = |(par, tok, score): (usize, usize, f32)| {
            let parent = &parents[par];
            let mut ids = Vec::with_capacity(parent.ids.len() + 1);
            ids.extend_from_slice(&parent.ids);
            ids.push(tok);
            let mut cache = parent.cache.clone();
            let logits = if s + 1 < max_new {
                m.infer_token(&mut cache, tok, true).unwrap_or_default()
            } else {
                Vec::new()
            };
            Beam { ids, score, cache, logits }
        };
        // Лучи независимы: считаются параллельно, порядок результата сохраняется.
        beams = if cands.len() > 1 {
            cands.into_par_iter().map(expand).collect()
        } else {
            cands.into_iter().map(expand).collect()
        };
    }
    for b in beams {
        keep_best(&mut best, b);
    }
    best.map_or_else(|| prompt.to_vec(), |b| b.ids)
}

pub fn generate(m: &TransformerLM, bpe: &Bpe, question: &str, params: &GenParams) -> Generation {
    let mut g = params.clone();
    if !g.no_limits {
        g.max_new = g.max_new.clamp(1, 2048);
        g.temp = g.temp.max(0.1).min(2.0);
        g.top_p = g.top_p.max(0.1).min(1.0);
        g.rep_penalty = g.rep_penalty.max(1.0).min(2.0);
        g.beam_width = g.beam_width.clamp(1, 8);
    }
    let mut prompt = bpe.encode(question, 0.0);
    let max_q = m.cfg.t.saturating_sub(2);
    if prompt.len() > max_q {
        prompt.drain(..prompt.len() - max_q);
    }
    prompt.push(SEP);
    let p_len = prompt.len();
    let max_new = g.max_new.min(m.cfg.t.saturating_sub(p_len)).max(1);
    let ids = if g.mode == "beam" {
        beam_search(m, &prompt, max_new, g.beam_width.max(1))
    } else {
        let mut rng = Rng::new(g.seed);
        let mut tri = Trigrams::new();
        for w in prompt.windows(3) {
            tri.entry((w[0], w[1])).or_default().insert(w[2]);
        }
        let mut seen = HashSet::new();
        let mut st = m.make_infer_cache();
        for (i, &id) in prompt.iter().enumerate() {
            m.infer_into(&mut st, id, i + 1 == p_len);
        }
        let mut ids = prompt;
        ids.reserve(max_new);
        let (mut last, mut reps) = (None, 0);
        for s in 0..max_new {
            if st.pos >= m.cfg.t {
                break;
            }
            let Some(next) = pick_next(&mut st.sc.logits, &g, &ids, &seen, &tri, s == 0, &mut rng) else { break };
            if next == EOS {
                break;
            }
            if last == Some(next) {
                reps += 1;
            } else {
                last = Some(next);
                reps = 0;
            }
            if reps >= 6 {
                break;
            }
            ids.push(next);
            seen.insert(next);
            if let [.., a, b, c] = ids[..] {
                tri.entry((a, b)).or_default().insert(c);
            }
            m.infer_into(&mut st, next, true);
        }
        ids
    };
    let answer = ids.get(p_len..).unwrap_or(&[]);
    let end = answer.iter().position(|&x| x == EOS).unwrap_or(answer.len());
    let text = bpe.decode_clean(&answer[..end]).trim().to_string();
    Generation { text, ids, prompt_len: p_len }
}

const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Значение символа base64; 255 — символ не из алфавита.
const B64_REV: [u8; 256] = {
    let mut t = [255u8; 256];
    let mut i = 0;
    while i < 64 {
        t[B64[i] as usize] = i as u8;
        i += 1;
    }
    t
};

fn b64_encode(data: &[u8]) -> String {
    let mut out = vec![b'='; (data.len() + 2) / 3 * 4];
    let sym = |n: u32, shift: u32| B64[(n >> shift & 63) as usize];
    let full = data.chunks_exact(3);
    let rem = full.remainder();
    for (c, o) in full.zip(out.chunks_exact_mut(4)) {
        let n = (c[0] as u32) << 16 | (c[1] as u32) << 8 | c[2] as u32;
        o.copy_from_slice(&[sym(n, 18), sym(n, 12), sym(n, 6), sym(n, 0)]);
    }
    if !rem.is_empty() {
        let n = (rem[0] as u32) << 16 | (rem.get(1).copied().unwrap_or(0) as u32) << 8;
        let at = out.len() - 4;
        out[at] = sym(n, 18);
        out[at + 1] = sym(n, 12);
        if rem.len() == 2 {
            out[at + 2] = sym(n, 6);
        }
    }
    String::from_utf8(out).expect("алфавит base64 — ASCII")
}

fn b64_decode(s: &str) -> Result<Vec<u8>, String> {
    let s = s.as_bytes();
    let mut out = Vec::with_capacity(s.len() / 4 * 3 + 3);
    // Быстрый путь: целые четвёрки без '=' и мусора.
    let mut done = 0;
    for c in s.chunks_exact(4) {
        let [a, b, c, d] = [c[0], c[1], c[2], c[3]].map(|x| B64_REV[x as usize]);
        if (a | b | c | d) >= 64 {
            break;
        }
        let n = (a as u32) << 18 | (b as u32) << 12 | (c as u32) << 6 | d as u32;
        out.extend_from_slice(&[(n >> 16) as u8, (n >> 8) as u8, n as u8]);
        done += 4;
    }
    // Хвост (и всё после первого особого символа) — посимвольно, '=' пропускается.
    let (mut acc, mut bits) = (0u32, 0);
    for &b in s[done..].iter().filter(|&&b| b != b'=') {
        let v = B64_REV[b as usize];
        if v == 255 {
            return Err("Битый base64".into());
        }
        acc = (acc << 6 | v as u32) & 0xFF_FFFF;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
        }
    }
    Ok(out)
}

fn f32_b64(a: &[f32]) -> String {
    if cfg!(target_endian = "little") {
        // Байты f32 уже в нужном порядке: промежуточная копия не нужна.
        b64_encode(bytemuck::cast_slice(a))
    } else {
        b64_encode(&a.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
    }
}

fn b64_f32(s: &str) -> Result<Vec<f32>, String> {
    let bytes = b64_decode(s)?;
    if bytes.len() % 4 != 0 {
        return Err("Длина не кратна 4 (битый base64)".into());
    }
    Ok(bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

fn quant_group(arr: &[f32]) -> (Value, Vec<f32>, f64, f64) {
    const G: usize = 32;
    let n = arr.len();
    let mut scales = vec![0.0f32; (n + G - 1) / G];
    let mut q = vec![0u8; n];
    let mut dq = vec![0.0f32; n];
    let quant = |x: f32, s: f32| (x as f64 / s as f64 + 0.5).floor().clamp(-127.0, 127.0);
    let group = |(((sc, q), dq), a): (((&mut f32, &mut [u8]), &mut [f32]), &[f32])| -> (f64, f64) {
        let mx = a.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        let mut s = 1.0f32;
        if mx > 0.0 {
            let mut best = f64::INFINITY;
            for f in [1.0, 0.93, 0.86, 0.8] {
                let mut sf = (mx as f64 * f / 127.0) as f32;
                if sf == 0.0 {
                    sf = 1.0;
                }
                let e: f64 = a.iter().map(|&x| (x as f64 - quant(x, sf) * sf as f64).powi(2)).sum();
                if e < best {
                    best = e;
                    s = sf;
                }
            }
        }
        *sc = s;
        let (mut se, mut ss) = (0.0, 0.0);
        for i in 0..a.len() {
            let v = quant(a[i], s);
            q[i] = v as i8 as u8;
            dq[i] = (v * s as f64) as f32;
            se += (a[i] as f64 - dq[i] as f64).powi(2);
            ss += (a[i] as f64).powi(2);
        }
        (se, ss)
    };
    let stats: Vec<(f64, f64)> = if n < PAR_MIN_LEN {
        scales.iter_mut().zip(q.chunks_mut(G)).zip(dq.chunks_mut(G)).zip(arr.chunks(G)).map(group).collect()
    } else {
        scales.par_iter_mut().zip(q.par_chunks_mut(G)).zip(dq.par_chunks_mut(G)).zip(arr.par_chunks(G)).map(group).collect()
    };
    let (se, ss) = stats.iter().fold((0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));
    (json!({ "t": "g", "g": G, "s": f32_b64(&scales), "d": b64_encode(&q) }), dq, se, ss)
}

#[derive(Serialize, Debug)]
#[serde(rename_all = "camelCase")]
pub struct ExportInfo {
    pub mode: String,
    pub rel_error_pct: f64,
    pub fp32: Option<EvalResult>,
    pub exported: Option<EvalResult>,
}

impl ModelState {
    fn encode_payload(&self, mode: u8, bot: &Value) -> Result<(Value, Params, f64), String> {
        let m = &self.model;
        let mut deq = m.params.clone();
        let (mut se, mut ss) = (0.0, 0.0);
        let mut enc = |i: usize, small: bool, emb: bool| -> Value {
            if mode == 0 || small || (mode == 2 && emb) {
                return json!({ "t": "f", "d": f32_b64(&m.params[i]) });
            }
            let (v, dq, a, b) = quant_group(&m.params[i]);
            deq[i] = dq;
            se += a;
            ss += b;
            v
        };
        let tok = enc(0, false, true);
        let lnfw = enc(m.params.len() - 1, true, false);
        let mut layers = Vec::new();
        for l in 0..m.cfg.l {
            let mut o = Map::new();
            for (k, key) in LAYER_KEYS.iter().enumerate() {
                let owner = m.cfg.owner(l, k);
                let small = key.starts_with("ln") || key.starts_with('b');
                let v = if owner < l { json!({ "ref": owner }) } else { enc(m.idx[l][k], small, false) };
                o.insert(key.to_string(), v);
            }
            layers.push(Value::Object(o));
        }
        let payload = json!({
            "cfg": serde_json::to_value(&m.cfg).map_err(|e| e.to_string())?,
            "quant": mode != 0,
            "bot": bot,
            "tokEmb": tok,
            "lnfw": lnfw,
            "layers": layers,
            "bpe": self.bpe.to_json(),
        });
        Ok((payload, deq, (se / f64::max(1e-30, ss)).sqrt() * 100.0))
    }

    fn check_finite(&self) -> Result<(), String> {
        if self.model.params.iter().flatten().any(|x| !x.is_finite()) {
            return Err("В весах есть NaN/Inf — операция отменена".into());
        }
        Ok(())
    }

    pub fn build_export_payload(&self, bot: Value, quant: bool, data: &TrainData) -> Result<(Value, ExportInfo), String> {
        self.check_finite()?;
        let pools: Pools = if !data.dataset.is_empty() {
            build_qa_pools(&self.bpe, &data.dataset, self.model.cfg.t, false, 0.0, &mut Rng::new(42))
        } else {
            let ids = raw_tokens(&self.bpe, &data.raw_text, &AtomicBool::new(false))?;
            text_windows(&ids, self.model.cfg.t).into_iter().take(200).map(|w| vec![w]).collect()
        };
        let seqs: Vec<&[usize]> = pools.iter().map(|v| v[0].as_slice()).collect();
        let eval = |params: &Params| -> Option<EvalResult> {
            if seqs.is_empty() {
                return None;
            }
            let mut m = self.model.clone();
            m.params = params.clone();
            let (mut loss, mut n, mut cor, mut tot) = (0.0, 0, 0, 0);
            for chunk in seqs.chunks(16) {
                let (l, c, k) = batch_stats(&m, &make_batch(chunk, m.cfg.t));
                if l.is_finite() {
                    loss += l;
                    n += 1;
                }
                cor += c;
                tot += k;
            }
            let loss = if n > 0 { loss / n as f32 } else { f32::NAN };
            let acc = if tot > 0 { cor as f32 / tot as f32 } else { 0.0 };
            Some(EvalResult { loss, acc, ppl: loss.min(20.0).exp() })
        };
        let mut mode = quant as u8;
        let (mut payload, deq, mut err) = self.encode_payload(mode, &bot)?;
        let (mut reference, mut result) = (None, None);
        if quant {
            reference = eval(&self.model.params);
            result = eval(&deq);
            let bad = |r: &Option<EvalResult>| match (reference, r) {
                (Some(a), Some(b)) => !(b.loss <= a.loss + 0.02) || b.acc < a.acc - 0.01,
                _ => false,
            };
            if bad(&result) {
                mode = 2;
                let (pl, dq, e) = self.encode_payload(mode, &bot)?;
                payload = pl;
                err = e;
                result = eval(&dq);
                if bad(&result) {
                    mode = 0;
                    payload = self.encode_payload(mode, &bot)?.0;
                    err = 0.0;
                    result = reference;
                }
            }
        }
        let mode = ["fp32", "int8", "int8+fp32emb"][mode as usize].to_string();
        Ok((payload, ExportInfo { mode, rel_error_pct: err, fp32: reference, exported: result }))
    }

    pub fn to_json(&self) -> Result<String, String> {
        self.check_finite()?;
        let v = json!({
            "cfg": self.model.cfg,
            "bpe": self.bpe.to_json(),
            "lastLoss": self.last_loss,
            "params": self.model.params.iter().map(|p| f32_b64(p)).collect::<Vec<_>>(),
            "optM": f32_b64(&self.opt_m),
            "optT": self.opt_t,
        });
        serde_json::to_string(&v).map_err(|e| e.to_string())
    }

    pub fn from_json(s: &str) -> Result<Self, String> {
        let mut v: Value = serde_json::from_str(s).map_err(|e| e.to_string())?;
        let cfg: Config = serde_json::from_value(v["cfg"].take()).map_err(|e| e.to_string())?;
        let bpe = Bpe::from_json(v["bpe"].take())?;
        if cfg.d == 0 || cfg.l == 0 || cfg.ff == 0 || cfg.t < 2 || cfg.v != bpe.vocab_size() {
            return Err("Повреждённая конфигурация модели".into());
        }
        let mut model = TransformerLM::new(cfg, &mut Rng::new(1));
        let list = v["params"].as_array().ok_or("Нет весов")?;
        if list.len() != model.params.len() {
            return Err("Число тензоров не совпадает с конфигурацией".into());
        }
        for (p, x) in model.params.iter_mut().zip(list) {
            let w = b64_f32(x.as_str().ok_or("Повреждённые веса")?)?;
            if w.len() != p.len() {
                return Err("Размер тензора не совпадает".into());
            }
            *p = w;
        }
        let opt_m = b64_f32(v["optM"].as_str().unwrap_or(""))?;
        let ok = opt_m.len() == model.count_params();
        Ok(ModelState {
            model,
            bpe,
            opt_m: if ok { opt_m } else { Vec::new() },
            opt_t: if ok { v["optT"].as_u64().unwrap_or(0) } else { 0 },
            last_loss: v["lastLoss"].as_f64().map(|x| x as f32),
        })
    }
}
