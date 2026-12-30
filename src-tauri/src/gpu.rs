//! Нативный Vulkan compute-бэкенд обучения TransformerLM (wgpu 31).
//!
//! Все веса, градиенты, момент Lion и EMA живут в GPU-буферах.
//! Все шейдеры работают в F32 (SHADER_F16 не требуется); GEMM использует
//! тайл 32×32×16 под мобильные GPU (Adreno 7xx).

use crate::model::{Batch, TransformerLM};
use bytemuck::{Pod, Zeroable};
use std::collections::HashMap;
use std::sync::mpsc::Receiver;
use std::sync::{Arc, Mutex};

// Индексы весов слоя (в model.rs они приватные, порядок должен совпадать).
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
const PARTS: u32 = 256;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable, Default)]
struct U {
    a: u32,
    b: u32,
    c: u32,
    d: u32,
    e: u32,
    f: u32,
    g: u32,
    h: u32,
    x: f32,
    y: f32,
    z: f32,
    w: f32,
}

// ───────────────────────────── WGSL ─────────────────────────────
//
// Все storage-буферы выровнены на 16 байт (см. pad4), поэтому поэлементные
// шейдеры читают их как vec4<f32> при любых размерах модели. Там, где важна
// ширина строки d/ff, тип T = vec4 (d и ff кратны 4) или f32 (иначе).

const PREFIX_VEC4: &str = "alias T = vec4<f32>; alias V = vec4<u32>; const WD: u32 = 4u; const IOTA = vec4<u32>(0u, 1u, 2u, 3u); fn hsum(v: T) -> f32 { return dot(v, vec4<f32>(1.0)); }\n";
const PREFIX_SCALAR: &str = "alias T = f32; alias V = u32; const WD: u32 = 1u; const IOTA = 0u; fn hsum(v: T) -> f32 { return v; }\n";

const HEADER: &str = r#"
struct U { a:u32, b:u32, c:u32, d:u32, e:u32, f:u32, g:u32, h:u32, x:f32, y:f32, z:f32, w:f32 }
@group(0) @binding(0) var<uniform> u: U;
fn fin(v: f32) -> bool { return (bitcast<u32>(v) & 0x7f800000u) != 0x7f800000u; }
fn fin4(v: vec4<f32>) -> vec4<bool> { return (bitcast<vec4<u32>>(v) & vec4<u32>(0x7f800000u)) != vec4<u32>(0x7f800000u); }
"#;

// out[row] = src[ids[row]]; a = число строк, b = d (без / и %)
const GATHER: &str = r#"
@group(0) @binding(1) var<storage, read> S: array<T>;
@group(0) @binding(2) var<storage, read> I: array<u32>;
@group(0) @binding(3) var<storage, read_write> O: array<T>;
@compute @workgroup_size(32) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let n = u.b / WD; if (g.x >= n || g.y >= u.a) { return; }
  let i = g.y * n + g.x;
  O[i] = S[I[g.y] * n + g.x];
}
"#;

// out[ids[row]] = src[row]
const SCATTER: &str = r#"
@group(0) @binding(1) var<storage, read> S: array<T>;
@group(0) @binding(2) var<storage, read> I: array<u32>;
@group(0) @binding(3) var<storage, read_write> O: array<T>;
@compute @workgroup_size(32) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let n = u.b / WD; if (g.x >= n || g.y >= u.a) { return; }
  let i = g.y * n + g.x;
  O[I[g.y] * n + g.x] = S[i];
}
"#;

// C[a×b] = A·B (+C при e=1); c = K; шаги: A(f,g), B(h,d).
// Тайл 32×32×16: 64 потока по 8 элементов грузят A (32 строки × 16 K)
// и B (16 K × 32 столбца), затем каждый поток считает блок 4×4 выхода.
const GEMM: &str = r#"
@group(0) @binding(1) var<storage, read> A: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> B: array<vec4<f32>>;
var<workgroup> tileA: array<vec4<f32>, 128>; // [32 строки][4 × vec4 по k]
var<workgroup> tileB: array<vec4<f32>, 128>; // [16 k][8 × vec4 по столбцам]
@compute @workgroup_size(8, 8) fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(local_invocation_index) li: u32,
) {
  let M = u.a; let N = u.b; let K = u.c;
  let m0 = wg.y * 32u; let n0 = wg.x * 32u;
  let row = lid.y * 4u; let col = lid.x * 4u;
  var acc0 = vec4<f32>(0.0);
  var acc1 = vec4<f32>(0.0);
  var acc2 = vec4<f32>(0.0);
  var acc3 = vec4<f32>(0.0);
  // Тайл целиком внутри матриц по строкам и столбцам: проверки нужны только для K.
  let full = m0 + 32u <= M && n0 + 32u <= N;
  // Векторная загрузка: 1 — vec4 идёт вдоль строки тайла, 2 — вдоль другой оси
  // (транспонируем 4×4 при записи в тайл), 0 — поэлементно.
  var modeA = 0u;
  if (u.g == 1u && (u.f & 3u) == 0u) { modeA = 1u; } else if (u.f == 1u && (u.g & 3u) == 0u) { modeA = 2u; }
  var modeB = 0u;
  if (u.d == 1u && (u.h & 3u) == 0u) { modeB = 1u; } else if (u.h == 1u && (u.d & 3u) == 0u) { modeB = 2u; }
  for (var k0 = 0u; k0 < K; k0 = k0 + 16u) {
    workgroupBarrier();
    if (full && k0 + 16u <= K) {
      let pa = m0 * u.f + k0 * u.g;
      let pb = k0 * u.h + n0 * u.d;
      // tileA: 128 vec4 = [32 строки][4], tileB: 128 vec4 = [16 k][8].
      if (modeA == 1u) {
        for (var e = li; e < 128u; e = e + 64u) {
          tileA[e] = A[(pa >> 2u) + (e >> 2u) * (u.f >> 2u) + (e & 3u)];
        }
      } else if (modeA == 2u) {
        // e = [16 k][8 четвёрок строк]
        for (var e = li; e < 128u; e = e + 64u) {
          let k = e >> 3u; let q = e & 7u;
          let v = A[(pa >> 2u) + k * (u.g >> 2u) + q];
          for (var j = 0u; j < 4u; j = j + 1u) { tileA[(q * 4u + j) * 4u + (k >> 2u)][k & 3u] = v[j]; }
        }
      } else {
        for (var e = li; e < 512u; e = e + 64u) {
          tileA[e >> 2u][e & 3u] = loadA(pa + (e >> 4u) * u.f + (e & 15u) * u.g);
        }
      }
      if (modeB == 1u) {
        for (var e = li; e < 128u; e = e + 64u) {
          tileB[e] = B[(pb >> 2u) + (e >> 3u) * (u.h >> 2u) + (e & 7u)];
        }
      } else if (modeB == 2u) {
        // e = [32 столбца][4 четвёрки k]
        for (var e = li; e < 128u; e = e + 64u) {
          let c = e >> 2u; let q = e & 3u;
          let v = B[(pb >> 2u) + c * (u.d >> 2u) + q];
          for (var j = 0u; j < 4u; j = j + 1u) { tileB[(q * 4u + j) * 8u + (c >> 2u)][c & 3u] = v[j]; }
        }
      } else {
        for (var e = li; e < 512u; e = e + 64u) {
          tileB[e >> 2u][e & 3u] = loadB(pb + (e >> 5u) * u.h + (e & 31u) * u.d);
        }
      }
    } else {
      for (var e = li; e < 512u; e = e + 64u) {
        let am = e >> 4u; let ak = e & 15u;
        var a = 0.0;
        if (m0 + am < M && k0 + ak < K) { a = loadA((m0 + am) * u.f + (k0 + ak) * u.g); }
        tileA[e >> 2u][e & 3u] = a;
        let bk = e >> 5u; let bn = e & 31u;
        var b = 0.0;
        if (k0 + bk < K && n0 + bn < N) { b = loadB((k0 + bk) * u.h + (n0 + bn) * u.d); }
        tileB[e >> 2u][e & 3u] = b;
      }
    }
    workgroupBarrier();
    for (var k = 0u; k < 16u; k = k + 4u) {
      let bt = k * 8u + lid.x;
      let b0 = tileB[bt];
      let b1 = tileB[bt + 8u];
      let b2 = tileB[bt + 16u];
      let b3 = tileB[bt + 24u];
      let at = lid.y * 16u + (k >> 2u);
      let a0 = tileA[at];
      let a1 = tileA[at + 4u];
      let a2 = tileA[at + 8u];
      let a3 = tileA[at + 12u];
      acc0 += b0 * a0.x + b1 * a0.y + b2 * a0.z + b3 * a0.w;
      acc1 += b0 * a1.x + b1 * a1.y + b2 * a1.z + b3 * a1.w;
      acc2 += b0 * a2.x + b1 * a2.y + b2 * a2.z + b3 * a2.w;
      acc3 += b0 * a3.x + b1 * a3.y + b2 * a3.z + b3 * a3.w;
    }
  }
  let m = m0 + row; let n = n0 + col;
  store_row(m, n, acc0);
  store_row(m + 1u, n, acc1);
  store_row(m + 2u, n, acc2);
  store_row(m + 3u, n, acc3);
}
fn loadA(i: u32) -> f32 { return A[i >> 2u][i & 3u]; }
fn loadB(i: u32) -> f32 { return B[i >> 2u][i & 3u]; }
fn store_row(m: u32, n: u32, v: vec4<f32>) {
  if (m >= u.a || n >= u.b) { return; }
  write_c(m * u.b + n, u.b - n, u.e == 1u, v * gemm_scale());
}
"#;

// Хвосты GEMM. Порядок объявлений storage задаёт binding: C = 3, INV = 4.
// N не кратно 4: соседние потоки могут делить vec4, поэтому пишем по f32.
const GEMM_C_SCALAR: &str = r#"
@group(0) @binding(3) var<storage, read_write> C: array<f32>;
fn write_c(at: u32, w: u32, add: bool, v: vec4<f32>) {
  var r = v;
  if (w >= 4u) {
    if (add) { r += vec4<f32>(C[at], C[at + 1u], C[at + 2u], C[at + 3u]); }
    C[at] = r.x; C[at + 1u] = r.y; C[at + 2u] = r.z; C[at + 3u] = r.w;
  } else {
    for (var j = 0u; j < w; j = j + 1u) {
      var x = v[j];
      if (add) { x += C[at + j]; }
      C[at + j] = x;
    }
  }
}
"#;

// N кратно 4: каждая запись — выровненный vec4.
const GEMM_C_VEC4: &str = r#"
@group(0) @binding(3) var<storage, read_write> C: array<vec4<f32>>;
fn write_c(at: u32, w: u32, add: bool, v: vec4<f32>) {
  let i = at >> 2u;
  var r = v;
  if (add) { r += C[i]; }
  C[i] = r;
}
"#;

const GEMM_UNSCALED: &str = "fn gemm_scale() -> f32 { return 1.0; }\n";

// Произведение умножается на INV[0] до накопления (вместо отдельного прохода по dL).
const GEMM_INV: &str = r#"
@group(0) @binding(4) var<storage, read> INV: array<f32>;
fn gemm_scale() -> f32 { return INV[0]; }
"#;

/// (имя пайплайна, объявление и запись C, множитель произведения).
const GEMMS: [(&str, &str, &str); 4] = [
    ("gemm", GEMM_C_SCALAR, GEMM_UNSCALED),
    ("gemm_v4", GEMM_C_VEC4, GEMM_UNSCALED),
    ("gemm_inv", GEMM_C_SCALAR, GEMM_INV),
    ("gemm_v4_inv", GEMM_C_VEC4, GEMM_INV),
];

// a = строки, b = d
const LN_FWD: &str = r#"
@group(0) @binding(1) var<storage, read> X: array<T>;
@group(0) @binding(2) var<storage, read> W: array<T>;
@group(0) @binding(3) var<storage, read_write> R: array<f32>;
@group(0) @binding(4) var<storage, read_write> O: array<T>;
var<workgroup> sh: array<f32, 64>;
@compute @workgroup_size(64) fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(num_workgroups) nw: vec3<u32>,
) {
  let n = wg.x + wg.y * nw.x; if (n >= u.a) { return; }
  let d = u.b / WD; let o = n * d; let l = lid.x;
  var s = 0.0;
  for (var j = l; j < d; j += 64u) { let x = X[o + j]; s += hsum(x * x); }
  sh[l] = s;
  workgroupBarrier();
  if (l == 0u) {
    var t = 0.0;
    for (var i = 0u; i < 64u; i += 1u) { t += sh[i]; }
    sh[0] = t;
  }
  workgroupBarrier();
  let r = 1.0 / sqrt(sh[0] / f32(u.b) + 1e-5);
  if (l == 0u) { R[n] = r; }
  for (var j = l; j < d; j += 64u) { O[o + j] = X[o + j] * r * W[j]; }
}
"#;

// dX по входу RMSNorm; c=1 — прибавить к O
const LN_BWD: &str = r#"
@group(0) @binding(1) var<storage, read> DY: array<T>;
@group(0) @binding(2) var<storage, read> X: array<T>;
@group(0) @binding(3) var<storage, read> W: array<T>;
@group(0) @binding(4) var<storage, read> R: array<f32>;
@group(0) @binding(5) var<storage, read_write> O: array<T>;
var<workgroup> sh: array<f32, 64>;
@compute @workgroup_size(64) fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(num_workgroups) nw: vec3<u32>,
) {
  let n = wg.x + wg.y * nw.x; if (n >= u.a) { return; }
  let d = u.b / WD; let o = n * d; let l = lid.x;
  var s = 0.0;
  for (var j = l; j < d; j += 64u) { s += hsum(DY[o + j] * W[j] * X[o + j]); }
  sh[l] = s;
  workgroupBarrier();
  if (l == 0u) {
    var t = 0.0;
    for (var i = 0u; i < 64u; i += 1u) { t += sh[i]; }
    sh[0] = t;
  }
  workgroupBarrier();
  let dot_all = sh[0];
  let r = R[n]; let r3 = r * r * r / f32(u.b);
  for (var j = l; j < d; j += 64u) {
    var v = r * DY[o + j] * W[j] - r3 * dot_all * X[o + j];
    if (u.c == 1u) { v += O[o + j]; }
    O[o + j] = v;
  }
}
"#;

// градиент веса RMSNorm (накопление)
const LN_GW: &str = r#"
@group(0) @binding(1) var<storage, read> DY: array<f32>;
@group(0) @binding(2) var<storage, read> X: array<f32>;
@group(0) @binding(3) var<storage, read> R: array<f32>;
@group(0) @binding(4) var<storage, read_write> G: array<f32>;
var<workgroup> sh: array<f32, 64>;
@compute @workgroup_size(64) fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(num_workgroups) nw: vec3<u32>,
) {
  let j0 = (wg.x + wg.y * nw.x) * 8u; if (j0 >= u.b) { return; }
  let l = lid.x; let c = l & 7u; let j = j0 + c;
  var s = 0.0;
  if (j < u.b) {
    for (var i = l >> 3u; i < u.a; i += 8u) { let at = i * u.b + j; s += DY[at] * X[at] * R[i]; }
  }
  sh[l] = s;
  workgroupBarrier();
  if (l < 8u && j < u.b) {
    var t = 0.0;
    for (var k = l; k < 64u; k += 8u) { t += sh[k]; }
    G[j] += t;
  }
}
"#;

// G[j] += Σ_i A[i,j]
const COL_SUM: &str = r#"
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read_write> G: array<f32>;
var<workgroup> sh: array<f32, 64>;
@compute @workgroup_size(64) fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(num_workgroups) nw: vec3<u32>,
) {
  let j0 = (wg.x + wg.y * nw.x) * 8u; if (j0 >= u.b) { return; }
  let l = lid.x; let c = l & 7u; let j = j0 + c;
  var s = 0.0;
  if (j < u.b) {
    for (var i = l >> 3u; i < u.a; i += 8u) { s += A[i * u.b + j]; }
  }
  sh[l] = s;
  workgroupBarrier();
  if (l < 8u && j < u.b) {
    var t = 0.0;
    for (var k = l; k < 64u; k += 8u) { t += sh[k]; }
    G[j] += t;
  }
}
"#;


// a = число последовательностей, b = d
const GRU_FWD: &str = r#"
@group(0) @binding(1) var<storage, read> G: array<T>;
@group(0) @binding(2) var<storage, read> HT: array<T>;
@group(0) @binding(3) var<storage, read> BZ: array<T>;
@group(0) @binding(4) var<storage, read> SEQ: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read_write> H: array<T>;
@compute @workgroup_size(32) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let n = u.b / WD; let c = g.x; if (c >= n || g.y >= u.a) { return; }
  let sq = SEQ[g.y];
  var h = T(0.0);
  for (var t = 0u; t < sq.y; t = t + 1u) {
    let i = (sq.x + t) * n + c;
    let z = 1.0 / (1.0 + exp(-clamp(G[i] + BZ[c], T(-30.0), T(30.0))));
    h = (1.0 - z) * h + z * HT[i];
    H[i] = h;
  }
}
"#;

const GRU_BWD: &str = r#"
@group(0) @binding(1) var<storage, read> DH: array<T>;
@group(0) @binding(2) var<storage, read> G: array<T>;
@group(0) @binding(3) var<storage, read> HT: array<T>;
@group(0) @binding(4) var<storage, read> BZ: array<T>;
@group(0) @binding(5) var<storage, read> H: array<T>;
@group(0) @binding(6) var<storage, read> SEQ: array<vec2<u32>>;
@group(0) @binding(7) var<storage, read_write> DG: array<T>;
@group(0) @binding(8) var<storage, read_write> DHT: array<T>;
@compute @workgroup_size(32) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let n = u.b / WD; let c = g.x; if (c >= n || g.y >= u.a) { return; }
  let sq = SEQ[g.y];
  var delta = T(0.0); var zn = T(0.0);
  for (var k = 0u; k < sq.y; k = k + 1u) {
    let t = sq.y - 1u - k;
    let i = (sq.x + t) * n + c;
    let z = 1.0 / (1.0 + exp(-clamp(G[i] + BZ[c], T(-30.0), T(30.0))));
    var prev = T(0.0);
    if (t > 0u) { prev = H[i - n]; }
    delta = DH[i] + delta * (1.0 - zn);
    DHT[i] = delta * z;
    DG[i] = delta * (HT[i] - prev) * z * (1.0 - z);
    zn = z;
  }
}
"#;

// маска dropout из seed + residual: O = A + Y·M; a = длина/4, b = seed, c = поток, x = p
const DROP_RES: &str = r#"
@group(0) @binding(1) var<storage, read> A: array<T>;
@group(0) @binding(2) var<storage, read> Y: array<T>;
@group(0) @binding(3) var<storage, read_write> M: array<T>;
@group(0) @binding(4) var<storage, read_write> O: array<T>;
fn pcg(v: V) -> V {
  let s = v * 747796405u + V(2891336453u);
  let w = ((s >> ((s >> V(28u)) + V(4u))) ^ s) * 277803737u;
  return (w >> V(22u)) ^ w;
}
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let i = g.x + g.y * nw.x * 64u; if (i >= u.a) { return; }
  let seed = V(pcg(V(u.c) ^ pcg(V(u.b))));
  let r = T(pcg((V(i * WD) + IOTA) ^ seed) >> V(8u)) / 16777216.0;
  let m = select(T(1.0 / (1.0 - u.x)), T(0.0), r < T(u.x));
  M[i] = m;
  O[i] = A[i] + Y[i] * m;
}
"#;

// O = A + (Y + B)·M; a = число строк, b = seed, c = поток, d = ширина, x = p
const BIAS_DROP_RES: &str = r#"
@group(0) @binding(1) var<storage, read> B: array<T>;
@group(0) @binding(2) var<storage, read> A: array<T>;
@group(0) @binding(3) var<storage, read> Y: array<T>;
@group(0) @binding(4) var<storage, read_write> M: array<T>;
@group(0) @binding(5) var<storage, read_write> O: array<T>;
fn pcg(v: V) -> V {
  let s = v * 747796405u + V(2891336453u);
  let w = ((s >> ((s >> V(28u)) + V(4u))) ^ s) * 277803737u;
  return (w >> V(22u)) ^ w;
}
@compute @workgroup_size(32) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let n = u.d / WD; if (g.x >= n || g.y >= u.a) { return; }
  let i = g.y * n + g.x;
  let seed = V(pcg(V(u.c) ^ pcg(V(u.b))));
  let r = T(pcg((V(i * WD) + IOTA) ^ seed) >> V(8u)) / 16777216.0;
  let m = select(T(1.0 / (1.0 - u.x)), T(0.0), r < T(u.x));
  M[i] = m;
  O[i] = A[i] + (Y[i] + B[g.x]) * m;
}
"#;

// drop_p == 0: O = A + Y; a = длина/4
const RES: &str = r#"
@group(0) @binding(1) var<storage, read> A: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> Y: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> O: array<vec4<f32>>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let i = g.x + g.y * nw.x * 64u; if (i >= u.a) { return; }
  O[i] = A[i] + Y[i];
}
"#;

// drop_p == 0: O = A + (Y + B); a = число строк, d = ширина
const BIAS_RES: &str = r#"
@group(0) @binding(1) var<storage, read> B: array<T>;
@group(0) @binding(2) var<storage, read> A: array<T>;
@group(0) @binding(3) var<storage, read> Y: array<T>;
@group(0) @binding(4) var<storage, read_write> O: array<T>;
@compute @workgroup_size(32) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let n = u.d / WD; if (g.x >= n || g.y >= u.a) { return; }
  let i = g.y * n + g.x;
  O[i] = A[i] + (Y[i] + B[g.x]);
}
"#;

// a = длина/4
const ZERO: &str = r#"
@group(0) @binding(1) var<storage, read_write> O: array<vec4<f32>>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let i = g.x + g.y * nw.x * 64u; if (i >= u.a) { return; }
  O[i] = vec4<f32>(0.0);
}
"#;

// O = A·B поэлементно; a = длина/4
const MUL: &str = r#"
@group(0) @binding(1) var<storage, read> A: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> B: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> O: array<vec4<f32>>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let i = g.x + g.y * nw.x * 64u; if (i >= u.a) { return; }
  O[i] = A[i] * B[i];
}
"#;

// Z += B; O = relu(Z)²; a = число строк, b = ширина bias
const BIAS_RELU2: &str = r#"
@group(0) @binding(1) var<storage, read> B: array<T>;
@group(0) @binding(2) var<storage, read_write> Z: array<T>;
@group(0) @binding(3) var<storage, read_write> O: array<T>;
@compute @workgroup_size(32) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let n = u.b / WD; if (g.x >= n || g.y >= u.a) { return; }
  let i = g.y * n + g.x;
  let z = Z[i] + B[g.x];
  Z[i] = z;
  let r = max(z, T(0.0));
  O[i] = r * r;
}
"#;

// a = длина/4
const RELU2_BWD: &str = r#"
@group(0) @binding(1) var<storage, read> Z: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> O: array<vec4<f32>>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let i = g.x + g.y * nw.x * 64u; if (i >= u.a) { return; }
  O[i] *= 2.0 * max(Z[i], vec4<f32>(0.0));
}
"#;

// softmax + label smoothing; a = V, b = число строк, x = ls.
// IO: на входе логиты, на выходе dL (in-place). L = vec4 при V, кратном 4.
const LOSS: &str = r#"
@group(0) @binding(1) var<storage, read> TG: array<u32>;
@group(0) @binding(2) var<storage, read_write> IO: array<L>;
@group(0) @binding(3) var<storage, read_write> LS: array<vec2<f32>>;
var<workgroup> sh: array<f32, 64>;
var<workgroup> sh2: array<f32, 64>;
@compute @workgroup_size(64) fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(num_workgroups) nw: vec3<u32>,
) {
  let q = wg.x + wg.y * nw.x; if (q >= u.b) { return; }
  let V = u.a; let n = V / LW; let o = q * n; let l = lid.x;
  let t = TG[q];
  // Логит цели читается до того, как строка будет перезаписана.
  var lt = 0.0;
  if (l == 0u) { lt = elem(IO[o + t / LW], t % LW); }
  // 1) максимум строки и признак не-finite
  var lmx = L(-3.4e38); var lbad = 0.0;
  for (var j = l; j < n; j += 64u) {
    let x = IO[o + j];
    if (!all_fin(x)) { lbad = 1.0; }
    lmx = max(lmx, x);
  }
  sh[l] = hmax(lmx); sh2[l] = lbad;
  workgroupBarrier();
  if (l == 0u) {
    var a = sh[0]; var b = sh2[0];
    for (var i = 1u; i < 64u; i += 1u) { a = max(a, sh[i]); b = max(b, sh2[i]); }
    sh[0] = a; sh2[0] = b;
  }
  workgroupBarrier();
  let mx = sh[0]; let bad = sh2[0];
  // Все потоки должны прочитать sh (и IO цели) до перезаписи.
  workgroupBarrier();
  storageBarrier();
  // 2) сумма экспонент и сумма сдвинутых логитов
  var lsm_part = L(0.0); var lsum = L(0.0);
  for (var j = l; j < n; j += 64u) {
    let dlt = IO[o + j] - mx;
    let ex = exp(dlt);
    IO[o + j] = ex;
    lsm_part += ex; lsum += dlt;
  }
  sh[l] = hsum_l(lsm_part); sh2[l] = hsum_l(lsum);
  workgroupBarrier();
  if (l == 0u) {
    var a = 0.0; var b = 0.0;
    for (var i = 0u; i < 64u; i += 1u) { a += sh[i]; b += sh2[i]; }
    sh[0] = a; sh2[0] = b;
  }
  workgroupBarrier();
  let sm = sh[0]; let sum = sh2[0];
  // 3) градиент
  if (!(bad == 0.0 && fin(sm) && sm > 0.0)) {
    for (var j = l; j < n; j += 64u) { IO[o + j] = L(0.0); }
    if (l == 0u) { LS[q] = vec2<f32>(0.0, 0.0); }
    return;
  }
  let ls = u.x;
  let eps = ls / f32(V);
  let inv_sm = 1.0 / sm;
  for (var j = l; j < n; j += 64u) {
    var p = IO[o + j] * inv_sm - eps;
    if (j == t / LW) { p = sub_at(p, t % LW, 1.0 - ls); }
    IO[o + j] = p;
  }
  if (l == 0u) {
    let lsm = log(sm);
    let loss = -((1.0 - ls) * (lt - mx - lsm) + ls * (sum / f32(V) - lsm));
    LS[q] = vec2<f32>(loss, 1.0);
  }
}
"#;

const LOSS_SCALAR: &str = r#"
alias L = f32; const LW: u32 = 1u;
fn elem(v: f32, i: u32) -> f32 { return v; }
fn all_fin(v: f32) -> bool { return fin(v); }
fn hmax(v: f32) -> f32 { return v; }
fn hsum_l(v: f32) -> f32 { return v; }
fn sub_at(v: f32, i: u32, s: f32) -> f32 { return v - s; }
"#;

const LOSS_VEC4: &str = r#"
alias L = vec4<f32>; const LW: u32 = 4u;
fn elem(v: vec4<f32>, i: u32) -> f32 { return v[i]; }
fn all_fin(v: vec4<f32>) -> bool { return all(fin4(v)); }
fn hmax(v: vec4<f32>) -> f32 { return max(max(v.x, v.y), max(v.z, v.w)); }
fn hsum_l(v: vec4<f32>) -> f32 { return dot(v, vec4<f32>(1.0)); }
fn sub_at(v: vec4<f32>, i: u32, s: f32) -> vec4<f32> { var r = v; r[i] -= s; return r; }
"#;

// b = число строк. ST: [сумма loss, число micro, Σg², число не-finite]
const LOSS_SUM: &str = r#"
@group(0) @binding(1) var<storage, read> LS: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> INV: array<f32>;
@group(0) @binding(3) var<storage, read_write> ST: array<f32>;
@compute @workgroup_size(1) fn main() {
  var s = 0.0; var c = 0.0;
  for (var i = 0u; i < u.b; i = i + 1u) { s += LS[i].x; c += LS[i].y; }
  var inv = 1.0;
  if (c > 0.0) {
    inv = 1.0 / c;
    if (fin(s)) { ST[0] += s * inv; ST[1] += 1.0; }
  }
  INV[0] = inv;
}
"#;

// G[v,j] += Σ DX[pos,j] по всем позициям токена v; a = V, b = d
const EMB_ADD: &str = r#"
@group(0) @binding(1) var<storage, read> DX: array<T>;
@group(0) @binding(2) var<storage, read> OFF: array<u32>;
@group(0) @binding(3) var<storage, read> POS: array<u32>;
@group(0) @binding(4) var<storage, read_write> G: array<T>;
@compute @workgroup_size(64) fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(num_workgroups) nw: vec3<u32>,
) {
  let v = wg.x + wg.y * nw.x; if (v >= u.a) { return; }
  let first = OFF[v]; let end = OFF[v + 1u];
  if (first == end) { return; }
  let d = u.b / WD;
  for (var j = lid.x; j < d; j += 64u) {
    var s = T(0.0);
    for (var k = first; k < end; k = k + 1u) { s += DX[POS[k] * d + j]; }
    G[v * d + j] += s;
  }
}
"#;

// частичные суммы квадратов, не-finite градиенты обнуляются; a = длина/4.
// Соседние потоки читают соседние vec4 (коалесцинг).
const SUMSQ: &str = r#"
@group(0) @binding(1) var<storage, read_write> G: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> P: array<vec2<f32>>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var s = vec4<f32>(0.0); var bad = vec4<f32>(0.0);
  for (var i = g.x; i < u.a; i = i + 256u) {
    let v = G[i];
    let ok = fin4(v);
    let c = select(vec4<f32>(0.0), v, ok);
    s += c * c;
    if (!all(ok)) { G[i] = c; bad += select(vec4<f32>(1.0), vec4<f32>(0.0), ok); }
  }
  P[g.x] = vec2<f32>(dot(s, vec4<f32>(1.0)), dot(bad, vec4<f32>(1.0)));
}
"#;

const SQ_ADD: &str = r#"
@group(0) @binding(1) var<storage, read> P: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> ST: array<f32>;
@compute @workgroup_size(1) fn main() {
  var s = vec2<f32>(0.0);
  for (var i = 0u; i < u.a; i = i + 1u) { s += P[i]; }
  ST[2] += s.x; ST[3] += s.y;
}
"#;

// SC: [scale, norm, ok, mean_loss]; a = число обучаемых элементов, x = max_norm
const FINALIZE: &str = r#"
@group(0) @binding(1) var<storage, read> ST: array<f32>;
@group(0) @binding(2) var<storage, read_write> SC: array<f32>;
@compute @workgroup_size(1) fn main() {
  let v = max(ST[1], 1.0);
  let norm = sqrt(ST[2]) / v;
  var scale = 1.0 / v;
  if (u.x > 0.0 && norm > u.x) { scale *= u.x / norm; }
  let ok = ST[1] > 0.0 && ST[3] * 2.0 <= f32(u.a) && fin(norm);
  SC[0] = scale; SC[1] = norm; SC[2] = select(0.0, 1.0, ok); SC[3] = ST[0] / v;
}
"#;

// a = длина/4, x = lr, y = decay, z = beta1, w = beta2
const LION: &str = r#"
@group(0) @binding(1) var<storage, read> G: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> SC: array<f32>;
@group(0) @binding(3) var<storage, read_write> P: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> M: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> REJ: array<atomic<u32>>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let i = g.x + g.y * nw.x * 64u; if (i >= u.a) { return; }
  if (SC[2] < 0.5) { return; }
  let gr = G[i] * SC[0];
  let m = M[i];
  let s = u.z * m + (1.0 - u.z) * gr;
  M[i] = u.w * m + (1.0 - u.w) * gr;
  let p = P[i];
  let nv = p - u.x * (sign(s) + u.y * p);
  let ok = fin4(nv);
  P[i] = select(p, nv, ok);
  if (!all(ok)) { atomicAdd(&REJ[0], dot(select(vec4<u32>(1u), vec4<u32>(0u), ok), vec4<u32>(1u))); }
}
"#;

// a = длина/4, x = 1 - decay
const EMA: &str = r#"
@group(0) @binding(1) var<storage, read> P: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> SC: array<f32>;
@group(0) @binding(3) var<storage, read> REJ: array<u32>;
@group(0) @binding(4) var<storage, read_write> E: array<vec4<f32>>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let i = g.x + g.y * nw.x * 64u; if (i >= u.a) { return; }
  if (SC[2] < 0.5 || REJ[0] != 0u) { return; }
  E[i] += u.x * (P[i] - E[i]);
}
"#;

const SHADERS: &[(&str, &str)] = &[
    ("gather", GATHER), ("scatter", SCATTER), ("ln_fwd", LN_FWD), ("ln_bwd", LN_BWD),
    ("ln_gw", LN_GW), ("col_sum", COL_SUM), ("gru_fwd", GRU_FWD),
    ("gru_bwd", GRU_BWD), ("drop_res", DROP_RES), ("bias_drop_res", BIAS_DROP_RES), ("res", RES),
    ("bias_res", BIAS_RES), ("zero", ZERO), ("mul", MUL), ("bias_relu2", BIAS_RELU2),
    ("relu2_bwd", RELU2_BWD), ("loss_sum", LOSS_SUM),
    ("emb_add", EMB_ADD), ("sumsq", SUMSQ), ("sq_add", SQ_ADD), ("finalize", FINALIZE),
    ("lion", LION), ("ema", EMA),
];

// ───────────────────────────── Устройство ─────────────────────────────

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    info: wgpu::AdapterInfo,
    error: Arc<Mutex<Option<String>>>,
    /// Есть ли у адаптера SHADER_F16 (только для диагностики, GEMM всегда F32).
    has_f16: bool,
}

type MapReceiver = Receiver<Result<(), wgpu::BufferAsyncError>>;

fn request_adapter(backends: wgpu::Backends) -> Option<wgpu::Adapter> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: None,
        apply_limit_buckets: false,
    }))
    .ok()?;
    let compute = adapter.get_downlevel_capabilities().flags.contains(wgpu::DownlevelFlags::COMPUTE_SHADERS);
    (compute && adapter.get_info().device_type != wgpu::DeviceType::Cpu).then_some(adapter)
}

fn open_gpu() -> Result<Gpu, String> {
    let adapter = request_adapter(wgpu::Backends::VULKAN)
        .or_else(|| request_adapter(wgpu::Backends::all()))
        .ok_or("GPU-адаптер с поддержкой compute не найден")?;
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("trainer"),
        required_features: wgpu::Features::empty(),
        required_limits: adapter.limits(),
        memory_hints: wgpu::MemoryHints::Performance,
        ..Default::default()
    }))
    .map_err(|e| format!("Не удалось создать GPU-устройство: {e}"))?;
    let error = Arc::new(Mutex::new(None));
    let sink = error.clone();
    // Без обработчика wgpu паникует на ошибке валидации или нехватке памяти.
    device.on_uncaptured_error(Arc::new(move |e: wgpu::Error| {
        if let Ok(mut slot) = sink.lock() {
            slot.get_or_insert_with(|| e.to_string());
        }
    }));
    let has_f16 = adapter.features().contains(wgpu::Features::SHADER_F16);
    Ok(Gpu { device, queue, info: adapter.get_info(), error, has_f16 })
}

pub fn probe_gpu() -> Result<String, String> {
    let gpu = open_gpu()?;
    let f16 = if gpu.has_f16 { "есть" } else { "нет" };
    Ok(format!("{} ({:?}, GEMM F32 32x32x16, SHADER_F16: {f16})", gpu.info.name, gpu.info.backend))
}

const STORAGE: wgpu::BufferUsages = wgpu::BufferUsages::STORAGE
    .union(wgpu::BufferUsages::COPY_SRC)
    .union(wgpu::BufferUsages::COPY_DST);

/// Длина в словах, дополненная до кратной vec4.
fn pad4(len: usize) -> usize {
    len.max(4).next_multiple_of(4)
}

impl Gpu {
    fn buf(&self, len: usize) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (pad4(len) * 4) as u64,
            usage: STORAGE,
            mapped_at_creation: false,
        })
    }

    /// Новый буфер wgpu заполнен нулями, поэтому хвост выравнивания нулевой.
    fn init<T: Pod>(&self, data: &[T]) -> wgpu::Buffer {
        let bytes: &[u8] = bytemuck::cast_slice(data);
        let buf = self.buf(bytes.len() / 4);
        self.queue.write_buffer(&buf, 0, bytes);
        buf
    }

    fn check(&self) -> Result<(), String> {
        match self.error.lock() {
            Ok(e) => e.as_ref().map_or(Ok(()), |m| Err(format!("Ошибка GPU: {m}"))),
            Err(_) => Err("Ошибка GPU: mutex повреждён".into()),
        }
    }

    /// Читает несколько буферов (каждый кратен 4 байтам) одним отображением.
    fn read(&self, sources: &[(&wgpu::Buffer, usize)]) -> Result<Vec<u32>, String> {
        let total: usize = sources.iter().map(|s| s.1).sum();
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: (total * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        let mut offset = 0u64;
        for &(src, len) in sources {
            enc.copy_buffer_to_buffer(src, 0, &staging, offset, (len * 4) as u64);
            offset += (len * 4) as u64;
        }
        self.queue.submit(Some(enc.finish()));
        self.map_read(&staging)
    }

    /// Ждёт GPU и читает staging-буфер целиком.
    fn map_read(&self, staging: &wgpu::Buffer) -> Result<Vec<u32>, String> {
        let rx = Self::map_start(staging);
        self.map_finish(staging, &rx, None)
    }

    /// Запрашивает отображение буфера, не блокируя поток.
    fn map_start(staging: &wgpu::Buffer) -> MapReceiver {
        let (tx, rx) = std::sync::mpsc::channel();
        staging.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        rx
    }

    /// Ждёт указанный submit (None — самый последний), читает буфер и снимает отображение.
    fn map_finish(
        &self,
        staging: &wgpu::Buffer,
        rx: &MapReceiver,
        submission: Option<wgpu::SubmissionIndex>,
    ) -> Result<Vec<u32>, String> {
        let wait = match submission {
            Some(index) => wgpu::PollType::Wait { submission_index: Some(index), timeout: None },
            None => wgpu::PollType::wait_indefinitely(),
        };
        let out = self
            .device
            .poll(wait)
            .map_err(|e| format!("Ошибка ожидания GPU: {e}"))
            .and_then(|_| {
                // try_recv: если callback не вызван, поток не должен зависнуть.
                rx.try_recv()
                    .map_err(|_| "GPU не вернул результат".to_string())?
                    .map_err(|e| format!("Ошибка чтения GPU-буфера: {e}"))?;
                let view = staging
                    .slice(..)
                    .get_mapped_range()
                    .map_err(|e| format!("Ошибка отображения GPU-буфера: {e}"))?;
                Ok(bytemuck::cast_slice::<u8, u32>(&view).to_vec())
            });
        // И при ошибке буфер должен остаться пригодным для следующего шага.
        staging.unmap();
        let out = out?;
        self.check()?;
        Ok(out)
    }
}

// ───────────────────────────── Тренер ─────────────────────────────

struct Kernel {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
}

impl Kernel {
    /// Явный layout: binding 0 — dynamic uniform, остальные — storage (как объявлено в WGSL).
    fn new(device: &wgpu::Device, name: &str, prefix: &str, body: &str) -> Self {
        let entry = |binding: u32, ty: wgpu::BufferBindingType, has_dynamic_offset: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset, min_binding_size: None },
            count: None,
        };
        let mut entries = vec![entry(0, wgpu::BufferBindingType::Uniform, true)];
        for (i, line) in body.lines().filter(|l| l.contains("var<storage")).enumerate() {
            let read_only = !line.contains("read_write");
            entries.push(entry(i as u32 + 1, wgpu::BufferBindingType::Storage { read_only }, false));
        }
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(name),
            entries: &entries,
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(name),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let descriptor = wgpu::ShaderModuleDescriptor {
            label: Some(name),
            source: wgpu::ShaderSource::Wgsl(format!("{prefix}{HEADER}{body}").into()),
        };
        let module = if name.starts_with("gemm") {
            // SAFETY: индексы GEMM ограничены размерами M, N, K, а буферы выделены
            // под эти размеры на стороне CPU; все циклы конечны.
            unsafe { device.create_shader_module_trusted(descriptor, wgpu::ShaderRuntimeChecks::unchecked()) }
        } else {
            device.create_shader_module(descriptor)
        };
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(name),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("main"),
            // GEMM сам полностью заполняет тайлы, обнулять память перед каждой группой не нужно.
            compilation_options: wgpu::PipelineCompilationOptions {
                zero_initialize_workgroup_memory: false,
                ..Default::default()
            },
            cache: None,
        });
        Kernel { pipeline, layout }
    }
}

type Kernels = HashMap<&'static str, Kernel>;

/// Ключ: имя шейдера и адреса привязанных буферов. Кэш очищается при любой
/// замене или перемещении буферов, иначе по старому адресу нашлась бы чужая группа.
const MAX_BUFS: usize = 8;
type BindCache = HashMap<(&'static str, [usize; MAX_BUFS]), wgpu::BindGroup>;

struct Op<'a> {
    name: &'static str,
    bufs: [Option<&'a wgpu::Buffer>; MAX_BUFS],
    groups: (u32, u32),
}

/// Список команд всего шага. Параметры U всех dispatch'ей лежат в одном
/// выровненном массиве: i-й dispatch читает его со смещения i * stride.
struct Recorder<'a> {
    stride: usize,
    uniforms: Vec<u8>,
    ops: Vec<Op<'a>>,
}

impl<'a> Recorder<'a> {
    /// `uniforms` — память прошлого шага, `ops` — ожидаемое число dispatch'ей.
    fn new(align: usize, mut uniforms: Vec<u8>, ops: usize) -> Self {
        uniforms.clear();
        Recorder {
            stride: std::mem::size_of::<U>().next_multiple_of(align.max(1)),
            uniforms,
            ops: Vec::with_capacity(ops),
        }
    }

    fn run(&mut self, name: &'static str, u: U, bufs: &[&'a wgpu::Buffer], groups: (u32, u32)) {
        let start = self.uniforms.len();
        self.uniforms.extend_from_slice(bytemuck::bytes_of(&u));
        self.uniforms.resize(start + self.stride, 0);
        let mut fixed = [None; MAX_BUFS];
        for (dst, &src) in fixed[..bufs.len()].iter_mut().zip(bufs) {
            *dst = Some(src);
        }
        self.ops.push(Op { name, bufs: fixed, groups });
    }

    fn encode(
        &self,
        device: &wgpu::Device,
        kernels: &Kernels,
        uniform: &wgpu::Buffer,
        cache: &mut BindCache,
        enc: &mut wgpu::CommandEncoder,
    ) {
        if self.ops.is_empty() {
            return;
        }
        let mut offset = 0u32;
        // Все dispatch'и шага — в одном compute pass.
        let mut pass = enc.begin_compute_pass(&Default::default());
        for Op { name, bufs, groups } in &self.ops {
                let kernel = &kernels[name];
                let key = (*name, bufs.map(|b| b.map_or(0, |b| b as *const wgpu::Buffer as usize)));
                let bind = cache.entry(key).or_insert_with(|| {
                    let mut entries = Vec::with_capacity(MAX_BUFS + 1);
                    entries.push(wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: uniform,
                            offset: 0,
                            size: wgpu::BufferSize::new(std::mem::size_of::<U>() as u64),
                        }),
                    });
                    entries.extend(bufs.iter().flatten().enumerate().map(|(i, b)| wgpu::BindGroupEntry {
                        binding: i as u32 + 1,
                        resource: b.as_entire_binding(),
                    }));
                    device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &kernel.layout,
                        entries: &entries,
                    })
                });
                pass.set_pipeline(&kernel.pipeline);
                pass.set_bind_group(0, &*bind, &[offset]);
                pass.dispatch_workgroups(groups.0, groups.1, 1);
                offset += self.stride as u32;
        }
    }
}

fn uniform_buffer(device: &wgpu::Device, size: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("uniforms"),
        size: size as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// Записывает данные в буфер, расширяя его при нехватке места. true — буфер заменён.
fn upload<T: Pod>(gpu: &Gpu, buf: &mut wgpu::Buffer, data: &[T]) -> bool {
    let bytes: &[u8] = bytemuck::cast_slice(data);
    let grow = buf.size() < bytes.len() as u64;
    if grow {
        *buf = gpu.buf((bytes.len() / 4).next_power_of_two());
    }
    gpu.queue.write_buffer(buf, 0, bytes);
    grow
}

/// Сетка для построчного шейдера с workgroup_size(32): x — столбцы, y — строки.
fn grid(cols: usize, rows: usize) -> (u32, u32) {
    (cols.div_ceil(32).max(1) as u32, rows as u32)
}

/// CPU-буферы prepare, переиспользуются между шагами.
#[derive(Default)]
struct Scratch {
    ids: Vec<u32>,
    seq: Vec<[u32; 2]>,
    m_row: Vec<u32>,
    targets: Vec<u32>,
    off: Vec<u32>,
    fill: Vec<u32>,
    pos: Vec<u32>,
}

/// Сетка workgroup'ов для поэлементного шейдера с workgroup_size(64).
fn linear(n: usize) -> (u32, u32) {
    let groups = n.div_ceil(64).max(1);
    let y = groups.div_ceil(32768);
    (groups.div_ceil(y) as u32, y as u32)
}

/// Одна workgroup из 64 потоков на строку (столбец). До 32768 это (n, 1),
/// дальше сетка 2D, чтобы не превысить лимит dispatch по одной оси.
fn per_item(n: usize) -> (u32, u32) {
    let y = n.div_ceil(32768).max(1);
    (n.div_ceil(y) as u32, y as u32)
}

fn ua(a: usize) -> U {
    U { a: a as u32, ..Default::default() }
}

fn uab(a: usize, b: usize) -> U {
    U { a: a as u32, b: b as u32, ..Default::default() }
}

struct Tensor {
    len: usize,
    decay: f32,
    p: wgpu::Buffer,
    g: wgpu::Buffer,
    m: wgpu::Buffer,
    e: wgpu::Buffer,
}

struct LayerBufs {
    r1: wgpu::Buffer,
    ln1o: wgpu::Buffer,
    g: wgpu::Buffer,
    ht: wgpu::Buffer,
    h: wgpu::Buffer,
    m1: wgpu::Buffer,
    xa: wgpu::Buffer,
    r2: wgpu::Buffer,
    ln2o: wgpu::Buffer,
    z: wgpu::Buffer,
    a: wgpu::Buffer,
    m2: wgpu::Buffer,
}

/// Рабочие буферы forward/backward; переиспользуются между микро-батчами.
struct Workspace {
    rows: usize,
    x: Vec<wgpu::Buffer>,
    layers: Vec<LayerBufs>,
    y: wgpu::Buffer,
    rf: wgpu::Buffer,
    hidden: wgpu::Buffer,
    hm: wgpu::Buffer,
    logits: wgpu::Buffer,
    losses: wgpu::Buffer,
    inv: wgpu::Buffer,
    t1m: wgpu::Buffer,
    dx: wgpu::Buffer,
    masked: wgpu::Buffer,
    dz: wgpu::Buffer,
    t2: wgpu::Buffer,
    dg: wgpu::Buffer,
    dht: wgpu::Buffer,
}

impl Workspace {
    fn new(gpu: &Gpu, rows: usize, l: usize, d: usize, ff: usize, v: usize) -> Self {
        let rd = || gpu.buf(rows * d);
        let layers = (0..l)
            .map(|_| LayerBufs {
                r1: gpu.buf(rows),
                ln1o: rd(),
                g: rd(),
                ht: rd(),
                h: rd(),
                m1: rd(),
                xa: rd(),
                r2: gpu.buf(rows),
                ln2o: rd(),
                z: gpu.buf(rows * ff),
                a: gpu.buf(rows * ff),
                m2: rd(),
            })
            .collect();
        Workspace {
            rows,
            x: (0..=l).map(|_| rd()).collect(),
            layers,
            y: rd(),
            rf: gpu.buf(rows),
            hidden: rd(),
            hm: rd(),
            // Логиты; после LOSS тот же буфер содержит dL.
            logits: gpu.buf(rows * v),
            losses: gpu.buf(rows * 2),
            inv: gpu.buf(4),
            t1m: rd(),
            dx: rd(),
            masked: rd(),
            dz: gpu.buf(rows * ff),
            t2: rd(),
            dg: rd(),
            dht: rd(),
        }
    }
}

/// Размеры одного микро-батча; его данные лежат в `micro_pool[slot]`.
struct Micro {
    slot: usize,
    rows: usize,
    seqs: usize,
    masked: usize,
}

/// Переиспользуемые индексные буферы (только токены до конца каждой строки).
struct MicroBufs {
    ids: wgpu::Buffer,
    seq: wgpu::Buffer,
    m_row: wgpu::Buffer,
    targets: wgpu::Buffer,
    off: wgpu::Buffer,
    pos: wgpu::Buffer,
}

impl MicroBufs {
    fn new(gpu: &Gpu) -> Self {
        MicroBufs {
            ids: gpu.buf(4),
            seq: gpu.buf(4),
            m_row: gpu.buf(4),
            targets: gpu.buf(4),
            off: gpu.buf(4),
            pos: gpu.buf(4),
        }
    }
}

/// Незавершённый readback и счётчики. Лежит в Mutex, потому что
/// sync_to_model и export_opt принимают &self, но обязаны дочитать шаг.
#[derive(Default)]
struct Progress {
    /// (слот staging, lr шага, выполнялась ли EMA).
    pending: Option<(usize, f32, bool)>,
    /// Receiver и submit незавершённого шага.
    waiter: Option<(MapReceiver, Option<wgpu::SubmissionIndex>)>,
    /// Результат, дочитанный flush'ем и ещё не отданный из train_group.
    ready: Option<(f32, f32, bool)>,
    opt_t: u64,
    ema_t: u64,
}

impl Progress {
    /// Дожидается незавершённого шага (если он есть) и учитывает его результат.
    fn flush(&mut self, gpu: &Gpu, staging: &[wgpu::Buffer; 2]) -> Result<(), String> {
        if let Some(result) = self.take_step(gpu, staging)? {
            self.ready = Some(result);
        }
        Ok(())
    }

    fn take_step(&mut self, gpu: &Gpu, staging: &[wgpu::Buffer; 2]) -> Result<Option<(f32, f32, bool)>, String> {
        let (Some((slot, _lr, ema)), Some((rx, submission))) = (self.pending.take(), self.waiter.take()) else {
            return Ok(None);
        };
        let out = gpu.map_finish(&staging[slot], &rx, submission)?;
        let (norm, ok) = (f32::from_bits(out[1]), f32::from_bits(out[2]) > 0.5);
        if !ok {
            return Ok(Some((f32::NAN, norm, false)));
        }
        let rejected = out[4] > 0;
        self.opt_t += 1;
        if !rejected && ema {
            self.ema_t += 1;
        }
        Ok(Some((f32::from_bits(out[3]), norm, rejected)))
    }
}

pub struct GpuTrainer {
    gpu: Gpu,
    kernels: Kernels,
    /// Сторона выходного тайла GEMM.
    gemm_tile: usize,
    /// Ширина T в построчных шейдерах: 4, если d и ff кратны 4, иначе 1.
    w: usize,
    scratch: Scratch,
    uniform_data: Vec<u8>,
    op_count: usize,
    d: usize,
    ff: usize,
    v: usize,
    idx: Vec<[usize; 9]>,
    tensors: Vec<Tensor>,
    ws: Option<Workspace>,
    micro_pool: Vec<MicroBufs>,
    bind_cache: BindCache,
    /// Адрес тренера на момент заполнения кэша (часть буферов лежит прямо в структуре).
    anchor: usize,
    state: wgpu::Buffer,
    scalars: wgpu::Buffer,
    rejected: wgpu::Buffer,
    parts: wgpu::Buffer,
    uniform_buf: wgpu::Buffer,
    staging: [wgpu::Buffer; 2],
    step_idx: u64,
    progress: Mutex<Progress>,
    ema_decay: f64,
}

impl GpuTrainer {
    pub fn new(model: &TransformerLM, wd: f32, ema_decay: f64) -> Result<Self, String> {
        let cfg = &model.cfg;
        if cfg.d == 0 || cfg.ff == 0 || cfg.v == 0 {
            return Err("Некорректная конфигурация модели".into());
        }
        // Повторяет порядок создания параметров в TransformerLM::new.
        let unique = cfg.unique_count().max(1);
        let mut idx: Vec<[usize; 9]> = Vec::with_capacity(cfg.l);
        let mut next = 1;
        for l in 0..cfg.l {
            let mut row = [0; 9];
            for k in 0..9 {
                let owner = if k == LN1W || k == LN2W { l } else { l % unique };
                if owner < l {
                    row[k] = idx[owner][k];
                } else {
                    row[k] = next;
                    next += 1;
                }
            }
            idx.push(row);
        }
        if model.params.len() != next + 1 || model.names.len() != model.params.len() {
            return Err("Число тензоров не совпадает с конфигурацией".into());
        }

        let gpu = open_gpu()?;
        let biggest = model.params.iter().map(Vec::len).max().unwrap_or(0) * 4;
        if biggest > gpu.device.limits().max_storage_buffer_binding_size as usize {
            return Err("Тензор модели не помещается в storage-буфер GPU".into());
        }

        let scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let gemm_tile = 32;
        let w = if cfg.d % 4 == 0 && cfg.ff % 4 == 0 { 4 } else { 1 };
        // GEMM и LOSS собираются из общего тела и вариантной части.
        let gemms = GEMMS.map(|(name, c, scale)| (name, format!("{GEMM}{c}{scale}")));
        let loss = format!("{LOSS}{}", if cfg.v % 4 == 0 { LOSS_VEC4 } else { LOSS_SCALAR });
        let kernels: Kernels = SHADERS
            .iter()
            .copied()
            .chain(gemms.iter().map(|(name, body)| (*name, body.as_str())))
            .chain([("loss", loss.as_str())])
            .map(|(name, body)| {
                // drop_res поэлементный и работает с vec4 при любых размерах.
                let prefix = if w == 4 || name == "drop_res" { PREFIX_VEC4 } else { PREFIX_SCALAR };
                (name, Kernel::new(&gpu.device, name, prefix, body))
            })
            .collect();
        if let Some(e) = pollster::block_on(scope.pop()) {
            return Err(format!("Ошибка компиляции WGSL: {e}"));
        }

        let tensors = model
            .params
            .iter()
            .zip(&model.names)
            .map(|(w, name)| {
                let leaf = name.rsplit('.').next().unwrap_or(name);
                Tensor {
                    len: w.len(),
                    decay: if !NO_DECAY.contains(&leaf) && wd > 0.0 { wd } else { 0.0 },
                    p: gpu.init(w),
                    g: gpu.buf(w.len()),
                    m: gpu.buf(w.len()),
                    e: gpu.init(w),
                }
            })
            .collect();

        let (state, scalars, rejected) = (gpu.buf(4), gpu.buf(4), gpu.buf(4));
        let parts = gpu.buf(PARTS as usize * 2);
        let align = gpu.device.limits().min_uniform_buffer_offset_alignment as usize;
        let uniform_buf = uniform_buffer(&gpu.device, 512 * std::mem::size_of::<U>().next_multiple_of(align.max(1)));
        // scalars (4 слова) + rejected (1 слово).
        let staging: [wgpu::Buffer; 2] = std::array::from_fn(|_| {
            gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("step readback"),
                size: 5 * 4,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        gpu.check()?;
        Ok(GpuTrainer {
            kernels,
            gemm_tile,
            w,
            scratch: Scratch::default(),
            uniform_data: Vec::new(),
            op_count: 0,
            uniform_buf,
            staging,
            d: cfg.d,
            ff: cfg.ff,
            v: cfg.v,
            idx,
            tensors,
            ws: None,
            micro_pool: Vec::new(),
            bind_cache: HashMap::new(),
            anchor: 0,
            state,
            scalars,
            rejected,
            parts,
            step_idx: 0,
            progress: Mutex::new(Progress::default()),
            ema_decay,
            gpu,
        })
    }

    pub fn restore_opt(&mut self, opt_m: &[f32], opt_t: u64) {
        // Несовпадающий размер (другая модель) игнорируется, как в model.rs.
        if opt_m.len() != self.tensors.iter().map(|t| t.len).sum::<usize>() {
            return;
        }
        // Старый шаг не должен увеличить opt_t после восстановления.
        // Ошибка чтения сохраняется в gpu.error и всплывёт в следующем вызове.
        let _ = self.flush_pending();
        let mut offset = 0;
        for t in &self.tensors {
            self.gpu.queue.write_buffer(&t.m, 0, bytemuck::cast_slice(&opt_m[offset..offset + t.len]));
            offset += t.len;
        }
        self.progress_mut().opt_t = opt_t;
    }

    fn progress_mut(&mut self) -> &mut Progress {
        self.progress.get_mut().unwrap_or_else(|e| e.into_inner())
    }

    /// Дочитывает последний незавершённый staging-буфер.
    fn flush_pending(&mut self) -> Result<(), String> {
        let progress = self.progress.get_mut().unwrap_or_else(|e| e.into_inner());
        progress.flush(&self.gpu, &self.staging)
    }

    /// То же для методов с &self; возвращает guard для чтения счётчиков.
    fn flushed(&self) -> Result<std::sync::MutexGuard<'_, Progress>, String> {
        let mut progress = self.progress.lock().unwrap_or_else(|e| e.into_inner());
        progress.flush(&self.gpu, &self.staging)?;
        Ok(progress)
    }

    fn prepare(&mut self, bt: &Batch, slot: usize) -> Result<Option<Micro>, String> {
        let mut sc = std::mem::take(&mut self.scratch);
        let result = self.prepare_with(bt, slot, &mut sc);
        self.scratch = sc;
        result
    }

    fn prepare_with(&mut self, bt: &Batch, slot: usize, sc: &mut Scratch) -> Result<Option<Micro>, String> {
        let n = bt.b * bt.t;
        if bt.ids.len() != n || bt.targets.len() != n || bt.mask.len() != n {
            return Err("Некорректный размер батча".into());
        }
        let Scratch { ids, seq, m_row, targets, off, fill, pos } = sc;
        ids.clear();
        seq.clear();
        m_row.clear();
        targets.clear();
        for b in 0..bt.b {
            let base = b * bt.t;
            let len = (0..bt.t).rev().find(|&i| bt.mask[base + i]).map_or(0, |i| i + 1);
            let start = ids.len() as u32;
            seq.push([start, len as u32]);
            for i in base..base + len {
                if bt.ids[i] >= self.v || bt.targets[i] >= self.v {
                    return Err("Токен вне словаря".into());
                }
                if bt.mask[i] {
                    m_row.push(ids.len() as u32);
                    targets.push(bt.targets[i] as u32);
                }
                ids.push(bt.ids[i] as u32);
            }
        }
        if m_row.is_empty() {
            return Ok(None);
        }
        // Позиции, сгруппированные по токену, для градиента эмбеддинга.
        off.clear();
        off.resize(self.v + 1, 0);
        for &id in ids.iter() {
            off[id as usize + 1] += 1;
        }
        for i in 1..off.len() {
            off[i] += off[i - 1];
        }
        fill.clone_from(off);
        pos.clear();
        pos.resize(ids.len(), 0);
        for (i, &id) in ids.iter().enumerate() {
            pos[fill[id as usize] as usize] = i as u32;
            fill[id as usize] += 1;
        }
        if slot == self.micro_pool.len() {
            self.micro_pool.push(MicroBufs::new(&self.gpu));
            // Vec мог переместиться в памяти.
            self.bind_cache.clear();
        }
        let gpu = &self.gpu;
        let bufs = &mut self.micro_pool[slot];
        let mut grown = false;
        grown |= upload(gpu, &mut bufs.ids, ids);
        grown |= upload(gpu, &mut bufs.seq, seq);
        grown |= upload(gpu, &mut bufs.m_row, m_row);
        grown |= upload(gpu, &mut bufs.targets, targets);
        grown |= upload(gpu, &mut bufs.off, off);
        grown |= upload(gpu, &mut bufs.pos, pos);
        if grown {
            self.bind_cache.clear();
        }
        Ok(Some(Micro { slot, rows: ids.len(), seqs: seq.len(), masked: m_row.len() }))
    }

    /// C[m×n] = A·B (+C); a_step и b_step — шаги по (строке, столбцу).
    #[allow(clippy::too_many_arguments)]
    fn gemm<'a>(
        &self,
        rec: &mut Recorder<'a>,
        (m, k, n): (usize, usize, usize),
        a: &'a wgpu::Buffer,
        a_step: (usize, usize),
        b: &'a wgpu::Buffer,
        b_step: (usize, usize),
        c: &'a wgpu::Buffer,
        acc: bool,
    ) {
        let name = if n % 4 == 0 { "gemm_v4" } else { "gemm" };
        self.gemm_run(rec, name, (m, k, n), a_step, b_step, acc, &[a, b, c]);
    }

    /// Как gemm, но произведение умножается на inv[0] (накопленное C не масштабируется).
    #[allow(clippy::too_many_arguments)]
    fn gemm_inv<'a>(
        &self,
        rec: &mut Recorder<'a>,
        (m, k, n): (usize, usize, usize),
        a: &'a wgpu::Buffer,
        a_step: (usize, usize),
        b: &'a wgpu::Buffer,
        b_step: (usize, usize),
        c: &'a wgpu::Buffer,
        acc: bool,
        inv: &'a wgpu::Buffer,
    ) {
        let name = if n % 4 == 0 { "gemm_v4_inv" } else { "gemm_inv" };
        self.gemm_run(rec, name, (m, k, n), a_step, b_step, acc, &[a, b, c, inv]);
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_run<'a>(
        &self,
        rec: &mut Recorder<'a>,
        name: &'static str,
        (m, k, n): (usize, usize, usize),
        a_step: (usize, usize),
        b_step: (usize, usize),
        acc: bool,
        bufs: &[&'a wgpu::Buffer],
    ) {
        let u = U {
            a: m as u32,
            b: n as u32,
            c: k as u32,
            d: b_step.1 as u32,
            e: acc as u32,
            f: a_step.0 as u32,
            g: a_step.1 as u32,
            h: b_step.0 as u32,
            ..Default::default()
        };
        let groups = (n.div_ceil(self.gemm_tile) as u32, m.div_ceil(self.gemm_tile) as u32);
        rec.run(name, u, bufs, groups);
    }

    /// Forward + loss + backward одного микро-батча; градиенты накапливаются.
    fn encode_micro<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        ws: &'a Workspace,
        mb: &Micro,
        bufs: &'a MicroBufs,
        drop_p: f32,
        ls: f32,
        seed: u32,
    ) {
        let (d, ff, v) = (self.d, self.ff, self.v);
        let (r, q) = (mb.rows, mb.masked);
        let t = &self.tensors;
        let emb = &t[0].p;
        let last = &t[t.len() - 1];
        let rows_groups = per_item(r);
        let w = self.w;
        // Число vec4 в буфере из n элементов.
        let v4 = |n: usize| n.div_ceil(4);
        let drop = drop_p > 0.0;
        macro_rules! run {
            ($name:expr, $u:expr, $bufs:expr, $groups:expr) => {
                rec.run($name, $u, $bufs, $groups)
            };
        }

        run!("gather", uab(r, d), &[emb, &bufs.ids, &ws.x[0]], grid(d / w, r));

        for (l, s) in ws.layers.iter().enumerate() {
            let id = self.idx[l];
            let (x, out) = (&ws.x[l], &ws.x[l + 1]);
            run!("ln_fwd", uab(r, d), &[x, &t[id[LN1W]].p, &s.r1, &s.ln1o], rows_groups);
            self.gemm(rec, (r, d, d), &s.ln1o, (d, 1), &t[id[WZ]].p, (d, 1), &s.g, false);
            self.gemm(rec, (r, d, d), &s.ln1o, (d, 1), &t[id[WH]].p, (d, 1), &s.ht, false);
            run!("gru_fwd", uab(mb.seqs, d), &[&s.g, &s.ht, &t[id[BZ]].p, &bufs.seq, &s.h], grid(d / w, mb.seqs));
            if drop {
                let u = U { a: v4(r * d) as u32, b: seed, c: 2 * l as u32, x: drop_p, ..Default::default() };
                run!("drop_res", u, &[x, &s.h, &s.m1, &s.xa], linear(v4(r * d)));
            } else {
                run!("res", ua(v4(r * d)), &[x, &s.h, &s.xa], linear(v4(r * d)));
            }

            run!("ln_fwd", uab(r, d), &[&s.xa, &t[id[LN2W]].p, &s.r2, &s.ln2o], rows_groups);
            self.gemm(rec, (r, d, ff), &s.ln2o, (d, 1), &t[id[W1]].p, (ff, 1), &s.z, false);
            run!("bias_relu2", uab(r, ff), &[&t[id[B1]].p, &s.z, &s.a], grid(ff / w, r));
            self.gemm(rec, (r, ff, d), &s.a, (ff, 1), &t[id[W2]].p, (d, 1), &ws.y, false);
            if drop {
                let u = U { a: r as u32, b: seed, c: 2 * l as u32 + 1, d: d as u32, x: drop_p, ..Default::default() };
                run!("bias_drop_res", u, &[&t[id[B2]].p, &s.xa, &ws.y, &s.m2, out], grid(d / w, r));
            } else {
                let u = U { a: r as u32, d: d as u32, ..Default::default() };
                run!("bias_res", u, &[&t[id[B2]].p, &s.xa, &ws.y, out], grid(d / w, r));
            }
        }

        // Выход: lnfw, только позиции с mask, связанные веса V×d.
        let top = &ws.x[ws.layers.len()];
        run!("ln_fwd", uab(r, d), &[top, &last.p, &ws.rf, &ws.hidden], rows_groups);
        run!("gather", uab(q, d), &[&ws.hidden, &bufs.m_row, &ws.hm], grid(d / w, q));
        self.gemm(rec, (q, d, v), &ws.hm, (d, 1), emb, (1, d), &ws.logits, false);

        let u = U { a: v as u32, b: q as u32, x: ls.max(0.0), ..Default::default() };
        run!("loss", u, &[&bufs.targets, &ws.logits, &ws.losses], per_item(q));
        run!("loss_sum", uab(0, q), &[&ws.losses, &ws.inv, &self.state], (1, 1));

        // Backward: эмбеддинг как выходная матрица.
        self.gemm_inv(rec, (q, v, d), &ws.logits, (v, 1), emb, (d, 1), &ws.t1m, false, &ws.inv);
        self.gemm_inv(rec, (v, q, d), &ws.logits, (1, v), &ws.hm, (d, 1), &t[0].g, true, &ws.inv);
        run!("scatter", uab(q, d), &[&ws.t1m, &bufs.m_row, &ws.t2], grid(d / w, q));
        run!("ln_bwd", uab(r, d), &[&ws.t2, top, &last.p, &ws.rf, &ws.dx], rows_groups);
        run!("ln_gw", uab(r, d), &[&ws.t2, top, &ws.rf, &last.g], per_item(d.div_ceil(8)));

        for (l, s) in ws.layers.iter().enumerate().rev() {
            let id = self.idx[l];
            // Без dropout маска равна 1: берём dx напрямую (он не меняется, пока читается).
            let masked = if drop {
                run!("mul", ua(v4(r * d)), &[&ws.dx, &s.m2, &ws.masked], linear(v4(r * d)));
                &ws.masked
            } else {
                &ws.dx
            };
            self.gemm(rec, (r, d, ff), masked, (d, 1), &t[id[W2]].p, (1, d), &ws.dz, false);
            self.gemm(rec, (ff, r, d), &s.a, (1, ff), masked, (d, 1), &t[id[W2]].g, true);
            run!("col_sum", uab(r, d), &[masked, &t[id[B2]].g], per_item(d.div_ceil(8)));
            run!("relu2_bwd", ua(v4(r * ff)), &[&s.z, &ws.dz], linear(v4(r * ff)));
            self.gemm(rec, (r, ff, d), &ws.dz, (ff, 1), &t[id[W1]].p, (1, ff), &ws.t2, false);
            self.gemm(rec, (d, r, ff), &s.ln2o, (1, d), &ws.dz, (ff, 1), &t[id[W1]].g, true);
            run!("col_sum", uab(r, ff), &[&ws.dz, &t[id[B1]].g], per_item(ff.div_ceil(8)));
            let acc = U { a: r as u32, b: d as u32, c: 1, ..Default::default() };
            run!("ln_bwd", acc, &[&ws.t2, &s.xa, &t[id[LN2W]].p, &s.r2, &ws.dx], rows_groups);
            run!("ln_gw", uab(r, d), &[&ws.t2, &s.xa, &s.r2, &t[id[LN2W]].g], per_item(d.div_ceil(8)));

            let masked = if drop {
                run!("mul", ua(v4(r * d)), &[&ws.dx, &s.m1, &ws.masked], linear(v4(r * d)));
                &ws.masked
            } else {
                &ws.dx
            };
            run!("gru_bwd", uab(mb.seqs, d),
                &[masked, &s.g, &s.ht, &t[id[BZ]].p, &s.h, &bufs.seq, &ws.dg, &ws.dht],
                grid(d / w, mb.seqs));
            self.gemm(rec, (r, d, d), &ws.dg, (d, 1), &t[id[WZ]].p, (1, d), &ws.t2, false);
            self.gemm(rec, (r, d, d), &ws.dht, (d, 1), &t[id[WH]].p, (1, d), &ws.t2, true);
            self.gemm(rec, (d, r, d), &s.ln1o, (1, d), &ws.dg, (d, 1), &t[id[WZ]].g, true);
            self.gemm(rec, (d, r, d), &s.ln1o, (1, d), &ws.dht, (d, 1), &t[id[WH]].g, true);
            run!("col_sum", uab(r, d), &[&ws.dg, &t[id[BZ]].g], per_item(d.div_ceil(8)));
            run!("ln_bwd", acc, &[&ws.t2, &ws.x[l], &t[id[LN1W]].p, &s.r1, &ws.dx], rows_groups);
            run!("ln_gw", uab(r, d), &[&ws.t2, &ws.x[l], &s.r1, &t[id[LN1W]].g], per_item(d.div_ceil(8)));
        }

        run!("emb_add", uab(v, d), &[&ws.dx, &bufs.off, &bufs.pos, &t[0].g], per_item(v));
    }

    /// Группа grad_accum → один шаг Lion + EMA.
    ///
    /// Конвейер: возвращает результат ПРЕДЫДУЩЕГО шага, не дожидаясь текущего.
    /// Самый первый вызов возвращает (0.0, 0.0, false).
    ///
    /// Возвращает (mean_loss, grad_norm, rejected). rejected = часть обновлений дала
    /// NaN/Inf (повод уменьшить LR). mean_loss = NaN означает, что шаг пропущен целиком.
    #[allow(clippy::too_many_arguments)]
    pub fn train_group(
        &mut self,
        micro_batches: &[Batch],
        lr: f32,
        max_norm: f32,
        drop_p: f32,
        label_smoothing: f32,
        frozen: &[bool],
        seed: u32,
    ) -> Result<(f32, f32, bool), String> {
        self.gpu.check()?;
        if frozen.len() != self.tensors.len() {
            return Err("Длина frozen не совпадает с числом тензоров".into());
        }
        if !(drop_p < 1.0) {
            return Err("Dropout должен быть меньше 1".into());
        }

        let anchor = self as *const Self as usize;
        if self.anchor != anchor {
            self.bind_cache.clear();
            self.anchor = anchor;
        }

        // 1. Все микро-батчи готовятся до записи команд.
        let mut micros: Vec<(usize, Micro)> = Vec::with_capacity(micro_batches.len());
        for (i, bt) in micro_batches.iter().enumerate() {
            if let Some(mb) = self.prepare(bt, micros.len())? {
                micros.push((i, mb));
            }
        }
        let max_rows = micros.iter().map(|x| x.1.rows).max().unwrap_or(0);
        // Построчные шейдеры идут по оси y, а она ограничена лимитом dispatch.
        let max_dim = self.gpu.device.limits().max_compute_workgroups_per_dimension as usize;
        if max_rows > max_dim || micros.iter().any(|x| x.1.seqs > max_dim) {
            return Err("Батч слишком велик для GPU: уменьшите batch или длину".into());
        }
        if max_rows > 0 && self.ws.as_ref().map_or(true, |w| w.rows < max_rows) {
            let rows = max_rows.next_power_of_two();
            let limit = self.gpu.device.limits().max_storage_buffer_binding_size as usize;
            if rows * self.d.max(self.ff).max(self.v) * 4 > limit {
                return Err("Батч слишком велик для GPU: уменьшите batch или длину".into());
            }
            self.bind_cache.clear();
            self.ws = None;
            self.ws = Some(Workspace::new(&self.gpu, rows, self.idx.len(), self.d, self.ff, self.v));
        }

        // 2. Список команд всего шага.
        // Кэш временно вынимается: Recorder держит заимствование self.
        let mut cache = std::mem::take(&mut self.bind_cache);
        // Предыдущий шаг ещё не прочитан: считаем, что его EMA выполнится.
        let progress = self.progress_mut();
        let ema_t = progress.ema_t + u64::from(progress.pending.is_some_and(|p| p.2));
        let decay = self.ema_decay.min((2.0 + ema_t as f64) / (11.0 + ema_t as f64));
        let trainable: usize = self.tensors.iter().zip(frozen).filter(|x| !*x.1).map(|x| x.0.len).sum();
        let align = self.gpu.device.limits().min_uniform_buffer_offset_alignment as usize;
        let uniform_data = std::mem::take(&mut self.uniform_data);
        let mut rec = Recorder::new(align, uniform_data, self.op_count);
        if let Some(ws) = self.ws.as_ref() {
            for (i, mb) in &micros {
                let n = (mb.rows * self.d).div_ceil(4);
                rec.run("zero", ua(n), &[&ws.t2], linear(n));
                let micro_seed = seed ^ (*i as u32).wrapping_mul(0x9E37_79B9);
                let bufs = &self.micro_pool[mb.slot];
                self.encode_micro(&mut rec, ws, mb, bufs, drop_p.max(0.0), label_smoothing, micro_seed);
            }
        }
        for (t, _) in self.tensors.iter().zip(frozen).filter(|x| !*x.1) {
            rec.run("sumsq", ua(t.len.div_ceil(4)), &[&t.g, &self.parts], (PARTS / 64, 1));
            rec.run("sq_add", ua(PARTS as usize), &[&self.parts, &self.state], (1, 1));
        }
        let u = U { a: trainable as u32, x: max_norm, ..Default::default() };
        rec.run("finalize", u, &[&self.state, &self.scalars], (1, 1));
        for (t, _) in self.tensors.iter().zip(frozen).filter(|x| !*x.1) {
            let u = U { a: t.len.div_ceil(4) as u32, x: lr, y: t.decay, z: LION_B1, w: LION_B2, ..Default::default() };
            let bufs = [&t.g, &self.scalars, &t.p, &t.m, &self.rejected];
            rec.run("lion", u, &bufs, linear(t.len.div_ceil(4)));
        }
        if self.ema_decay > 0.0 {
            for t in &self.tensors {
                let u = U { a: t.len.div_ceil(4) as u32, x: 1.0 - decay as f32, ..Default::default() };
                let bufs = [&t.p, &self.scalars, &self.rejected, &t.e];
                rec.run("ema", u, &bufs, linear(t.len.div_ceil(4)));
            }
        }

        // 3. Одна загрузка uniform, один encoder, один submit.
        let grown = (rec.uniforms.len() as u64 > self.uniform_buf.size())
            .then(|| uniform_buffer(&self.gpu.device, rec.uniforms.len().next_power_of_two()));
        let uniform = grown.as_ref().unwrap_or(&self.uniform_buf);
        if grown.is_some() {
            cache.clear();
        }
        self.gpu.queue.write_buffer(uniform, 0, &rec.uniforms);
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        for t in &self.tensors {
            enc.clear_buffer(&t.g, 0, None);
        }
        enc.clear_buffer(&self.state, 0, None);
        enc.clear_buffer(&self.rejected, 0, None);
        rec.encode(&self.gpu.device, &self.kernels, uniform, &mut cache, &mut enc);
        let slot = (self.step_idx % 2) as usize;
        enc.copy_buffer_to_buffer(&self.scalars, 0, &self.staging[slot], 0, 16);
        enc.copy_buffer_to_buffer(&self.rejected, 0, &self.staging[slot], 16, 4);
        // .into(): подходит и для submit → SubmissionIndex, и для → Option<SubmissionIndex>.
        let submission: Option<wgpu::SubmissionIndex> = self.gpu.queue.submit(Some(enc.finish())).into();
        let rx = Gpu::map_start(&self.staging[slot]);
        let op_count = rec.ops.len();
        // Забираем память uniform'ов; заимствования self заканчиваются здесь.
        let Recorder { uniforms: uniform_data, .. } = rec;
        self.uniform_data = uniform_data;
        self.op_count = op_count;
        // Только после drop(rec): до него self заимствован.
        self.step_idx += 1;
        self.bind_cache = cache;
        if let Some(buf) = grown {
            self.uniform_buf = buf;
        }

        let ema = self.ema_decay > 0.0;
        let progress = self.progress.get_mut().unwrap_or_else(|e| e.into_inner());
        // Ждём только прошлый submit: текущий продолжает считаться на GPU.
        let previous = progress.take_step(&self.gpu, &self.staging);
        // Текущий шаг регистрируется даже при ошибке чтения прошлого.
        progress.pending = Some((slot, lr, ema));
        progress.waiter = Some((rx, submission));
        let ready = progress.ready.take();
        Ok(previous?.or(ready).unwrap_or((0.0, 0.0, false)))
    }

    pub fn sync_to_model(&self, model: &mut TransformerLM, use_ema: bool) -> Result<(), String> {
        if model.params.len() != self.tensors.len()
            || model.params.iter().zip(&self.tensors).any(|(p, t)| p.len() != t.len)
        {
            return Err("Модель не соответствует GPU-тренеру".into());
        }
        // Flush обязателен и при use_ema = false.
        let ema_t = self.flushed()?.ema_t;
        let ema = use_ema && ema_t > 0;
        let sources: Vec<(&wgpu::Buffer, usize)> =
            self.tensors.iter().map(|t| (if ema { &t.e } else { &t.p }, t.len)).collect();
        let data = self.gpu.read(&sources)?;
        let mut offset = 0;
        for p in &mut model.params {
            let n = p.len();
            p.copy_from_slice(bytemuck::cast_slice(&data[offset..offset + n]));
            offset += n;
        }
        Ok(())
    }

    pub fn export_opt(&self) -> Result<(Vec<f32>, u64), String> {
        let opt_t = self.flushed()?.opt_t;
        if opt_t == 0 {
            return Ok((Vec::new(), 0));
        }
        let sources: Vec<(&wgpu::Buffer, usize)> = self.tensors.iter().map(|t| (&t.m, t.len)).collect();
        let data = self.gpu.read(&sources)?;
        Ok((data.into_iter().map(f32::from_bits).collect(), opt_t))
    }
}

impl Drop for GpuTrainer {
    fn drop(&mut self) {
        let _ = self.flush_pending();
    }
}
