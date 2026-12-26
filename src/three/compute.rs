//! Geometry the CPU makes every frame on all four cores: the surface around a
//! few balls by marching cubes, and stars in orbit. Behaviour as in ThreeRT's
//! console/vita/runtime/src/compute.rs; the surface here has shared vertices.
use super::{
    scene::{bytes, halves, Geometry, WORDS},
    tables::{MC_EDGE_TABLE, MC_TRI_TABLE},
};

const CORES: usize = 4;

/// One layer of the field: its value and gradient at n x n points.
#[derive(Default, Clone)]
struct Layer {
    value: Vec<f32>,
    slope: [Vec<f32>; 3],
}
impl Layer {
    fn fill(&mut self, n: usize, z: f32, low: f32, step: f32, balls: &[[f32; 4]]) {
        for list in std::iter::once(&mut self.value).chain(&mut self.slope) {
            list.clear();
            list.resize(n * n, 0.0);
        }
        let [sx, sy, sz] = &mut self.slope;
        for y in 0..n {
            let row = y * n..(y + 1) * n;
            let (value, sx, sy, sz) = (&mut self.value[row.clone()], &mut sx[row.clone()], &mut sy[row.clone()], &mut sz[row]);
            for b in balls {
                let (dy, dz) = (low + y as f32 * step - b[1], z - b[2]);
                let rest = dy * dy + dz * dz + 0.015;
                for x in 0..n {
                    let dx = low + x as f32 * step - b[0];
                    let near = 1.0 / (dx * dx + rest);
                    let part = b[3] * near;
                    let slope = 2.0 * part * near;
                    value[x] += part;
                    sx[x] += dx * slope;
                    sy[x] += dy * slope;
                    sz[x] += dz * slope;
                }
            }
        }
    }
}
const NONE: u16 = u16::MAX;
/// Corner offsets, and the edges as pairs of corners, in the tables' order.
const CORNERS: [[usize; 3]; 8] = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]];
const EDGES: [[usize; 2]; 12] = [[0, 1], [1, 2], [3, 2], [0, 3], [4, 5], [5, 6], [7, 6], [4, 7], [0, 4], [1, 5], [2, 6], [3, 7]];

fn slab(from: usize, to: usize, n: usize, half: f32, iso: f32, mode: u32, balls: &[[f32; 4]]) -> (Vec<u32>, Vec<u16>) {
    let step = 2.0 * half / (n - 1) as f32;
    let (mut words, mut indices) = (Vec::new(), Vec::new());
    let mut layers = [Layer::default(), Layer::default()];
    layers[0].fill(n, from as f32 * step - half, -half, step, balls);
    // The vertex on each edge along x, y and z from every point of a layer.
    let mut known = [[vec![NONE; n * n], vec![NONE; n * n]], [vec![NONE; n * n], vec![NONE; n * n]]];
    let mut up = vec![NONE; n * n];
    for z in from..to {
        layers[1].fill(n, (z + 1) as f32 * step - half, -half, step, balls);
        known[1].iter_mut().chain(std::iter::once(&mut up)).for_each(|k| k.fill(NONE));
        for y in 0..n - 1 {
            for x in 0..n - 1 {
                let at = |c: usize| (y + CORNERS[c][1]) * n + x + CORNERS[c][0];
                let mut cell = 0;
                for c in 0..8 {
                    cell |= ((layers[CORNERS[c][2]].value[at(c)] < iso) as usize) << c;
                }
                if MC_EDGE_TABLE[cell] == 0 {
                    continue;
                }
                for &e in MC_TRI_TABLE[cell].iter().take_while(|&&e| e >= 0) {
                    let [a, b] = EDGES[e as usize];
                    let (ca, cb) = (CORNERS[a], CORNERS[b]);
                    let slot = if ca[2] != cb[2] { &mut up[at(a)] } else { &mut known[ca[2]][(ca[0] == cb[0]) as usize][at(a)] };
                    if *slot == NONE {
                        *slot = (words.len() / WORDS) as u16;
                        let (la, lb) = (&layers[ca[2]], &layers[cb[2]]);
                        let (va, vb) = (la.value[at(a)], lb.value[at(b)]);
                        let t = if (vb - va).abs() > 1e-6 { ((iso - va) / (vb - va)).clamp(0.0, 1.0) } else { 0.5 };
                        let cell = [x, y, z];
                        let p: [f32; 3] = std::array::from_fn(|k| (cell[k] as f32 + ca[k] as f32 + (cb[k] as f32 - ca[k] as f32) * t) * step - half);
                        let g: [f32; 3] = std::array::from_fn(|k| la.slope[k][at(a)] + (lb.slope[k][at(b)] - la.slope[k][at(a)]) * t);
                        let inv = 1.0 / (g[0] * g[0] + g[1] * g[1] + g[2] * g[2] + 1e-8).sqrt();
                        let m = g.map(|v| v * inv);
                        let colour = match mode {
                            1 => [1.0, 0.84, 0.42],
                            2 => [0.72 + 0.26 * m[0], 0.82 + 0.16 * m[1], 0.94 + 0.06 * m[2]],
                            _ => [0.96, 0.97, 1.0],
                        };
                        words.extend([p[0].to_bits(), p[1].to_bits(), p[2].to_bits(), halves(m[0], m[1]), halves(m[2], 0.0), 0, 0x8080_80ff, bytes([colour[0], colour[1], colour[2], 1.0])]);
                    }
                    indices.push(*slot);
                }
            }
        }
        layers.swap(0, 1);
        known.swap(0, 1);
    }
    (words, indices)
}

/// Fills `g` with the surface where the balls' field is `iso`; returns its
/// triangles' corners.
pub fn marching_cubes(g: &mut Geometry, n: usize, half: f32, iso: f32, mode: u32, balls: &[f32]) -> usize {
    let n = n.clamp(8, 48);
    let balls: Vec<[f32; 4]> = balls.chunks_exact(4).map(|b| b.try_into().unwrap()).collect();
    // Thin slabs in the middle, where the surface is.
    let cuts: [usize; CORES + 1] = std::array::from_fn(|k| {
        let t = k as f32 / CORES as f32 * 2.0 - 1.0;
        (((t * (0.55 + 0.45 * t * t)) * 0.5 + 0.5) * (n - 1) as f32).round() as usize
    });
    let parts: Vec<_> = std::thread::scope(|s| {
        let balls = &balls;
        let made: Vec<_> = (0..CORES).map(|k| s.spawn(move || slab(cuts[k], cuts[k + 1], n, half, iso, mode, balls))).collect();
        made.into_iter().map(|m| m.join().unwrap()).collect()
    });
    g.words.clear();
    g.indices.clear();
    for (words, indices) in parts {
        let first = (g.words.len() / WORDS) as u16;
        g.words.extend(words);
        g.indices.extend(indices.iter().map(|i| i + first));
    }
    g.coloured = true;
    g.radius = half * 1.75;
    g.indices.len()
}

#[derive(Clone, Copy)]
struct Star {
    angle: f32,
    radius: f32,
    height: f32,
    speed: f32,
    phase: f32,
    heat: f32,
    seed: f32,
}
#[derive(Default)]
pub struct Stars(Vec<Star>);
impl Stars {
    pub fn new(count: usize, inner: f32, outer: f32) -> Self {
        let mut state: u32 = 0x1357_9bdf;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state & 0x00ff_ffff) as f32 / 16777216.0
        };
        let span = (outer - inner).max(0.5);
        Self((0..count.min(32768)).map(|i| {
            let (arm, u) = ((i % 3) as f32 * 2.094_395_2, next());
            let radius = inner + u * u * span;
            let angle = arm + radius * 0.38 + (next() - 0.5) * 2.1;
            let height = (next() - 0.5) * (2.4 + radius * 0.45);
            Star { angle, radius, height, speed: 0.28 / (0.65 + radius * 0.14), phase: arm + next() * 1.4, heat: next(), seed: next() }
        }).collect())
    }
    pub fn step(&self, g: &mut Geometry, count: usize, time: f32, curl: f32, swirl: f32) -> usize {
        let count = count.min(self.0.len());
        g.words.resize(count * WORDS, 0);
        g.indices.clear();
        let share = count.div_ceil(CORES).max(1);
        std::thread::scope(|s| {
            for (stars, words) in self.0[..count].chunks(share).zip(g.words.chunks_mut(share * WORDS)) {
                s.spawn(move || {
                    for (star, v) in stars.iter().zip(words.chunks_exact_mut(WORDS)) {
                        let angle = star.angle + time * star.speed * swirl;
                        let radius = star.radius + sin(star.radius * 0.48 - time * 1.35 + star.phase) * curl * 0.55;
                        let y = star.height + cos(angle * 2.0 + time * 0.9 + star.seed) * curl * 0.42 + sin(star.radius * 0.35 + time * 0.7) * 0.25;
                        let pulse = 0.72 + 0.28 * sin(time * 2.4 + star.seed * 6.283_185);
                        let c = if star.heat < 0.33 { [0.65 + 0.35 * pulse, 0.88 + 0.12 * pulse, 1.0] } else if star.heat < 0.66 { [0.86 * pulse, 0.42 * pulse, pulse] } else { [pulse, 0.76 * pulse, 0.44 * pulse] };
                        v[0] = (cos(angle) * radius).to_bits();
                        v[1] = y.to_bits();
                        v[2] = (sin(angle) * radius).to_bits();
                        v[7] = bytes([c[0], c[1], c[2], 0.95]);
                    }
                });
            }
        });
        g.coloured = true;
        count
    }
}
fn sin(x: f32) -> f32 {
    let turns = x * std::f32::consts::FRAC_1_PI * 0.5;
    let x = (turns - turns.round()) * std::f32::consts::TAU;
    let y = 1.273_239_5 * x - 0.405_284_73 * x * x.abs();
    0.225 * (y * y.abs() - y) + y
}
fn cos(x: f32) -> f32 {
    sin(x + std::f32::consts::FRAC_PI_2)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn the_surface_is_closed_and_faces_out() {
        let mut g = Geometry::default();
        marching_cubes(&mut g, 24, 2.0, 1.0, 0, &[0.3, 0.1, 0.0, 0.8, -0.6, 0.0, 0.2, 0.4]);
        assert!(g.indices.len() > 900 && g.indices.len() % 3 == 0);
        let p = |i: u16| -> [f32; 3] { std::array::from_fn(|k| f32::from_bits(g.words[i as usize * WORDS + k])) };
        // Every edge has a second triangle, except where slabs repeat vertices.
        let key = |i: u16| p(i).map(|v| (v * 1e4).round() as i32);
        let mut edges = std::collections::HashMap::new();
        let mut volume = 0.0;
        for t in g.indices.chunks_exact(3) {
            let [a, b, c] = [p(t[0]), p(t[1]), p(t[2])];
            volume += (a[0] * (b[1] * c[2] - b[2] * c[1]) + a[1] * (b[2] * c[0] - b[0] * c[2]) + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6.0;
            for k in 0..3 {
                let (a, b) = (key(t[k]), key(t[(k + 1) % 3]));
                if a != b {
                    *edges.entry(if a < b { (a, b) } else { (b, a) }).or_insert(0) += if a < b { 1 } else { -1 };
                }
            }
        }
        let open = edges.values().filter(|&&n| n != 0).count();
        assert!(open * 100 < edges.len(), "{open} open edges of {}", edges.len());
        assert!(volume > 1.0, "volume {volume}");
    }
}
