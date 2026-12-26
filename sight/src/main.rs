//! `sight <out/edinburgh> [name=value ...]`: reads `pieces.bin` and `tour.bin`,
//! stands at every metre of the walk, looks around with the host's GPU, and
//! writes `scene.bin`: for each metre, the triangles that show, at the detail
//! that spends the triangles where the pixels are.
mod gpu;
use gpu::{Gpu, Part};
use std::{collections::HashMap, fs, io::Write, ops::Range};

pub type Vec3 = [f32; 3];
pub fn dot(a: Vec3, b: Vec3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
pub fn add(a: Vec3, b: Vec3) -> Vec3 {
    std::array::from_fn(|k| a[k] + b[k])
}
pub fn sub(a: Vec3, b: Vec3) -> Vec3 {
    std::array::from_fn(|k| a[k] - b[k])
}
pub fn scale(a: Vec3, b: f32) -> Vec3 {
    a.map(|v| v * b)
}
pub fn cross(a: Vec3, b: Vec3) -> Vec3 {
    std::array::from_fn(|k| a[(k + 1) % 3] * b[(k + 2) % 3] - a[(k + 2) % 3] * b[(k + 1) % 3])
}

const LEVELS: usize = 7;
/// Metres of a position's step, and between the origins of blocks.
const UNITS: [f32; 3] = [1.0 / 500.0, 1.0 / 125.0, 1.0 / 32.0];
const REGION: f32 = 64.0;
/// Bytes of a vertex.
const STRIDE: usize = 20;
/// Materials from here on lie on the ground: road, flags, paving, water, land.
const WET: u32 = 9;
const WATER: u32 = 12;
const LAND: u32 = 13;
const TOUR: usize = 144;
const AROUND: usize = 16;
const LIGHT: usize = 22;

struct Level {
    vertices: Range<usize>,
    faces: Range<usize>,
}
struct Piece {
    material: u32,
    levels: Vec<Level>,
    low: Vec3,
    high: Vec3,
}
struct Options {
    /// Metres between two places.
    step: f32,
    /// Squared pixels of error, summed over a piece's pixels, that a triangle is
    /// worth: in the view and in the mirror.
    price: [f32; 2],
    /// Pixels, summed over a place's eyes, that make a triangle visible.
    seen: u32,
    eyes: usize,
    /// Triangles that a picture may show: on dry ground, on wet, and in the
    /// mirror.
    budget: [usize; 2],
    mirror: usize,
    /// Triangles a draw should have.
    draw: usize,
}
/// What one place shows: (piece, level) and faces.
type Shown = Vec<(usize, usize, Vec<u32>)>;

struct Scene {
    pieces: Vec<Piece>,
    errors: Vec<f32>,
    positions: Vec<f32>,
    corners: Vec<u32>,
}
impl Scene {
    /// Pixels by which `level` of a piece may be off, seen from `distance` with
    /// `focal` pixels to the unit. The level after the last is nothing at all.
    fn error(&self, piece: &Piece, level: usize, distance: f32, focal: f32) -> f32 {
        let d = distance.max(0.3);
        if level == LEVELS {
            // The land below shows the same picture, some centimetres lower.
            return if piece.material >= WET && piece.material < LAND && d > 15.0 { 0.2 * focal / (d * d) } else { f32::INFINITY };
        }
        // Along the ground a surface lies nearly in the line of sight.
        let slant = if piece.material >= WET { (2.5 / d).clamp(0.2, 1.0) } else { 1.0 };
        self.errors[level] * focal / d * slant
    }
    fn parts(&self, chosen: &[usize]) -> Vec<Part> {
        let parts = self.pieces.iter().zip(chosen).filter(|(p, l)| **l < LEVELS && !p.levels[**l].faces.is_empty());
        parts.map(|(p, &l)| Part { center: scale(add(p.low, p.high), 0.5), half: scale(sub(p.high, p.low), 0.5), faces: p.levels[l].faces.start as u32..p.levels[l].faces.end as u32 }).collect()
    }
    fn distance(&self, piece: &Piece, eyes: &[Vec3]) -> f32 {
        let one = |eye: &Vec3| (0..3).map(|k| (piece.low[k] - eye[k]).max(eye[k] - piece.high[k]).max(0.0).powi(2)).sum::<f32>().sqrt();
        eyes.iter().map(one).fold(f32::INFINITY, f32::min)
    }
    /// The triangles that show around `eyes`; `kind` is 0 for the view and 1 for
    /// the mirror, whose picture has half the pixels.
    /// `frames` are the pictures to hold to a budget of triangles; the price
    /// grows until they keep it. Returns the most that one of them shows.
    fn see(&self, gpu: &Gpu, eyes: &[Vec3], frames: &[Stand], focal: f32, kind: usize, wet: Range<bool>, o: &Options) -> (Shown, usize) {
        let focal = if kind == 1 { focal * 0.5 } else { focal };
        let distance: Vec<f32> = self.pieces.iter().map(|p| self.distance(p, eyes)).collect();
        let usable = |p: &Piece| kind == 0 || p.material < WET;
        let fine: Vec<usize> = self.pieces.iter().zip(&distance).map(|(p, &d)| if usable(p) { (0..LEVELS).rev().find(|&l| self.error(p, l, d, focal) <= 0.35).unwrap_or(0) } else { LEVELS }).collect();
        let look = |chosen: &[usize]| -> Vec<u32> {
            // Puddles are there after rain, and the ground under them before.
            let mut sum: Vec<u32> = Vec::new();
            for water in [false, true] {
                if water && !wet.end || !water && wet.start {
                    continue;
                }
                let chosen: Vec<usize> = self.pieces.iter().zip(chosen).map(|(p, &l)| if p.material == WATER && !water { LEVELS } else { l }).collect();
                let counts = gpu.look(eyes, &self.parts(&chosen));
                if sum.is_empty() { sum = counts } else { sum.iter_mut().zip(counts).for_each(|(a, b)| *a += b) }
            }
            sum
        };
        let counts = look(&fine);
        let budget = if kind == 1 { o.mirror } else { o.budget[wet.start as usize] };
        let mut price = o.price[kind];
        loop {
            let chosen: Vec<usize> = self
                .pieces
                .iter()
                .enumerate()
                .map(|(n, p)| {
                    let first = fine[n];
                    if first >= LEVELS {
                        return LEVELS;
                    }
                    let faces = &counts[p.levels[first].faces.clone()];
                    let area = faces.iter().sum::<u32>() as f32 / eyes.len() as f32;
                    let visible = faces.iter().filter(|&&c| c >= o.seen).count() as f32;
                    let share = visible / faces.len().max(1) as f32;
                    let cost = |l: usize| {
                        let e = self.error(p, l, distance[n], focal);
                        let faces = if l < LEVELS { p.levels[l].faces.len() as f32 } else { 0.0 };
                        if e > [3.5, 6.0][kind] && l > first { f32::INFINITY } else { area.max(0.5) * e * e + price * share.max(0.02) * faces }
                    };
                    (first..=LEVELS).min_by(|&a, &b| cost(a).total_cmp(&cost(b))).unwrap()
                })
                .collect();
            let counts = look(&chosen);
            let mut shown = Vec::new();
            for (n, &l) in chosen.iter().enumerate() {
                if l >= LEVELS {
                    continue;
                }
                let faces: Vec<u32> = self.pieces[n].levels[l].faces.clone().filter(|&f| counts[f] >= o.seen).map(|f| f as u32).collect();
                if !faces.is_empty() {
                    shown.push((n, l, faces));
                }
            }
            let most = frames
                .iter()
                .map(|s| {
                    let (eye, sign) = if kind == 0 { (s.eye, 1.0) } else { (s.mirrored(s.eye), -1.0) };
                    shown.iter().flat_map(|(_, _, faces)| faces).filter(|&&f| s.shows(eye, sign, scale((0..3).map(|k| self.corner(f, k)).fold([0.0; 3], add), 1.0 / 3.0))).count()
                })
                .max()
                .unwrap_or(0);
            if most <= budget || price > 3000.0 {
                return (shown, most);
            }
            price *= (most as f32 / budget as f32).powi(2).clamp(1.15, 3.0);
        }
    }
    fn corner(&self, face: u32, k: usize) -> Vec3 {
        let v = self.corners[face as usize * 3 + k] as usize * 3;
        [self.positions[v], self.positions[v + 1], self.positions[v + 2]]
    }
    fn bounds(&self, faces: impl Iterator<Item = u32>) -> (Vec3, Vec3) {
        let mut b = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
        for f in faces {
            for k in 0..3 {
                let p = self.corner(f, k);
                b = (std::array::from_fn(|k| b.0[k].min(p[k])), std::array::from_fn(|k| b.1[k].max(p[k])));
            }
        }
        b
    }
}

fn sections(bytes: &[u8]) -> HashMap<String, Range<usize>> {
    let mut at = 8;
    let mut found = HashMap::new();
    for _ in 0..u32::from_le_bytes(bytes[4..8].try_into().unwrap()) {
        let name = String::from_utf8_lossy(&bytes[at..at + 16]).trim_end_matches('\0').to_string();
        let size = u64::from_le_bytes(bytes[at + 16..at + 24].try_into().unwrap()) as usize;
        found.insert(name, at + 24..at + 24 + size);
        at += 24 + size;
    }
    found
}
fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
}
fn words(bytes: &[u8]) -> Vec<u32> {
    bytes.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect()
}

fn load(bytes: &[u8]) -> (Scene, Range<usize>) {
    let s = sections(bytes);
    let rows = &bytes[s["vertices"].clone()];
    let faces = words(&bytes[s["faces"].clone()]);
    let (mut positions, mut corners) = (vec![0f32; rows.len() / STRIDE * 3], vec![0u32; faces.len()]);
    let mut pieces = Vec::new();
    for row in bytes[s["pieces"].clone()].chunks_exact(24 + LEVELS * 16) {
        let (f, w) = (floats(&row[..16]), words(&row[16..]));
        let (origin, unit) = ([f[0], f[1], f[2]], f[3]);
        let levels: Vec<Level> = w[2..].chunks_exact(4).map(|l| Level { vertices: l[0] as usize..(l[0] + l[1]) as usize, faces: l[2] as usize..(l[2] + l[3]) as usize }).collect();
        for (n, l) in levels.iter().enumerate() {
            if n > 0 && l.faces == levels[n - 1].faces {
                continue;
            }
            for v in l.vertices.clone() {
                for k in 0..3 {
                    let at = v * STRIDE + k * 2;
                    positions[v * 3 + k] = i16::from_le_bytes([rows[at], rows[at + 1]]) as f32 * unit + origin[k];
                }
            }
            for c in l.faces.start * 3..l.faces.end * 3 {
                corners[c] = faces[c] + l.vertices.start as u32;
            }
        }
        pieces.push(Piece { material: w[0], levels, low: [0.0; 3], high: [0.0; 3] });
    }
    let mut scene = Scene { pieces, errors: floats(&bytes[s["errors"].clone()]), positions, corners };
    let bounds: Vec<_> = scene.pieces.iter().map(|p| scene.bounds(p.levels[0].faces.clone().map(|f| f as u32))).collect();
    for (p, (low, high)) in scene.pieces.iter_mut().zip(bounds) {
        (p.low, p.high) = (low, high);
    }
    (scene, s["vertices"].clone())
}

/// One frame of the walk.
#[derive(Clone, Copy)]
struct Stand {
    eye: Vec3,
    yaw: f32,
    pitch: f32,
    tan: f32,
    wet: bool,
    /// The mirror's plane: slopes and height below the eye.
    plane: Vec3,
}
impl Stand {
    fn mirrored(&self, eye: Vec3) -> Vec3 {
        let n = [-self.plane[0], -self.plane[1], 1.0];
        sub(eye, scale(n, 2.0 / dot(n, n) * (self.eye[2] - self.plane[2])))
    }
    /// Whether `p` is in a picture of 16 to 9.
    fn shows(&self, eye: Vec3, sign: f32, p: Vec3) -> bool {
        let ((sy, cy), (sp, cp)) = (self.yaw.sin_cos(), (self.pitch * sign).sin_cos());
        let d = sub(p, eye);
        let z = dot([cp * cy, cp * sy, sp], d);
        z > 0.0 && dot([sy, -cy, 0.0], d).abs() < z * self.tan * 16.0 / 9.0 && dot([-sp * cy, -sp * sy, cp], d).abs() < z * self.tan
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let dir = args.next().expect("sight <directory> [name=value ...]");
    let mut o = Options { step: 1.0, price: [15.0, 60.0], seen: 3, eyes: 8, budget: [40_000, 20_500], mirror: 7_500, draw: 300 };
    let mut only = usize::MAX;
    for arg in args {
        let (name, value) = arg.split_once('=').expect("name=value");
        let n: f32 = value.parse().expect("a number");
        match name {
            "step" => o.step = n,
            "price" => o.price[0] = n,
            "mirror-price" => o.price[1] = n,
            "seen" => o.seen = n as u32,
            "eyes" => o.eyes = n as usize,
            "budget" => o.budget[0] = n as usize,
            "wet-budget" => o.budget[1] = n as usize,
            "mirror-budget" => o.mirror = n as usize,
            "draw" => o.draw = n as usize,
            "only" => only = n as usize,
            _ => panic!("no option {name}"),
        }
    }
    let start = std::time::Instant::now();
    let bytes = fs::read(format!("{dir}/pieces.bin")).unwrap();
    let (scene, rows) = load(&bytes);
    let gpu = Gpu::new(&scene.positions, &scene.corners);
    let (state, light) = (floats(&fs::read(format!("{dir}/tour.bin")).unwrap()), floats(&fs::read(format!("{dir}/light.bin")).unwrap()));
    let walk: Vec<Stand> = state
        .chunks_exact(TOUR)
        .zip(light.chunks_exact(LIGHT))
        .map(|(s, l)| Stand { eye: [s[0], s[1], s[2]], yaw: s[3], pitch: s[4], tan: (s[5].to_radians() * 0.5).tan(), wet: s[18] >= 0.5, plane: [l[19], l[20], l[21]] })
        .collect();
    // Places: stretches of the walk no longer than a step.
    let mut places: Vec<Range<usize>> = Vec::new();
    let mut from = 0;
    for n in 1..=walk.len() {
        if n == walk.len() || dot(sub(walk[n].eye, walk[from].eye), sub(walk[n].eye, walk[from].eye)) > o.step * o.step {
            places.push(from..n);
            from = n;
        }
    }
    println!("{} pieces, {} places, {:.1} s to load", scene.pieces.len(), places.len(), start.elapsed().as_secs_f32());
    let mut shown: Vec<(Vec3, [Shown; 2])> = Vec::new();
    let mut worst = [0; 2];
    for (n, place) in places.iter().enumerate().filter(|(n, _)| only == usize::MAX || *n == only) {
        // The frames around the place, a little beside the walk.
        let wide = place.start.saturating_sub(4)..(place.end + 4).min(walk.len());
        let eyes: Vec<(Vec3, Vec3)> = (0..o.eyes)
            .map(|e| {
                let s = &walk[wide.start + e * (wide.len() - 1) / (o.eyes - 1).max(1)];
                let turn = e as f32 * 2.399963;
                let eye = add(s.eye, [turn.cos() * 0.12, turn.sin() * 0.12, if e % 2 == 0 { 0.03 } else { -0.03 }]);
                (eye, s.mirrored(eye))
            })
            .collect();
        let focal = wide.clone().map(|f| 360.0 / walk[f].tan).fold(0.0, f32::max);
        let wet = wide.clone().all(|f| walk[f].wet)..wide.clone().any(|f| walk[f].wet);
        let center = scale(place.clone().map(|f| walk[f].eye).fold([0.0; 3], add), 1.0 / place.len() as f32);
        let frames: Vec<Stand> = place.clone().step_by((place.len() / 4).max(1)).map(|f| walk[f]).collect();
        let made: [(Shown, usize); 2] = std::array::from_fn(|kind| {
            let eyes: Vec<Vec3> = eyes.iter().map(|e| if kind == 0 { e.0 } else { e.1 }).collect();
            scene.see(&gpu, &eyes, &frames, focal, kind, wet.clone(), &o)
        });
        let most = [made[0].1, made[1].1];
        let made = made.map(|m| m.0);
        for k in 0..2 {
            worst[k] = worst[k].max(most[k]);
        }
        let all = [0, 1].map(|k| made[k].iter().map(|s| s.2.len()).sum::<usize>());
        println!("{n:3} at {:5.1} s: {} pieces, {} triangles around, {} in a frame; mirror {}, {}", place.start as f32 / 30.0, made[0].len(), all[0], most[0], all[1], most[1]);
        if only != usize::MAX {
            for kind in 0..2 {
                let mut table: std::collections::BTreeMap<(u32, usize), usize> = Default::default();
                let s = frames[0];
                let (eye, sign) = if kind == 0 { (s.eye, 1.0) } else { (s.mirrored(s.eye), -1.0) };
                for (n, l, faces) in &made[kind] {
                    let inside = faces.iter().filter(|&&f| s.shows(eye, sign, scale((0..3).map(|k| scene.corner(f, k)).fold([0.0; 3], add), 1.0 / 3.0))).count();
                    *table.entry((scene.pieces[*n].material, *l)).or_default() += inside;
                }
                for m in 0..=LAND {
                    let levels: Vec<usize> = (0..LEVELS).map(|l| *table.get(&(m, l)).unwrap_or(&0)).collect();
                    println!("  {} material {m:2}: {:6} {levels:?}", ["view", "mirror"][kind], levels.iter().sum::<usize>());
                }
            }
        }
        shown.push((center, made));
    }
    println!("at most {} triangles in a view and {} in the mirror; {:.1} s", worst[0], worst[1], start.elapsed().as_secs_f32());
    if only != usize::MAX {
        return;
    }
    write(&format!("{dir}/scene.bin"), &scene, &bytes[rows], &shown, &o);
    println!("{:.1} s", start.elapsed().as_secs_f32());
}

/// Vertices that some place uses go into blocks of at most 65535; a place is a
/// list of index ranges with their boxes.
fn write(path: &str, scene: &Scene, rows: &[u8], shown: &[(Vec3, [Shown; 2])], o: &Options) {
    let mut used = vec![false; rows.len() / STRIDE];
    for (_, kinds) in shown {
        for (_, _, faces) in kinds.iter().flatten() {
            for &f in faces {
                for k in 0..3 {
                    used[scene.corners[f as usize * 3 + k] as usize] = true;
                }
            }
        }
    }
    // Pieces of one material and neighbourhood share a block, on one grid of
    // positions for all, so few draws make a picture and no seams open.
    struct Block {
        key: (u32, usize, [i32; 2]),
        origin: Vec3,
        from: usize,
        count: usize,
    }
    let key = |p: &Piece| -> (u32, usize, [i32; 2]) {
        let half = scale(sub(p.high, p.low), 0.5);
        let grid = UNITS.iter().position(|u| half.iter().all(|h| *h < 32767.0 * u - REGION * 0.5)).expect("a piece larger than the city");
        (p.material, grid, [0, 1].map(|k| ((p.low[k] + p.high[k]) * 0.5 / REGION).round() as i32))
    };
    let mut order: Vec<usize> = (0..scene.pieces.len()).collect();
    order.sort_by_key(|&n| key(&scene.pieces[n]));
    let mut blocks: Vec<Block> = Vec::new();
    let mut vertices: Vec<u8> = Vec::new();
    let mut place = vec![0u16; used.len()];
    let mut block_of = HashMap::new();
    for n in order {
        let p = &scene.pieces[n];
        let key = key(p);
        for (l, level) in p.levels.iter().enumerate() {
            if l > 0 && level.faces == p.levels[l - 1].faces {
                if let Some(&b) = block_of.get(&(n, l - 1)) {
                    block_of.insert((n, l), b);
                }
                continue;
            }
            let mine: Vec<usize> = level.vertices.clone().filter(|&v| used[v]).collect();
            if mine.is_empty() {
                continue;
            }
            if blocks.last().is_none_or(|b| b.key != key || b.count + mine.len() > 65535) {
                vertices.resize(vertices.len().next_multiple_of(16), 0);
                blocks.push(Block { key, origin: [key.2[0] as f32 * REGION, key.2[1] as f32 * REGION, 96.0], from: vertices.len(), count: 0 });
            }
            let index = blocks.len() - 1;
            let b = &mut blocks[index];
            for v in mine {
                place[v] = b.count as u16;
                b.count += 1;
                for k in 0..3 {
                    let at = ((scene.positions[v * 3 + k] - b.origin[k]) / UNITS[key.1]).round();
                    vertices.extend((at.clamp(-32767.0, 32767.0) as i16).to_le_bytes());
                }
                vertices.extend(&rows[v * STRIDE + 6..(v + 1) * STRIDE]);
            }
            block_of.insert((n, l), index);
        }
    }
    let (mut cells, mut entries, mut index) = (Vec::<u8>::new(), Vec::<u8>::new(), Vec::<u8>::new());
    let mut draws = 0u32;
    for (center, kinds) in shown {
        center.iter().for_each(|v| cells.extend(v.to_le_bytes()));
        for shown in kinds {
            let first = draws;
            // Pieces of one block, going around the eye, in draws of a few
            // hundred triangles. Each draw starts with what is near.
            let middle = |n: usize| sub(scale(add(scene.pieces[n].low, scene.pieces[n].high), 0.5), *center);
            let mut order: Vec<(usize, f32, f32, &Vec<u32>)> = shown
                .iter()
                .map(|(n, l, faces)| {
                    let d = middle(*n);
                    (block_of[&(*n, *l)], d[1].atan2(d[0]), dot(d, d), faces)
                })
                .collect();
            order.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
            let mut at = 0;
            while at < order.len() {
                let (block, from, ..) = order[at];
                let (mut end, mut faces) = (at, 0);
                while end < order.len() && order[end].0 == block && (faces < o.draw || order[end].1 - from < 0.3 && faces < o.draw * 6) {
                    faces += order[end].3.len();
                    end += 1;
                }
                order[at..end].sort_by(|a, b| a.2.total_cmp(&b.2));
                let (low, high) = scene.bounds(order[at..end].iter().flat_map(|o| o.3.iter().copied()));
                scale(add(low, high), 0.5).iter().chain(&scale(sub(high, low), 0.5)).for_each(|v| entries.extend(v.to_le_bytes()));
                [block as u32, index.len() as u32, faces as u32 * 3].iter().for_each(|v| entries.extend(v.to_le_bytes()));
                for &f in order[at..end].iter().flat_map(|o| o.3) {
                    (0..3).for_each(|k| index.extend(place[scene.corners[f as usize * 3 + k] as usize].to_le_bytes()));
                }
                draws += 1;
                at = end;
            }
            [first, draws - first].iter().for_each(|v| cells.extend(v.to_le_bytes()));
        }
        // The highest ground around, as a slope from the eye: the mirror image
        // is needed up to there.
        let mut rise = [-1.0f32; AROUND];
        for (_, _, faces) in kinds[0].iter().filter(|(n, ..)| scene.pieces[*n].material >= WET) {
            for &f in faces {
                for k in 0..3 {
                    let d = sub(scene.corner(f, k), *center);
                    let flat = d[0].hypot(d[1]).max(0.5);
                    let at = (d[1].atan2(d[0]) / std::f32::consts::TAU + 0.5) * AROUND as f32;
                    for n in [at - 0.3, at + 0.3] {
                        let r = &mut rise[n.rem_euclid(AROUND as f32) as usize % AROUND];
                        *r = r.max((d[2] + 0.1) / flat);
                    }
                }
            }
        }
        rise.iter().for_each(|v| cells.extend(v.to_le_bytes()));
    }
    let mut table = Vec::<u8>::new();
    for b in &blocks {
        b.origin.iter().chain([&UNITS[b.key.1]]).for_each(|v| table.extend(v.to_le_bytes()));
        [b.key.0, b.from as u32, b.count as u32].iter().for_each(|v| table.extend(v.to_le_bytes()));
    }
    println!("{} blocks, {} draws for {} places", blocks.len(), draws, shown.len());
    let mut file = std::io::BufWriter::new(fs::File::create(path).unwrap());
    file.write_all(b"EDZ2").unwrap();
    let sections: [(&str, &[u8]); 5] = [("batches", &table), ("cells", &cells), ("entries", &entries), ("index", &index), ("vertices", &vertices)];
    file.write_all(&(sections.len() as u32).to_le_bytes()).unwrap();
    for (name, data) in sections {
        let mut head = [0u8; 24];
        head[..name.len()].copy_from_slice(name.as_bytes());
        head[16..20].copy_from_slice(&(data.len() as u32).to_le_bytes());
        file.write_all(&head).unwrap();
        file.write_all(data).unwrap();
        println!("  {name:9} {:7.2} MB", data.len() as f32 / 1e6);
    }
}
