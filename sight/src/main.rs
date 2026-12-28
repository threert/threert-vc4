//! `sight <out/edinburgh> cell=<metres> [pack=1] [name=value ...]`: reads
//! `pieces.bin` and `area.bin`, stands everywhere a camera can go, looks around
//! with the host's GPU and keeps in `shown.bin` which triangles show from each
//! cell, at the detail that spends the triangles where the pixels are. With
//! `pack=1` it writes `city.bin` from that: `area.rs`. With `seen=1` it writes
//! `seen.bin`: the triangles that show from anywhere. `cook.py scene` leaves out
//! the others when it runs again. With `again=1` it looks into the mirror once
//! more and keeps the rest of `shown.bin`.
mod area;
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
const AROUND: usize = 16;
/// Ground nearer than so many metres has this level, whatever it costs. A stone
/// that changes its level between two cells jumps, and an eye that turns around
/// somebody crosses a dozen cells. A slab has few triangles and a fine joint,
/// which its second level closes; a sett has many, and its second level is one
/// stone still.
const SETTS: u32 = 11;
const HELD: [[(f32, usize); 3]; 2] = [[(7.0, 0), (11.0, 1), (16.0, 2)], [(7.0, 2), (11.0, 3), (16.0, 4)]];

struct Level {
    vertices: Range<usize>,
    faces: Range<usize>,
}
struct Piece {
    material: u32,
    /// Paving, or a cover in it, with the land just below, which can show in its
    /// place.
    bedded: bool,
    levels: Vec<Level>,
    low: Vec3,
    high: Vec3,
}
struct Options {
    /// Squared pixels of error, summed over a piece's pixels, that a triangle is
    /// worth: in the view and in the mirror.
    price: [f32; 2],
    /// Pixels by which a level may be off, and a piece may have to be left out.
    off: [f32; 2],
    speck: [f32; 2],
    /// Pixels, summed over a place's eyes, that make a triangle visible.
    seen: u32,
    eyes: usize,
    /// Triangles that a picture may show: on dry ground, on wet, and in the
    /// mirror.
    budget: [usize; 2],
    mirror: usize,
    /// Triangles a draw should have.
    draw: usize,
    /// Vertices of a block, the unit the city is read in.
    block: usize,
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
            return if piece.bedded && d > 15.0 { 0.2 * focal / (d * d) } else { f32::INFINITY };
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
    fn see(&self, gpu: &Gpu, eyes: &[Vec3], frames: &[Stand], focal: f32, kind: usize, wet: Range<bool>, budget: usize, o: &Options) -> (Shown, usize) {
        let focal = if kind == 1 { focal * 0.5 } else { focal };
        let distance: Vec<f32> = self.pieces.iter().map(|p| self.distance(p, eyes)).collect();
        let usable = |p: &Piece| kind == 0 || p.material < WET;
        let held = |p: &Piece, d: f32| HELD[(p.material == SETTS) as usize].iter().find(|h| d < h.0 && kind == 0 && (WET..WATER).contains(&p.material)).map(|h| h.1);
        let fine: Vec<usize> = self.pieces.iter().zip(&distance).map(|(p, &d)| if let Some(l) = held(p, d) { l } else if usable(p) { (0..LEVELS).rev().find(|&l| self.error(p, l, d, focal) <= 0.35).unwrap_or(0) } else { LEVELS }).collect();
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
        let views: Vec<(Vec3, f32)> = frames.iter().map(|s| if kind == 0 { (s.eye, 1.0) } else { (s.mirrored(s.eye), -1.0) }).collect();
        // How many of the faces a picture shows, for each of `frames`.
        let pictured = |faces: &[u32]| -> Vec<u32> {
            let mut sum = vec![0; frames.len()];
            for &f in faces {
                let middle = scale((0..3).map(|k| self.corner(f, k)).fold([0.0; 3], add), 1.0 / 3.0);
                frames.iter().zip(&views).zip(&mut sum).for_each(|((s, &(eye, sign)), n)| *n += s.shows(eye, sign, middle) as u32);
            }
            sum
        };
        let visible = |n: usize, l: usize, counts: &[u32]| -> Vec<u32> { self.pieces[n].levels[l].faces.clone().filter(|&f| counts[f] >= o.seen).map(|f| f as u32).collect() };
        // What each piece shows at its finest, and so about how much at others.
        struct Seen {
            piece: usize,
            area: f32,
            share: f32,
            pictured: Vec<u32>,
        }
        let seen: Vec<Seen> = (0..self.pieces.len())
            .filter(|&n| fine[n] < LEVELS)
            .map(|n| {
                let all = &counts[self.pieces[n].levels[fine[n]].faces.clone()];
                let faces = visible(n, fine[n], &counts);
                Seen { piece: n, area: all.iter().sum::<u32>() as f32 / eyes.len() as f32, share: faces.len() as f32 / all.len().max(1) as f32, pictured: pictured(&faces) }
            })
            .collect();
        let level = |s: &Seen, price: f32| -> usize {
            let (p, first) = (&self.pieces[s.piece], fine[s.piece]);
            if held(p, distance[s.piece]).is_some() {
                return first;
            }
            // A piece that is gone is off by its own size, to an eye that counts
            // `SIDE` / 2 pixels to the unit.
            let speck = 0.5 * s.area.sqrt() * focal / (gpu::SIDE / 2) as f32;
            let cost = |l: usize| {
                let mut e = self.error(p, l, distance[s.piece], focal);
                // The land has to be there where the paving on it is not.
                if l == LEVELS && speck < o.speck[kind] && p.material != LAND {
                    e = e.min(speck);
                }
                let faces = if l < LEVELS { p.levels[l].faces.len() as f32 } else { 0.0 };
                if e > o.off[kind] && l > first { f32::INFINITY } else { s.area.max(0.5) * e * e + price * s.share.max(0.02) * faces }
            };
            (first..=LEVELS).min_by(|&a, &b| cost(a).total_cmp(&cost(b))).unwrap()
        };
        let most = |sums: Vec<f32>| sums.into_iter().fold(0.0, f32::max);
        let guess = |price: f32| -> f32 {
            let mut sums = vec![0.0f32; frames.len()];
            for s in &seen {
                let (l, levels) = (level(s, price), &self.pieces[s.piece].levels);
                if l < LEVELS {
                    let part = levels[l].faces.len() as f32 / levels[fine[s.piece]].faces.len().max(1) as f32;
                    sums.iter_mut().zip(&s.pictured).for_each(|(a, &b)| *a += b as f32 * part);
                }
            }
            most(sums)
        };
        const LIMIT: f32 = 10_000.0;
        let mut off = 1.0;
        for turn in 0.. {
            let mut price = o.price[kind];
            if guess(price) * off > budget as f32 {
                let (mut low, mut high) = (price, LIMIT);
                while high / low > 1.03 {
                    let middle = (low * high).sqrt();
                    if guess(middle) * off > budget as f32 { low = middle } else { high = middle }
                }
                price = high;
            }
            let mut chosen = vec![LEVELS; self.pieces.len()];
            seen.iter().for_each(|s| chosen[s.piece] = level(s, price));
            let counts = look(&chosen);
            let shown: Shown = chosen.iter().enumerate().filter(|(_, l)| **l < LEVELS).map(|(n, &l)| (n, l, visible(n, l, &counts))).filter(|s| !s.2.is_empty()).collect();
            let found = most(shown.iter().fold(vec![0.0; frames.len()], |mut sums, (_, _, faces)| {
                sums.iter_mut().zip(pictured(faces)).for_each(|(a, b)| *a += b as f32);
                sums
            }));
            if found <= budget as f32 * 1.04 || price > LIMIT * 0.95 || turn == 3 {
                return (shown, found as usize);
            }
            off *= found / budget as f32 * 1.01;
        }
        unreachable!()
    }
    fn corner(&self, face: u32, k: usize) -> Vec3 {
        let v = self.corners[face as usize * 3 + k] as usize * 3;
        [self.positions[v], self.positions[v + 1], self.positions[v + 2]]
    }
    /// Whether a face stands upright and is lower than a kerb.
    fn side(&self, face: u32) -> bool {
        let [a, b, c] = [0, 1, 2].map(|k| self.corner(face, k));
        let n = cross(sub(b, a), sub(c, a));
        let tall = a[2].max(b[2]).max(c[2]) - a[2].min(b[2]).min(c[2]);
        n[2].abs() < 0.5 * dot(n, n).sqrt() && tall < 0.1
    }
    /// Finds the paving that has the land close below all of it.
    fn bed(&mut self) {
        const CELL: f32 = 1.5;
        let cell = |v: f32| (v / CELL).floor() as i32;
        let mut land: HashMap<[i32; 2], Vec<u32>> = HashMap::new();
        for f in self.pieces.iter().filter(|p| p.material == LAND).flat_map(|p| p.levels[0].faces.clone()) {
            let (low, high) = self.bounds(std::iter::once(f as u32));
            for x in cell(low[0])..=cell(high[0]) {
                for y in cell(low[1])..=cell(high[1]) {
                    land.entry([x, y]).or_default().push(f as u32);
                }
            }
        }
        let height = |p: Vec3| -> Option<f32> {
            land.get(&[cell(p[0]), cell(p[1])])?.iter().find_map(|&f| {
                let [a, b, c] = [0, 1, 2].map(|k| self.corner(f, k));
                let n = cross(sub(b, a), sub(c, a));
                let inside = |a: Vec3, b: Vec3| ((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])) * n[2].signum() >= -1e-3;
                (n[2].abs() > 1e-6 && inside(a, b) && inside(b, c) && inside(c, a)).then(|| a[2] - (n[0] * (p[0] - a[0]) + n[1] * (p[1] - a[1])) / n[2])
            })
        };
        let bedded: Vec<bool> = self
            .pieces
            .iter()
            .map(|p| (p.material == 0 || (WET..LAND).contains(&p.material)) && p.levels[0].faces.clone().filter(|&f| !self.side(f as u32)).all(|f| (0..3).all(|k| { let p = self.corner(f as u32, k); height(p).is_some_and(|z| (-1.0..0.35).contains(&(p[2] - z))) })))
            .collect();
        let count = |all: bool| self.pieces.iter().zip(&bedded).filter(|(p, b)| (WET..LAND).contains(&p.material) && (all || **b)).count();
        println!("{} of {} pieces of paving lie on the land", count(false), count(true));
        self.pieces.iter_mut().zip(bedded).for_each(|(p, b)| p.bedded = b);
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
        pieces.push(Piece { material: w[0], bedded: false, levels, low: [0.0; 3], high: [0.0; 3] });
    }
    let mut scene = Scene { pieces, errors: floats(&bytes[s["errors"].clone()]), positions, corners };
    let bounds: Vec<_> = scene.pieces.iter().map(|p| scene.bounds(p.levels[0].faces.clone().map(|f| f as u32))).collect();
    for (p, (low, high)) in scene.pieces.iter_mut().zip(bounds) {
        (p.low, p.high) = (low, high);
    }
    scene.bed();
    (scene, s["vertices"].clone())
}

/// One view.
#[derive(Clone, Copy)]
struct Stand {
    eye: Vec3,
    yaw: f32,
    pitch: f32,
    tan: f32,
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
    let mut o = Options { price: [15.0, 60.0], off: [3.5, 6.0], speck: [1.0, 5.0], seen: 3, eyes: 8, budget: [40_000, 20_500], mirror: 7_500, draw: 300, block: 1 << 13 };
    let (mut cell, mut near, mut every, mut check, mut pack, mut seen, mut again) = (2.0, None, 1, 0, false, false, false);
    for arg in args {
        let (name, value) = arg.split_once('=').expect("name=value");
        let n: f32 = value.split(',').next().unwrap().parse().expect("a number");
        match name {
            "price" => o.price[0] = n,
            "mirror-price" => o.price[1] = n,
            "off" => o.off[0] = n,
            "mirror-off" => o.off[1] = n,
            "speck" => o.speck[0] = n,
            "mirror-speck" => o.speck[1] = n,
            "least" => o.seen = n as u32,
            "eyes" => o.eyes = n as usize,
            "budget" => o.budget[0] = n as usize,
            "wet-budget" => o.budget[1] = n as usize,
            "mirror-budget" => o.mirror = n as usize,
            "draw" => o.draw = n as usize,
            "cell" => cell = n,
            "every" => every = n as usize,
            "near" => near = <[f32; 3]>::try_from(value.split(',').map(|v| v.parse().unwrap()).collect::<Vec<f32>>()).ok(),
            "check" => check = n as usize,
            "pack" => pack = n > 0.0,
            "seen" => seen = n > 0.0,
            "again" => again = n > 0.0,
            "block" => o.block = n as usize,
            _ => panic!("no option {name}"),
        }
    }
    let start = std::time::Instant::now();
    let bytes = fs::read(format!("{dir}/pieces.bin")).unwrap();
    let (scene, rows) = load(&bytes);
    if pack {
        area::pack(&dir, &scene, &bytes[rows], cell, &o);
        return println!("{:.0} s", start.elapsed().as_secs_f32());
    }
    let area = area::Area::load(&format!("{dir}/area.bin"));
    // For the view and for the mirror.
    let gpus = [&scene.corners, &area.above(&scene)].map(|corners| Gpu::new(&scene.positions, corners));
    if seen {
        area::seen(&dir, &scene, &area, &gpus, cell, every);
        return println!("{:.0} s", start.elapsed().as_secs_f32());
    }
    area::bake(&dir, &scene, &area, &gpus, cell, (near, every), check, again, &o);
}

struct Block {
    key: (u32, usize, [i32; 2]),
    origin: Vec3,
    from: usize,
    count: usize,
}
struct Blocks {
    table: Vec<u8>,
    vertices: Vec<u8>,
    /// Each vertex's number in its block.
    place: Vec<u16>,
    block_of: HashMap<(usize, usize), usize>,
}
impl Scene {
    /// The used vertices in blocks of at most 65535. Pieces of one material and
    /// neighbourhood share a block, on one grid of positions for all, so few
    /// draws make a picture and no seams open.
    /// With `limit` vertices to a block, one holds neighbours of one level.
    fn blocks(&self, rows: &[u8], used: &[bool], limit: Option<usize>) -> Blocks {
        let key = |p: &Piece| -> (u32, usize, [i32; 2]) {
            let half = scale(sub(p.high, p.low), 0.5);
            let grid = UNITS.iter().position(|u| half.iter().all(|h| *h < 32767.0 * u - REGION * 0.5)).expect("a piece larger than the city");
            (p.material, grid, [0, 1].map(|k| ((p.low[k] + p.high[k]) * 0.5 / REGION).round() as i32))
        };
        // Along a curve that stays near itself, eight metres to a step.
        let curve = |p: &Piece| {
            let at = [0, 1].map(|k| ((p.low[k] + p.high[k]) * 0.5 / 8.0 + 512.0).clamp(0.0, 1023.0) as u32);
            (0..10).fold(0, |c, bit| c | (at[0] >> bit & 1) << (2 * bit) | (at[1] >> bit & 1) << (2 * bit + 1))
        };
        let mut order: Vec<(usize, usize)> = (0..self.pieces.len()).flat_map(|n| (0..LEVELS).map(move |l| (n, l))).collect();
        match limit {
            None => order.sort_by_key(|&(n, l)| (key(&self.pieces[n]), n, l)),
            Some(_) => order.sort_by_key(|&(n, l)| (key(&self.pieces[n]), l, curve(&self.pieces[n]), n)),
        }
        let limit = limit.unwrap_or(65535);
        let mut blocks: Vec<Block> = Vec::new();
        let mut vertices: Vec<u8> = Vec::new();
        let mut place = vec![0u16; used.len()];
        let mut block_of = HashMap::new();
        for (n, l) in order {
            let p = &self.pieces[n];
            let (key, level) = (key(p), &p.levels[l]);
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
            if blocks.last().is_none_or(|b| b.key != key || b.count + mine.len() > limit) {
                vertices.resize(vertices.len().next_multiple_of(16), 0);
                blocks.push(Block { key, origin: [key.2[0] as f32 * REGION, key.2[1] as f32 * REGION, 96.0], from: vertices.len(), count: 0 });
            }
            let index = blocks.len() - 1;
            let b = &mut blocks[index];
            for v in mine {
                place[v] = b.count as u16;
                b.count += 1;
                for k in 0..3 {
                    let at = ((self.positions[v * 3 + k] - b.origin[k]) / UNITS[key.1]).round();
                    vertices.extend((at.clamp(-32767.0, 32767.0) as i16).to_le_bytes());
                }
                vertices.extend(&rows[v * STRIDE + 6..(v + 1) * STRIDE]);
            }
            block_of.insert((n, l), index);
        }
        let mut table = Vec::<u8>::new();
        for b in &blocks {
            b.origin.iter().chain([&UNITS[b.key.1]]).for_each(|v| table.extend(v.to_le_bytes()));
            [b.key.0, b.from as u32, b.count as u32].iter().for_each(|v| table.extend(v.to_le_bytes()));
        }
        Blocks { table, vertices, place, block_of }
    }
}

/// A file of named sections, each after 16 bytes of name, its size and nothing.
fn container(path: &str, magic: &[u8; 4], sections: &[(&str, &[u8])]) {
    let mut file = std::io::BufWriter::new(fs::File::create(path).unwrap());
    file.write_all(magic).unwrap();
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
