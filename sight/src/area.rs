//! The whole area a camera can walk in, cell by cell: `area.bin` of `area.ts`
//! says where that is. A cell keeps one bit for each triangle of each piece it
//! shows, so `cells.bin` is small, and `city.bin` holds the pieces once.
use crate::{add, cross, dot, gpu::Gpu, scale, sub, Blocks, Options, Scene, Shown, Stand, Vec3, AROUND, LAND, LEVELS, STRIDE, WATER, WET};
use std::{
    collections::{HashMap, HashSet},
    fs,
};

/// Heights of a camera above the ground. The common ones come first, where the
/// middle and the corners of a cell are.
const HEIGHTS: [f32; 16] = [1.7, 2.1, 1.4, 2.6, 1.8, 1.2, 3.2, 1.6, 2.3, 0.6, 4.2, 1.9, 1.5, 5.6, 2.0, 0.9];
/// The lens the budgets are for, and how far it looks down.
const LENS: (f32, f32) = (49.0, -0.12);
/// Metres to a step of a draw's box.
const BOX: f32 = 1.0 / 32.0;
pub const KINDS: usize = 3;

pub struct Area {
    origin: [f32; 2],
    scale: f32,
    size: [usize; 2],
    floor: Vec<f32>,
    paving: Vec<f32>,
}
/// A xorshift: the same checks every time.
struct Random(u32);
impl Random {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0 as usize % n
    }
}
impl Area {
    pub fn load(path: &str) -> Self {
        let bytes = fs::read(path).unwrap();
        assert_eq!(&bytes[..4], b"EDA1");
        let (f, w) = (crate::floats(&bytes[4..16]), crate::words(&bytes[16..24]));
        let size = [w[0] as usize, w[1] as usize];
        let mut grids = bytes[24..].chunks_exact(size[0] * size[1] * 4).map(crate::floats);
        Self { origin: [f[0], f[1]], scale: f[2], size, floor: grids.next().unwrap(), paving: grids.next().unwrap() }
    }
    fn paved(&self, x: f32, y: f32) -> f32 {
        let [i, j] = [(x - self.origin[0]) * self.scale, (y - self.origin[1]) * self.scale].map(|v| (v + 0.5).floor());
        if i < 0.0 || j < 0.0 || i >= self.size[0] as f32 || j >= self.size[1] as f32 { 0.0 } else { self.paving[j as usize * self.size[0] + i as usize] }
    }
    /// The corners of the scene's triangles without those that lie under the
    /// paving, all of them or two thirds, like the sides of a kerb. An eye below
    /// the ground, where the mirror puts it, would see little else.
    pub fn above(&self, scene: &Scene) -> Vec<u32> {
        let mut corners = scene.corners.clone();
        for (f, face) in corners.chunks_exact_mut(3).enumerate() {
            let at = [0, 1, 2].map(|k| scene.corner(f as u32, k));
            let ground = at.map(|p| self.paved(p[0], p[1]));
            let most = ground.into_iter().fold(0.0, f32::max);
            if most == 0.0 {
                continue;
            }
            let over = [0, 1, 2].map(|k| at[k][2] - if ground[k] > 0.0 { ground[k] } else { most });
            let (low, high) = over.into_iter().fold((f32::MAX, f32::MIN), |(l, h), v| (l.min(v), h.max(v)));
            if high < -0.05 || -low > 2.0 * high.max(0.05) {
                face.fill(face[0]);
            }
        }
        corners
    }
    /// The plane the street lies in around (x, y): slopes and height.
    fn plane(&self, x: f32, y: f32, floor: f32) -> Vec3 {
        let slope = |a: f32, b: f32| {
            let (p, q) = (self.paved(x + a, y + b), self.paved(x - a, y - b));
            if p == 0.0 || q == 0.0 { 0.0 } else { ((p - q) / 16.0).clamp(-0.12, 0.12) }
        };
        let here = self.paved(x, y);
        [slope(8.0, 0.0), slope(0.0, 8.0), if here > 0.0 { here } else { floor }]
    }
    /// A camera `height` above the ground at pixel `n`.
    fn stand(&self, n: usize, height: f32) -> Stand {
        let [x, y] = [self.origin[0] + (n % self.size[0]) as f32 / self.scale, self.origin[1] + (n / self.size[0]) as f32 / self.scale];
        let floor = self.floor[n];
        Stand { eye: [x, y, floor + height], yaw: 0.0, pitch: LENS.1, tan: (LENS.0.to_radians() * 0.5).tan(), plane: self.plane(x, y, floor) }
    }
    fn cells(&self, size: f32) -> Vec<([usize; 2], Vec<usize>)> {
        let mut cells: std::collections::BTreeMap<[usize; 2], Vec<usize>> = Default::default();
        for (n, _) in self.floor.iter().enumerate().filter(|(_, f)| **f > 0.0) {
            let at = [n / self.size[0], n % self.size[0]].map(|v| (v as f32 / self.scale / size) as usize);
            cells.entry(at).or_default().push(n);
        }
        cells.into_iter().collect()
    }
    /// `count` pixels of a cell, each the farthest from those before it.
    fn spread(&self, pixels: &[usize], count: usize) -> Vec<usize> {
        let at = |n: usize| [(n % self.size[0]) as f32, (n / self.size[0]) as f32];
        let far = |a: [f32; 2], b: [f32; 2]| (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2);
        let middle = [0, 1].map(|k| pixels.iter().map(|&n| at(n)[k]).sum::<f32>() / pixels.len() as f32);
        let first = *pixels.iter().min_by(|&&a, &&b| far(at(a), middle).total_cmp(&far(at(b), middle))).unwrap();
        let mut chosen = vec![first];
        let mut gap: Vec<f32> = pixels.iter().map(|&n| far(at(n), at(first))).collect();
        while chosen.len() < count {
            let next = pixels[(0..pixels.len()).max_by(|&a, &b| gap[a].total_cmp(&gap[b])).unwrap()];
            chosen.push(next);
            gap.iter_mut().zip(pixels).for_each(|(g, &n)| *g = g.min(far(at(n), at(next))));
        }
        chosen
    }
}

pub struct Cell {
    at: [usize; 2],
    center: Vec3,
    rise: [f32; AROUND],
    shown: [Shown; KINDS],
}

/// Cells one after another, so that a bake that stopped goes on where it was.
mod kept {
    use super::*;
    use std::io::{Read, Write};
    pub fn add(file: &mut fs::File, scene: &Scene, cell: &Cell) {
        let mut out = Vec::<u8>::new();
        cell.at.iter().for_each(|v| out.extend((*v as u32).to_le_bytes()));
        cell.center.iter().chain(&cell.rise).for_each(|v| out.extend(v.to_le_bytes()));
        for shown in &cell.shown {
            out.extend((shown.len() as u32).to_le_bytes());
            for (n, l, faces) in shown {
                let all = &scene.pieces[*n].levels[*l].faces;
                let mut bits = vec![0u8; all.len().div_ceil(8)];
                faces.iter().map(|&f| f as usize - all.start).for_each(|f| bits[f / 8] |= 1 << (f % 8));
                out.extend((*n as u32 * 8 + *l as u32).to_le_bytes());
                out.extend(bits);
            }
        }
        file.write_all(&(out.len() as u32).to_le_bytes()).unwrap();
        file.write_all(&out).unwrap();
    }
    pub fn all(path: &str, scene: &Scene) -> Vec<Cell> {
        let mut cells = Vec::new();
        let Ok(mut file) = fs::File::open(path) else { return cells };
        loop {
            let mut size = [0; 4];
            if file.read_exact(&mut size).is_err() {
                return cells;
            }
            let mut bytes = vec![0; u32::from_le_bytes(size) as usize];
            file.read_exact(&mut bytes).expect("a whole cell");
            let head = crate::words(&bytes[..8]);
            let f = crate::floats(&bytes[8..8 + (3 + AROUND) * 4]);
            let mut at = 8 + (3 + AROUND) * 4;
            let word = |at: &mut usize| {
                *at += 4;
                u32::from_le_bytes(bytes[*at - 4..*at].try_into().unwrap())
            };
            let shown = std::array::from_fn(|_| {
                (0..word(&mut at))
                    .map(|_| {
                        let id = word(&mut at) as usize;
                        let all = &scene.pieces[id / 8].levels[id % 8].faces;
                        let bits = &bytes[at..at + all.len().div_ceil(8)];
                        at += bits.len();
                        (id / 8, id % 8, (0..all.len()).filter(|f| bits[f / 8] >> (f % 8) & 1 == 1).map(|f| (all.start + f) as u32).collect())
                    })
                    .collect()
            });
            cells.push(Cell { at: [head[0] as usize, head[1] as usize], center: [f[0], f[1], f[2]], rise: std::array::from_fn(|n| f[3 + n]), shown });
        }
    }
}

/// Which triangles of the finest level show from anywhere a camera goes, in the
/// view or in the mirror: `seen.bin` has the sum of each one's corners in
/// millimetres and the signs of its normal, by which `cook.py` knows it.
pub fn seen(dir: &str, scene: &Scene, area: &Area, gpus: &[Gpu; 2], size: f32, every: usize) {
    const EYES: usize = 4;
    let parts = [WATER, WET].map(|end| scene.parts(&scene.pieces.iter().map(|p| if p.material < end || end == WATER && p.material == LAND { 0 } else { LEVELS }).collect::<Vec<_>>()));
    let corners = |f: usize| [0, 1, 2].map(|k| scene.corner(f as u32, k));
    let normal = |[a, b, c]: [Vec3; 3]| crate::cross(sub(b, a), sub(c, a));
    let mut seen = vec![false; scene.corners.len() / 3];
    for (n, (_, pixels)) in area.cells(size).iter().step_by(every).enumerate() {
        for (k, &at) in area.spread(pixels, EYES).iter().enumerate() {
            let stand = area.stand(at, HEIGHTS[(n * EYES + k) % HEIGHTS.len()]);
            for ((eye, parts), gpu) in [stand.eye, stand.mirrored(stand.eye)].into_iter().zip(&parts).zip(gpus) {
                seen.iter_mut().zip(gpu.look(&[eye], parts)).for_each(|(seen, count)| *seen |= count > 0);
            }
        }
    }
    let (mut out, mut all) = (Vec::<u8>::new(), 0);
    for f in scene.pieces.iter().filter(|p| p.material < WATER).flat_map(|p| p.levels[0].faces.clone()) {
        all += 1;
        if seen[f] {
            let (at, facing) = (corners(f), normal(corners(f)));
            let sum: [i32; 3] = std::array::from_fn(|k| at.iter().map(|p| (p[k] as f64 * 1000.0).round() as i32).sum());
            let signs = (0..3).map(|k| ((facing[k] > 0.0) as i32) << k).sum::<i32>();
            sum.iter().chain([&signs]).for_each(|v| out.extend(v.to_le_bytes()));
        }
    }
    fs::write(format!("{dir}/seen.bin"), &out).unwrap();
    println!("{} of {all} triangles show", out.len() / 16);
}

/// Stands in every cell of `size` metres and keeps what shows in `shown.bin`.
/// With `again` it looks into the mirror alone, and keeps the rest.
#[allow(clippy::too_many_arguments)]
pub fn bake(dir: &str, scene: &Scene, area: &Area, gpus: &[Gpu; 2], size: f32, (near, every): (Option<[f32; 3]>, usize), check: usize, again: bool, o: &Options) {
    let start = std::time::Instant::now();
    let cells = area.cells(size);
    let (whole, path) = (format!("{dir}/shown.bin"), format!("{dir}/{}.bin", if again { "again" } else { "shown" }));
    let before: HashMap<[usize; 2], Cell> = if again { kept::all(&whole, scene).into_iter().map(|c| (c.at, c)).collect() } else { HashMap::new() };
    let done: HashSet<[usize; 2]> = kept::all(&path, scene).iter().map(|c| c.at).collect();
    let mut file = fs::OpenOptions::new().create(true).append(true).open(&path).unwrap();
    let focal = 360.0 / (LENS.0.to_radians() * 0.5).tan();
    let (mut sums, mut worst, mut holes) = ([0usize; KINDS * 2], [0usize; KINDS], [0f64; KINDS]);
    let mut random = Random(2463534242);
    // With `near=<x>,<y>,<r>`, only the cells around a place.
    let far = |at: [usize; 2], [x, y, _]: [f32; 3]| (at[1] as f32 * size + area.origin[0] + size * 0.5 - x).hypot(at[0] as f32 * size + area.origin[1] + size * 0.5 - y);
    let chosen: Vec<_> = cells.iter().filter(|(at, _)| near.is_none_or(|p| far(*at, p) < p[2])).step_by(every).filter(|(at, _)| !done.contains(at)).collect();
    println!("{} cells to go, {} done", chosen.len(), done.len());
    let total = chosen.len();
    for (n, (at, pixels)) in chosen.into_iter().enumerate() {
        let stands: Vec<Stand> = area.spread(pixels, o.eyes).iter().enumerate().map(|(n, &p)| area.stand(p, HEIGHTS[n % HEIGHTS.len()])).collect();
        let center = stands[0].eye;
        let frames: Vec<Stand> = (0..16).map(|n| Stand { yaw: n as f32 * std::f32::consts::TAU / 16.0, ..stands[0] }).collect();
        let look = |stands: &[Stand], mirror: bool| -> Vec<Vec3> { stands.iter().map(|s| if mirror { s.mirrored(s.eye) } else { s.eye }).collect() };
        // Dry ground at leisure; wet and dry ground within less; the mirror.
        let shown: [Shown; KINDS] = std::array::from_fn(|k| {
            let kind = (k == 2) as usize;
            if let Some(c) = before.get(at).filter(|_| k < 2) {
                return c.shown[k].clone();
            }
            let (shown, most) = scene.see(&gpus[kind], &look(&stands, k == 2), &frames, focal, kind, [false..false, false..true, false..false][k].clone(), [o.budget[0], o.budget[1], o.mirror][k], o);
            sums[k] += shown.iter().map(|s| s.2.len()).sum::<usize>();
            sums[k + KINDS] += most;
            worst[k] = worst[k].max(most);
            // The same faces under one level's name.
            let same = |n: usize, l: usize| (0..=l).find(|&m| scene.pieces[n].levels[m].faces == scene.pieces[n].levels[l].faces).unwrap();
            shown.into_iter().map(|(n, l, faces)| (n, same(n, l), faces)).collect()
        });
        if check > 0 {
            // What eyes elsewhere in the cell would miss.
            let others: Vec<Stand> = (0..check).map(|_| area.stand(pixels[random.below(pixels.len())], HEIGHTS[random.below(HEIGHTS.len())])).collect();
            for k in 0..KINDS {
                holes[k] += scene.missed(&gpus[(k == 2) as usize], &look(&others, k == 2), &shown[k]) as f64;
            }
        }
        kept::add(&mut file, scene, &Cell { at: *at, center, rise: scene.rise(center, &shown[0]), shown });
        if (n + 1) % 10 == 0 || n + 1 == total {
            let by = |v: usize| v / (n + 1);
            println!(
                "{:5} of {total}: around {}, {}, {}; in a frame {}, {}, {} (at most {worst:?}); missed {:.3?} %; {:.0} s",
                n + 1,
                by(sums[0]),
                by(sums[1]),
                by(sums[2]),
                by(sums[3]),
                by(sums[4]),
                by(sums[5]),
                holes.map(|h| 100.0 * h / (n + 1) as f64),
                start.elapsed().as_secs_f32()
            );
        }
    }
    if again && near.is_none() && every == 1 {
        fs::rename(path, whole).unwrap();
    }
}

/// Writes the city for the cells that `bake` kept.
pub fn pack(dir: &str, scene: &Scene, rows: &[u8], size: f32, o: &Options) {
    let cells = kept::all(&format!("{dir}/shown.bin"), scene);
    write(dir, scene, rows, &Area::load(&format!("{dir}/area.bin")), size, &cells, o);
}

/// (piece, level), faces, and whether they lie under other paving.
type Part = (usize, usize, Vec<u32>, bool);
/// Marks a draw of such faces, in its block's number.
const UNDER: u16 = 1 << 15;

/// The city as src/play/city.rs reads it. `city.bin`: blocks of vertices that
/// share an origin, in chunks that are read together with their triangles; and
/// what each cell shows, whose lists are in `cells.bin`.
fn write(dir: &str, scene: &Scene, rows: &[u8], area: &Area, size: f32, cells: &[Cell], o: &Options) {
    // The faces of each piece and level that some cell shows, in their order.
    let mut used: HashMap<(usize, usize), Vec<bool>> = HashMap::new();
    for (n, l, faces) in cells.iter().flat_map(|c| c.shown.iter().flatten()) {
        let level = &scene.pieces[*n].levels[*l].faces;
        let marks = used.entry((*n, *l)).or_insert_with(|| vec![false; level.len()]);
        faces.iter().for_each(|&f| marks[f as usize - level.start] = true);
    }
    let mut corners = vec![false; rows.len() / STRIDE];
    for (&(n, l), marks) in &used {
        let first = scene.pieces[n].levels[l].faces.start;
        for f in marks.iter().enumerate().filter(|(_, m)| **m).map(|(k, _)| first + k) {
            (0..3).for_each(|k| corners[scene.corners[f * 3 + k] as usize] = true);
        }
    }
    let Blocks { table, vertices, place, block_of } = scene.blocks(rows, &corners, Some(o.block));
    // A range is the used faces of one piece and level.
    let mut order: Vec<(usize, usize)> = used.keys().copied().collect();
    order.sort_by_key(|&(n, l)| (block_of[&(n, l)], n, l));
    let block = |b: usize| -> (usize, usize) {
        let w = crate::words(&table[b * 28 + 20..b * 28 + 28]);
        (w[0] as usize, w[1] as usize * STRIDE)
    };
    let (mut blocks, mut chunks, mut ranges, mut data) = (Vec::<u8>::new(), Vec::<[usize; 3]>::new(), Vec::<u8>::new(), Vec::<u8>::new());
    let mut chunk_of = Vec::new();
    let mut range_of = HashMap::new();
    let (mut at, mut next) = (0, order.iter().peekable());
    while at < table.len() / 28 {
        let (first, start) = (at, block(at).0);
        while at < table.len() / 28 && (at == first || block(at).0 + block(at).1 - start <= o.block * STRIDE) {
            blocks.extend(&table[at * 28..at * 28 + 20]);
            [chunks.len(), block(at).0 - start, block(at).1 / STRIDE].iter().for_each(|v| blocks.extend((*v as u32).to_le_bytes()));
            chunk_of.push(chunks.len());
            at += 1;
        }
        let bytes = (block(at - 1).0 + block(at - 1).1 - start).next_multiple_of(16);
        let from = data.len();
        data.extend(&vertices[start..(start + bytes).min(vertices.len())]);
        data.resize(from + bytes, 0);
        let mut count = 0;
        while let Some(&&(n, l)) = next.peek().filter(|key| block_of[key] < at) {
            next.next();
            let first = scene.pieces[n].levels[l].faces.start;
            let faces: Vec<usize> = used[&(n, l)].iter().enumerate().filter(|(_, m)| **m).map(|(k, _)| first + k).collect();
            range_of.insert((n, l), (ranges.len() as u32 / 8, faces.clone()));
            ranges.extend((count as u32).to_le_bytes());
            ranges.extend(u16::try_from(faces.len()).unwrap().to_le_bytes());
            ranges.extend(u16::try_from(block_of[&(n, l)]).unwrap().to_le_bytes());
            count += faces.len();
            for f in faces {
                (0..3).for_each(|k| data.extend(place[scene.corners[f * 3 + k] as usize].to_le_bytes()));
            }
        }
        data.resize(data.len().next_multiple_of(4096), 0);
        chunks.push([from, bytes, count]);
    }
    let covered = scene.covered(range_of.iter().filter(|((n, _), _)| (WET..LAND).contains(&scene.pieces[*n].material)).flat_map(|(_, (_, faces))| faces.iter().copied()));
    println!("{} triangles of paving lie close under other paving", covered.len());
    let (mut head, mut body) = (Vec::<u8>::new(), Vec::<u8>::new());
    let (mut draws, mut most) = (0, [0; KINDS]);
    for cell in cells {
        cell.center.iter().chain(&cell.rise).for_each(|v| head.extend(v.to_le_bytes()));
        for (kind, shown) in cell.shown.iter().enumerate() {
            body.resize(body.len().next_multiple_of(4), 0);
            let from = body.len();
            // What lies under other paving goes in draws of its own.
            let shown: Vec<Part> = shown
                .iter()
                .flat_map(|(n, l, faces)| {
                    let (under, open): (Vec<u32>, Vec<u32>) = faces.iter().partition(|f| covered.contains(f));
                    [(*n, *l, open, false), (*n, *l, under, true)]
                })
                .filter(|part| !part.2.is_empty())
                .collect();
            let groups = scene.groups(&shown, cell.center, &block_of, o.draw);
            let (mut parts, mut masks) = (Vec::<u8>::new(), Vec::<u8>::new());
            let mut faces = 0u32;
            for group in &groups {
                let (low, high) = scene.bounds(group.iter().flat_map(|&s| shown[s].2.iter().copied()));
                for (corner, up) in [(low, false), (high, true)] {
                    for k in 0..3 {
                        let v = (corner[k] - cell.center[k]) / BOX;
                        body.extend(((if up { v.ceil() } else { v.floor() }).clamp(-32768.0, 32767.0) as i16).to_le_bytes());
                    }
                }
                let (n, l, _, under) = &shown[group[0]];
                let block = block_of[&(*n, *l)] as u16;
                assert!(block < UNDER);
                body.extend((block | if *under { UNDER } else { 0 }).to_le_bytes());
                body.extend(u16::try_from(group.len()).unwrap().to_le_bytes());
                for &s in group {
                    let (n, l, list, _) = &shown[s];
                    let (id, all) = &range_of[&(*n, *l)];
                    faces += list.len() as u32;
                    parts.extend((id | ((list.len() == all.len()) as u32) << 31).to_le_bytes());
                    if list.len() < all.len() {
                        let mut bits = vec![0u8; all.len().div_ceil(8)];
                        let mut next = list.iter().peekable();
                        for (k, f) in all.iter().enumerate() {
                            if next.peek().is_some_and(|&&v| v as usize == *f) {
                                bits[k / 8] |= 1 << (k % 8);
                                next.next();
                            }
                        }
                        assert!(next.next().is_none());
                        masks.extend(bits);
                    }
                }
            }
            let count = parts.len() as u32 / 4;
            body.extend(parts);
            body.extend(masks);
            draws += groups.len();
            most[kind] = most[kind].max(faces);
            [from as u32, (body.len() - from) as u32, groups.len() as u32, count, faces].iter().for_each(|v| head.extend(v.to_le_bytes()));
        }
    }
    // Which cell a place is in; 65535 is none.
    let across = area.size.map(|n| (n as f32 / area.scale / size).ceil() as usize);
    let mut grid = Vec::<u8>::new();
    area.origin.iter().chain([&size]).for_each(|v| grid.extend(v.to_le_bytes()));
    across.iter().for_each(|v| grid.extend((*v as u32).to_le_bytes()));
    let mut map = vec![u16::MAX; across[0] * across[1]];
    cells.iter().enumerate().for_each(|(n, c)| map[c.at[0] * across[0] + c.at[1]] = n as u16);
    map.iter().for_each(|v| grid.extend(v.to_le_bytes()));

    println!("{} blocks in {} chunks, {} ranges, {} draws in {} cells of at most {most:?} triangles", chunk_of.len(), chunks.len(), order.len(), draws, cells.len());
    // What a cell needs in memory, and the cells within some metres of it.
    let sets: Vec<[HashSet<usize>; 2]> = cells
        .iter()
        .map(|c| [&c.shown[..1], &c.shown[1..]].map(|kinds| kinds.iter().flatten().map(|(n, l, _)| chunk_of[block_of[&(*n, *l)]]).collect()))
        .collect();
    for (set, name) in ["dry", "wet"].iter().enumerate() {
        for reach in [0.0, 4.0, 10.0] {
            let sizes: Vec<usize> = cells
                .iter()
                .step_by(if reach > 0.0 { 7 } else { 1 })
                .map(|c| cells.iter().zip(&sets).filter(|(o, _)| (o.center[0] - c.center[0]).hypot(o.center[1] - c.center[1]) <= reach).flat_map(|(_, s)| s[set].iter().copied()).collect::<HashSet<usize>>().len())
                .collect();
            println!("  {name}, within {reach} m: {} chunks, at most {}", sizes.iter().sum::<usize>() / sizes.len(), sizes.iter().max().unwrap());
        }
    }
    fs::write(format!("{dir}/cells.bin"), &body).unwrap();
    println!("  cells.bin {:7.2} MB", body.len() as f32 / 1e6);
    let chunks: Vec<u8> = chunks.iter().flatten().flat_map(|v| (*v as u32).to_le_bytes()).collect();
    crate::container(&format!("{dir}/city.bin"), b"EDZ4", &[("blocks", &blocks), ("chunks", &chunks), ("ranges", &ranges), ("cells", &head), ("grid", &grid), ("data", &data)]);
}

impl Scene {
    /// The share of pixels that show a triangle `shown` does not have.
    fn missed(&self, gpu: &Gpu, eyes: &[Vec3], shown: &Shown) -> f32 {
        let mut levels = vec![crate::LEVELS; self.pieces.len()];
        shown.iter().for_each(|(n, l, _)| levels[*n] = *l);
        let counts = gpu.look(eyes, &self.parts(&levels));
        let all: u64 = counts.iter().map(|&c| c as u64).sum();
        let had: u64 = shown.iter().flat_map(|(_, _, faces)| faces).map(|&f| counts[f as usize] as u64).sum();
        (all - had) as f32 / all as f32
    }
    /// The highest ground around, as slopes from the eye: the mirror image is
    /// needed up to there.
    pub fn rise(&self, center: Vec3, shown: &Shown) -> [f32; AROUND] {
        let mut rise = [-1.0f32; AROUND];
        for (_, _, faces) in shown.iter().filter(|(n, ..)| self.pieces[*n].material >= WET) {
            for &f in faces {
                for k in 0..3 {
                    let d = sub(self.corner(f, k), center);
                    let flat = d[0].hypot(d[1]).max(0.5);
                    let at = (d[1].atan2(d[0]) / std::f32::consts::TAU + 0.5) * AROUND as f32;
                    for n in [at - 0.3, at + 0.3] {
                        let r = &mut rise[n.rem_euclid(AROUND as f32) as usize % AROUND];
                        *r = r.max((d[2] + 0.1) / flat);
                    }
                }
            }
        }
        rise
    }
    /// Those of `faces` that have other paving over most of them, less than 0.1 m
    /// above: the mortar between stones is one sheet that goes on below them.
    fn covered(&self, faces: impl Iterator<Item = usize>) -> HashSet<u32> {
        const CELL: f32 = 0.5;
        let cell = |v: f32| (v / CELL).floor() as i32;
        let up = |f: u32| -> Option<([Vec3; 3], Vec3)> {
            let t = [0, 1, 2].map(|k| self.corner(f, k));
            let n = cross(sub(t[1], t[0]), sub(t[2], t[0]));
            (n[2].abs() > 0.5 * dot(n, n).sqrt()).then_some((t, n))
        };
        let mut over: HashMap<[i32; 2], Vec<u32>> = HashMap::new();
        for f in self.pieces.iter().filter(|p| (WET..LAND).contains(&p.material)).flat_map(|p| p.levels[0].faces.clone()).filter(|&f| up(f as u32).is_some()) {
            let (low, high) = self.bounds(std::iter::once(f as u32));
            for x in cell(low[0])..=cell(high[0]) {
                (cell(low[1])..=cell(high[1])).for_each(|y| over.entry([x, y]).or_default().push(f as u32));
            }
        }
        let hidden = |p: Vec3| {
            over.get(&[cell(p[0]), cell(p[1])]).into_iter().flatten().any(|&f| {
                let ([a, b, c], n) = up(f).unwrap();
                let inside = |a: Vec3, b: Vec3| ((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])) * n[2].signum() >= 0.0;
                let above = a[2] - (n[0] * (p[0] - a[0]) + n[1] * (p[1] - a[1])) / n[2] - p[2];
                (0.004..0.1).contains(&above) && inside(a, b) && inside(b, c) && inside(c, a)
            })
        };
        const AT: [[f32; 3]; 10] = [
            [0.34, 0.33, 0.33], [0.66, 0.17, 0.17], [0.17, 0.66, 0.17], [0.17, 0.17, 0.66], [0.9, 0.05, 0.05], [0.05, 0.9, 0.05], [0.05, 0.05, 0.9], [0.46, 0.46, 0.08], [0.46, 0.08, 0.46], [0.08, 0.46, 0.46],
        ];
        faces
            .map(|f| f as u32)
            .filter(|&f| up(f).is_some_and(|(t, _)| AT.iter().filter(|w| hidden(std::array::from_fn(|k| (0..3).map(|n| w[n] * t[n][k]).sum()))).count() > AT.len() / 2))
            .collect()
    }
    /// Pieces of one block, going around the eye, in draws of a few hundred
    /// triangles. Each draw starts with what is near.
    fn groups(&self, shown: &[Part], center: Vec3, block_of: &HashMap<(usize, usize), usize>, draw: usize) -> Vec<Vec<usize>> {
        let mut order: Vec<((bool, usize), f32, f32, usize)> = shown
            .iter()
            .enumerate()
            .map(|(s, (n, l, _, under))| {
                let d = sub(scale(add(self.pieces[*n].low, self.pieces[*n].high), 0.5), center);
                ((*under, block_of[&(*n, *l)]), d[1].atan2(d[0]), dot(d, d), s)
            })
            .collect();
        order.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
        let mut groups = Vec::new();
        let mut at = 0;
        while at < order.len() {
            let (block, from, ..) = order[at];
            let (mut end, mut faces) = (at, 0);
            while end < order.len() && order[end].0 == block && (faces < draw || order[end].1 - from < 0.3 && faces < draw * 6) {
                faces += shown[order[end].3].2.len();
                end += 1;
            }
            order[at..end].sort_by(|a, b| a.2.total_cmp(&b.2));
            groups.push(order[at..end].iter().map(|o| o.3).collect());
            at = end;
        }
        groups
    }
}
