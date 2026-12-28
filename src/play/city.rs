//! The street, read as the camera moves through it. `sight` wrote what shows
//! from each cell of the walk: for the cells around the camera, a thread reads
//! the chunks of vertices they need into the GPU's memory and unpacks their
//! lists of triangles.
use super::{
    camera::{dot, sub, Camera, Vec3, AROUND},
    data::{floats, halves, parts, words},
};
use crate::mem::{Block, Heap, Mapped, Mapping};
use std::{
    collections::HashMap,
    fs::File,
    io,
    ops::Range,
    os::unix::fs::FileExt,
    sync::{Arc, Condvar, Mutex},
};

/// Materials from here on lie on the ground and carry the mirror image.
pub const WET: usize = 9;
/// Puddles, there after rain, and the land under the paving.
pub const WATER: usize = 12;
pub const LAND: usize = 13;
/// Metres to a step of a draw's box, as `sight` has it.
const BOX: f32 = 1.0 / 32.0;
/// What a cell shows: the view of dry ground; or of wet ground, and its mirror.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Mood {
    Dry,
    Wet,
}

/// Vertices with one origin.
struct Patch {
    origin: Vec3,
    unit: f32,
    material: usize,
    chunk: usize,
    /// Bytes into its chunk.
    offset: u32,
    vertices: u32,
}
/// Where a chunk is in the file: vertices, then the corners of its triangles.
struct Place {
    at: u64,
    vertices: usize,
    faces: usize,
}
/// The triangles of one piece of the street at one level of detail.
struct Piece {
    first: u32,
    count: u16,
    patch: u16,
}
struct List {
    at: u64,
    bytes: usize,
    draws: usize,
    parts: usize,
    faces: usize,
}
struct Spot {
    center: Vec3,
    rise: [f32; AROUND],
    /// Dry view, wet view, mirror.
    lists: [List; 3],
}
struct Index {
    patches: Vec<Patch>,
    places: Vec<Place>,
    pieces: Vec<Piece>,
    spots: Vec<Spot>,
    origin: [f32; 2],
    size: f32,
    across: [usize; 2],
    map: Vec<u16>,
}
impl Index {
    fn spot(&self, x: f32, y: f32) -> Option<usize> {
        let [i, j] = [(x - self.origin[0]) / self.size, (y - self.origin[1]) / self.size].map(f32::floor);
        if i < 0.0 || j < 0.0 || i >= self.across[0] as f32 || j >= self.across[1] as f32 {
            return None;
        }
        Some(self.map[j as usize * self.across[0] + i as usize]).filter(|&n| n != u16::MAX).map(usize::from)
    }
    /// The cell of a place, or the nearest one to it.
    fn nearest(&self, x: f32, y: f32) -> usize {
        self.spot(x, y).unwrap_or_else(|| {
            let far = |s: &Spot| (s.center[0] - x).powi(2) + (s.center[1] - y).powi(2);
            (0..self.spots.len()).min_by(|&a, &b| far(&self.spots[a]).total_cmp(&far(&self.spots[b]))).unwrap_or(0)
        })
    }
}

/// A chunk in memory. Its slot is free again when nothing refers to it.
struct Chunk {
    slot: usize,
    bus: u32,
    corners: Vec<u16>,
}
/// Triangles of one patch, and the box around them.
pub struct Draw {
    pub center: Vec3,
    pub half: Vec3,
    pub origin: Vec3,
    pub unit: f32,
    pub material: usize,
    /// Lies close under other paving.
    pub under: bool,
    pub vertices: u32,
    pub last: u32,
    pub indices: u32,
    pub count: u32,
}
/// A cell in memory, with the chunks it needs.
pub struct Scene {
    pub center: Vec3,
    pub rise: [f32; AROUND],
    /// For the view and for the mirror.
    draws: [Vec<Draw>; 2],
    slot: usize,
    _chunks: Vec<Arc<Chunk>>,
}
impl Scene {
    /// What `cam` sees, near things first. Paving under other paving follows, and
    /// the land under all of it, so the depth test finds them hidden.
    pub fn choose(&self, cam: &Camera, mirror: bool, wet: bool, out: &mut Vec<(f32, usize)>) {
        out.clear();
        for (n, d) in self.draws[mirror as usize].iter().enumerate() {
            if d.material == WATER && !wet {
                continue;
            }
            if let Some(d2) = cam.distance2(d.center, d.half) {
                let after = if d.material == LAND { 2e6 } else if d.under { 1e6 } else { 0.0 };
                // A long thing that starts near is mostly behind a short one there.
                let middle = sub(d.center, cam.eye);
                out.push((d2.sqrt() + dot(middle, middle).sqrt() + after, n));
            }
        }
        out.sort_by(|a, b| a.0.total_cmp(&b.0));
    }
    pub fn draw(&self, mirror: bool, n: usize) -> &Draw {
        &self.draws[mirror as usize][n]
    }
}

struct Slots {
    blocks: Vec<Block>,
    size: usize,
    free: Vec<usize>,
}
impl Slots {
    fn new(heap: &mut Heap, size: usize, count: usize) -> io::Result<Self> {
        let size = size.next_multiple_of(4096);
        Ok(Self { blocks: (0..count).map(|_| heap.alloc(size, 4096)).collect::<io::Result<_>>()?, size, free: (0..count).rev().collect() })
    }
    fn at(&self, slot: usize) -> (usize, u32) {
        (self.blocks[slot].offset, self.blocks[slot].bus)
    }
}

type Key = (usize, Mood);
#[derive(Default)]
struct Shared {
    /// Cells to have, the most urgent first.
    wanted: Vec<Key>,
    /// Changes with `wanted`.
    wish: usize,
    ready: HashMap<Key, Arc<Scene>>,
    failed: Option<String>,
    over: bool,
    /// Bytes read and cells made, for the report.
    read: usize,
    made: usize,
    lent: usize,
}
struct Loader {
    index: Arc<Index>,
    city: File,
    lists: File,
    map: Arc<Mapping>,
    vertices: Slots,
    triangles: Slots,
    chunks: HashMap<usize, (Arc<Chunk>, u64)>,
    clock: u64,
    buffer: Vec<u8>,
    read: usize,
    /// Cells of the present wish that have no room beside those before them.
    full: Vec<Key>,
}
enum Made {
    Scene(Scene),
    Later,
    NoRoom,
}
pub struct City {
    index: Arc<Index>,
    shared: Arc<(Mutex<Shared>, Condvar)>,
    worker: Option<std::thread::JoinHandle<()>>,
}

fn fault(text: &str) -> io::Error {
    io::Error::other(text.to_string())
}
impl Index {
    fn load(path: &str) -> io::Result<Self> {
        let file = Mapped::open(path)?;
        let parts = parts(&file, b"EDZ4")?;
        let get = |name: &str| parts.get(name).copied().ok_or_else(|| fault(&format!("{path} has no {name}")));
        let data = get("data")?.as_ptr() as u64 - file.as_ptr() as u64;
        let patches = get("blocks")?
            .chunks_exact(32)
            .map(|row| {
                let (f, w) = (floats(&row[..16]), words(&row[16..]));
                Patch { origin: [f[0], f[1], f[2]], unit: f[3], material: w[0] as usize, chunk: w[1] as usize, offset: w[2], vertices: w[3] }
            })
            .collect();
        let places = get("chunks")?.chunks_exact(12).map(words).map(|w| Place { at: data + w[0] as u64, vertices: w[1] as usize, faces: w[2] as usize }).collect();
        let pieces = get("ranges")?.chunks_exact(8).map(|row| Piece { first: words(row)[0], count: halves(row)[2], patch: halves(row)[3] }).collect();
        let spots = get("cells")?
            .chunks_exact(12 + AROUND * 4 + 60)
            .map(|row| {
                let (f, w) = (floats(&row[..12 + AROUND * 4]), words(&row[12 + AROUND * 4..]));
                let list = |n: usize| List { at: w[n * 5] as u64, bytes: w[n * 5 + 1] as usize, draws: w[n * 5 + 2] as usize, parts: w[n * 5 + 3] as usize, faces: w[n * 5 + 4] as usize };
                Spot { center: [f[0], f[1], f[2]], rise: std::array::from_fn(|n| f[3 + n]), lists: std::array::from_fn(list) }
            })
            .collect();
        let grid = get("grid")?;
        let (f, w) = (floats(&grid[..12]), words(&grid[12..20]));
        Ok(Self { patches, places, pieces, spots, origin: [f[0], f[1]], size: f[2], across: [w[0] as usize, w[1] as usize], map: halves(&grid[20..]) })
    }
    fn kinds(mood: Mood) -> Range<usize> {
        match mood {
            Mood::Dry => 0..1,
            Mood::Wet => 1..3,
        }
    }
    /// Bytes for the triangles of the largest cell.
    fn largest(&self) -> usize {
        let of = |s: &Spot, mood| s.lists[Self::kinds(mood)].iter().map(|l| (l.faces * 6).next_multiple_of(16)).sum::<usize>();
        self.spots.iter().map(|s| of(s, Mood::Dry).max(of(s, Mood::Wet))).max().unwrap_or(0)
    }
}

/// Appends the corners of the triangles whose bits are set.
fn pick(out: &mut Vec<u16>, corners: &[u16], bits: &[u8]) {
    for (byte, group) in bits.iter().zip(corners.chunks(24)) {
        if *byte == 255 && group.len() == 24 {
            out.extend_from_slice(group);
            continue;
        }
        let mut left = *byte;
        while left != 0 {
            let n = left.trailing_zeros() as usize * 3;
            out.extend_from_slice(&group[n..n + 3]);
            left &= left - 1;
        }
    }
}

impl Loader {
    /// None when cells in memory hold all of it.
    fn chunk(&mut self, n: usize) -> io::Result<Option<Arc<Chunk>>> {
        self.clock += 1;
        if let Some((chunk, used)) = self.chunks.get_mut(&n) {
            *used = self.clock;
            return Ok(Some(chunk.clone()));
        }
        let slot = match self.vertices.free.pop() {
            Some(slot) => slot,
            None => {
                // The one that nothing holds and that was not asked for longest.
                let Some((&old, _)) = self.chunks.iter().filter(|(_, (c, _))| Arc::strong_count(c) == 1).min_by_key(|(_, (_, used))| *used) else { return Ok(None) };
                self.chunks.remove(&old).unwrap().0.slot
            }
        };
        let place = &self.index.places[n];
        self.buffer.resize(place.vertices + place.faces * 6, 0);
        self.city.read_exact_at(&mut self.buffer, place.at)?;
        let (offset, bus) = self.vertices.at(slot);
        self.map.copy(offset, &self.buffer[..place.vertices]);
        let chunk = Arc::new(Chunk { slot, bus, corners: halves(&self.buffer[place.vertices..]) });
        self.chunks.insert(n, (chunk.clone(), self.clock));
        self.read += place.vertices + place.faces * 6;
        Ok(Some(chunk))
    }
    /// `room` lets go of a cell that matters less, `stop` says that something
    /// else became more urgent.
    fn scene(&mut self, (n, mood): Key, slot: usize, room: impl Fn() -> Option<Arc<Scene>>, stop: impl Fn() -> bool) -> io::Result<Made> {
        let index = self.index.clone();
        let spot = &index.spots[n];
        let (offset, bus) = self.triangles.at(slot);
        let mut draws: [Vec<Draw>; 2] = Default::default();
        let mut held: HashMap<usize, Arc<Chunk>> = HashMap::new();
        let mut corners: Vec<u16> = Vec::new();
        for (list, draws) in spot.lists[Index::kinds(mood)].iter().zip(&mut draws) {
            let mut bytes = vec![0; list.bytes];
            self.lists.read_exact_at(&mut bytes, list.at)?;
            let (rows, rest) = bytes.split_at(list.draws * 16);
            let (parts, masks) = rest.split_at(list.parts * 4);
            let (parts, mut at) = (words(parts), 0);
            let mut next = parts.iter();
            draws.reserve_exact(list.draws);
            for row in rows.chunks_exact(16) {
                let row = halves(row);
                let [low, high] = [0, 3].map(|k| -> Vec3 { std::array::from_fn(|i| spot.center[i] + row[k + i] as i16 as f32 * BOX) });
                let (number, under) = (row[6] & 0x7fff, row[6] >> 15 == 1);
                let patch = &index.patches[number as usize];
                let chunk = match held.get(&patch.chunk) {
                    Some(chunk) => chunk.clone(),
                    None => {
                        if stop() {
                            return Ok(Made::Later);
                        }
                        let chunk = loop {
                            if let Some(chunk) = self.chunk(patch.chunk)? {
                                break chunk;
                            }
                            // Its triangles' place is free with it.
                            let Some(old) = room() else { return Ok(Made::NoRoom) };
                            self.triangles.free.push(old.slot);
                        };
                        held.insert(patch.chunk, chunk.clone());
                        chunk
                    }
                };
                let first = corners.len();
                for &id in next.by_ref().take(row[7] as usize) {
                    let piece = &index.pieces[(id & 0x7fff_ffff) as usize];
                    debug_assert_eq!(piece.patch, number);
                    let all = &chunk.corners[piece.first as usize * 3..(piece.first as usize + piece.count as usize) * 3];
                    if id >> 31 == 1 {
                        corners.extend_from_slice(all);
                    } else {
                        let size = (piece.count as usize).div_ceil(8);
                        pick(&mut corners, all, &masks[at..at + size]);
                        at += size;
                    }
                }
                draws.push(Draw {
                    center: std::array::from_fn(|k| (low[k] + high[k]) * 0.5),
                    half: std::array::from_fn(|k| (high[k] - low[k]) * 0.5),
                    origin: patch.origin,
                    unit: patch.unit,
                    material: patch.material,
                    under,
                    vertices: chunk.bus + patch.offset,
                    last: patch.vertices - 1,
                    indices: bus + first as u32 * 2,
                    count: (corners.len() - first) as u32,
                });
            }
        }
        if corners.len() * 2 > self.triangles.size {
            return Err(fault("a cell has more triangles than it says"));
        }
        let bytes = unsafe { std::slice::from_raw_parts(corners.as_ptr().cast::<u8>(), corners.len() * 2) };
        self.map.copy(offset, bytes);
        Ok(Made::Scene(Scene { center: spot.center, rise: spot.rise, draws, slot, _chunks: held.into_values().collect() }))
    }
    /// Makes the first wanted cell that is not there. False when there is no more
    /// to do for now.
    fn step(&mut self, shared: &Mutex<Shared>) -> io::Result<bool> {
        let key = {
            let s = shared.lock().unwrap();
            let Some(key) = s.wanted.iter().copied().find(|k| !s.ready.contains_key(k) && !self.full.contains(k)) else { return Ok(false) };
            key
        };
        let room = || shared.lock().unwrap().drop_below(key);
        let slot = match self.triangles.free.pop() {
            Some(slot) => slot,
            None => match room() {
                Some(old) => old.slot,
                None => return Ok(false),
            },
        };
        // The first is what the camera needs now, and nothing else may delay it.
        let made = self.scene(key, slot, room, || {
            let s = shared.lock().unwrap();
            s.over || s.wanted.first().is_some_and(|first| *first != key && !s.ready.contains_key(first))
        });
        let mut s = shared.lock().unwrap();
        s.read = self.read;
        if let Ok(Made::Scene(scene)) = made {
            s.made += 1;
            s.ready.insert(key, Arc::new(scene));
            return Ok(true);
        }
        self.triangles.free.push(slot);
        match made? {
            Made::NoRoom if s.wanted.first() == Some(&key) => {
                // A frame on its way still holds the last cell.
                if s.ready.values().all(|scene| Arc::strong_count(scene) == 1) {
                    return Err(fault("a cell of the street does not fit in its memory"));
                }
                Ok(false)
            }
            Made::NoRoom => {
                self.full.push(key);
                Ok(true)
            }
            _ => Ok(true),
        }
    }
}
impl Shared {
    /// Lets go of the cell that is wanted least, if it is wanted less than `key`
    /// and no frame shows it.
    fn drop_below(&mut self, key: Key) -> Option<Arc<Scene>> {
        let rank = |k: &Key| self.wanted.iter().position(|w| w == k).unwrap_or(usize::MAX);
        let found = self.ready.iter().filter(|(_, scene)| Arc::strong_count(scene) == 1).map(|(k, _)| *k).max_by_key(rank).filter(|k| rank(k) > rank(&key))?;
        self.ready.remove(&found)
    }
}

impl City {
    /// `memory` bytes hold the vertices.
    pub fn load(dir: &str, heap: &mut Heap, memory: usize) -> io::Result<Self> {
        let path = format!("{dir}/city.bin");
        let index = Arc::new(Index::load(&path)?);
        let chunk = index.places.iter().map(|p| p.vertices).max().unwrap_or(16).next_multiple_of(4096);
        let vertices = Slots::new(heap, chunk, (memory / chunk).min(index.places.len()))?;
        let triangles = Slots::new(heap, index.largest(), 18)?;
        println!("{} cells; {} of {} chunks of {} KB fit; {} KB of triangles for a cell", index.spots.len(), vertices.free.len(), index.places.len(), chunk / 1024, triangles.size / 1024);
        let shared = Arc::new((Mutex::new(Shared::default()), Condvar::new()));
        let mut loader =
            Loader { index: index.clone(), city: File::open(path)?, lists: File::open(format!("{dir}/cells.bin"))?, map: heap.map.clone(), vertices, triangles, chunks: HashMap::new(), clock: 0, buffer: Vec::new(), read: 0, full: Vec::new() };
        let theirs = shared.clone();
        let worker = std::thread::Builder::new().name("street".into()).spawn(move || {
            let (lock, bell) = &*theirs;
            let mut wish = 0;
            loop {
                let now = lock.lock().unwrap().wish;
                if now != wish {
                    wish = now;
                    loader.full.clear();
                }
                match loader.step(lock) {
                    Ok(true) => bell.notify_all(),
                    Ok(false) => {
                        let shared = lock.lock().unwrap();
                        if shared.over {
                            return;
                        }
                        // A new wish, or a frame that lets go of a cell.
                        if shared.wish == wish {
                            drop(bell.wait_timeout(shared, std::time::Duration::from_millis(30)).unwrap());
                        }
                    }
                    Err(error) => {
                        lock.lock().unwrap().failed = Some(error.to_string());
                        return bell.notify_all();
                    }
                }
                if lock.lock().unwrap().over {
                    return;
                }
            }
        })?;
        Ok(Self { index, shared, worker: Some(worker) })
    }
    /// The cell to draw for `eye`, and the cells to have ready: around the eye,
    /// around where it goes, and on the circle it takes about `pivot`. Waits only
    /// when nothing near is there, and then for memory too: cells of the frames
    /// on their way fill it up to a third cell far from theirs, so another thread
    /// than the caller's has to let go of them.
    pub fn scene(&self, eye: Vec3, speed: Vec3, pivot: Vec3, mood: Mood, exact: bool) -> io::Result<Arc<Scene>> {
        let index = &*self.index;
        let here = index.nearest(eye[0], eye[1]);
        let mut wanted: Vec<Key> = vec![(here, mood)];
        let mut add = |x: f32, y: f32| {
            if let Some(n) = index.spot(x, y) {
                if !wanted.contains(&(n, mood)) {
                    wanted.push((n, mood));
                }
            }
        };
        for ahead in [0.35, 0.8, 1.4] {
            add(eye[0] + speed[0] * ahead, eye[1] + speed[1] * ahead);
        }
        let arm = [eye[0] - pivot[0], eye[1] - pivot[1]];
        for turn in [0.35f32, 0.75, 1.2, 1.8] {
            for turn in [turn, -turn] {
                let (s, c) = turn.sin_cos();
                add(pivot[0] + arm[0] * c - arm[1] * s, pivot[1] + arm[0] * s + arm[1] * c);
            }
        }
        for [i, j] in [[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]] {
            add(eye[0] + i * index.size, eye[1] + j * index.size);
        }
        // Weather changes: the other lists of the place we are in.
        wanted.truncate(13);
        wanted.push((here, if mood == Mood::Dry { Mood::Wet } else { Mood::Dry }));
        let (lock, bell) = &*self.shared;
        let mut shared = lock.lock().unwrap();
        if shared.wanted != wanted {
            shared.wanted = wanted;
            shared.wish += 1;
            bell.notify_all();
        }
        loop {
            if let Some(error) = shared.failed.take() {
                return Err(io::Error::other(error));
            }
            if let Some(scene) = shared.ready.get(&(here, mood)) {
                return Ok(scene.clone());
            }
            let far = |s: &Scene| dot(sub(s.center, eye), sub(s.center, eye));
            let near = shared.ready.iter().filter(|((_, m), s)| *m == mood && far(s) < (2.2 * index.size).powi(2)).min_by(|a, b| far(a.1).total_cmp(&far(b.1)));
            if let Some((_, scene)) = near.filter(|_| !exact) {
                let scene = scene.clone();
                shared.lent += 1;
                return Ok(scene);
            }
            shared = bell.wait(shared).unwrap();
        }
    }
    /// Cells made so far, bytes read for them, and pictures that had to do with
    /// the cell beside theirs.
    pub fn report(&self) -> [usize; 3] {
        let shared = self.shared.0.lock().unwrap();
        [shared.made, shared.read, shared.lent]
    }
}
impl Drop for City {
    fn drop(&mut self) {
        let (lock, bell) = &*self.shared;
        lock.lock().unwrap().over = true;
        bell.notify_all();
        let _ = self.worker.take().map(|w| w.join());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn masks_pick_triangles() {
        let corners: Vec<u16> = (0..60).collect();
        let mut out = Vec::new();
        pick(&mut out, &corners, &[0b1000_0001, 255, 0b1001]);
        let want: Vec<u16> = [0, 7].into_iter().chain(8..16).chain([16, 19]).flat_map(|f| [f * 3, f * 3 + 1, f * 3 + 2]).collect();
        assert_eq!(out, want);
    }
    /// With `EDINBURGH` at the baked street: jumps between places far apart, with
    /// two frames on their way that hold their cells until they are drawn.
    #[test]
    fn a_jump_waits_for_the_frames_before_it() {
        let Ok(dir) = std::env::var("EDINBURGH") else { return eprintln!("skipped: EDINBURGH is not set") };
        let memory = super::super::STREET;
        let mut heap = Heap::plain(memory + (32 << 20)).unwrap();
        let city = City::load(&dir, &mut heap, memory).unwrap();
        let (to_draw, draws) = std::sync::mpsc::sync_channel::<Arc<Scene>>(1);
        let (made, told) = std::sync::mpsc::channel();
        let drawer = std::thread::spawn(move || draws.into_iter().for_each(|scene| {
            std::thread::sleep(std::time::Duration::from_millis(5));
            drop(scene);
        }));
        std::thread::spawn(move || {
            let count = city.index.spots.len();
            for n in 0..150 {
                let at = city.index.spots[n * 577 % count].center;
                for step in 0..3 {
                    let eye = [at[0] + step as f32 * city.index.size, at[1], at[2]];
                    let scene = city.scene(eye, [0.0; 3], eye, if n % 5 == 4 { Mood::Dry } else { Mood::Wet }, false).unwrap();
                    to_draw.send(scene).unwrap();
                }
                made.send(n).unwrap();
            }
        });
        for n in 0..150 {
            assert_eq!(told.recv_timeout(std::time::Duration::from_secs(5)), Ok(n), "jump {n} never ends");
        }
        drawer.join().unwrap();
    }
}
