//! The street as ThreeRT prepared it for every device (docs/PREPARE.md there),
//! read as the camera moves through it: its console/still reads what shows from
//! the places around the camera, and the vertices of that, into the GPU's memory
//! on a thread of its own.
use super::{
    camera::{dot, sub, Camera, Vec3, AROUND},
    ground::Ground,
};
use crate::mem::{Block, Heap, Mapping};
use std::{fs::File, io, sync::Arc};
use threert_still::{Choice, Key, Memory, Place, Still, Stream};

/// The materials that `materials.ts` has programs for. From the second number on
/// they lie on the ground and carry the mirror image.
pub const NAMES: [&str; 13] = ["plain", "blocks", "roof", "rubble", "plaster", "stone", "kirk", "fronts", "fabric", "road", "flags", "paving", "water"];
pub const WET: usize = 9;
/// Puddles, there after rain.
const WATER: usize = 12;
/// Places in memory: around the camera, and those that frames on their way hold.
const PLACES: usize = 18;

/// The view of dry ground; or of wet ground, and its mirror.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mood {
    Dry,
    Wet,
}

/// Triangles with one origin and one material, and the box around their block.
pub struct Draw {
    pub center: Vec3,
    pub half: Vec3,
    pub origin: Vec3,
    pub unit: f32,
    pub material: usize,
    pub vertices: u32,
    pub last: u32,
    pub indices: u32,
    pub count: u32,
    /// Near things first; the depth test finds the others hidden.
    order: f32,
}
/// The GPU's memory for what a stream reads: slots for vertices and for indices.
pub struct Slots {
    pub map: Arc<Mapping>,
    pub blocks: [Arc<Vec<Block>>; 2],
}
impl Memory for Slots {
    fn vertices(&mut self, slot: usize, bytes: &[u8]) {
        self.map.copy(self.blocks[0][slot].offset, bytes);
    }
    fn indices(&mut self, slot: usize, indices: &[u16]) {
        let bytes = unsafe { std::slice::from_raw_parts(indices.as_ptr().cast::<u8>(), indices.len() * 2) };
        self.map.copy(self.blocks[1][slot].offset, bytes);
    }
}

pub struct City {
    still: Arc<Still>,
    stream: Stream,
    /// The slots for vertices and for indices.
    blocks: [Arc<Vec<Block>>; 2],
    /// By block, its middle and half its size.
    boxes: Vec<(Vec3, Vec3)>,
    /// Numbers in `NAMES`.
    materials: Vec<usize>,
}
impl City {
    /// `memory` bytes hold the vertices.
    pub fn load(dir: &str, heap: &mut Heap, memory: usize) -> io::Result<Self> {
        let still = Still::read(&std::fs::read(format!("{dir}/street.bin"))?).map_err(io::Error::other)?;
        let number = |name: &String| NAMES.iter().position(|n| n == name).ok_or_else(|| io::Error::other(format!("no program for {name}")));
        let materials = still.materials.iter().map(number).collect::<io::Result<_>>()?;
        let view = |name: &str| still.views.iter().position(|v| v == name).ok_or_else(|| io::Error::other(format!("no lists for {name}")));
        // In the order of `Mood`.
        let sets: [&[usize]; 2] = [&[view("dry")?], &[view("wet")?, view("mirror")?]];
        let size = still.portion().next_multiple_of(4096);
        let mut slots = |size: usize, count: usize| (0..count).map(|_| heap.alloc(size, 4096)).collect::<io::Result<Vec<_>>>().map(Arc::new);
        let indices = (still.place(&sets) * 2).next_multiple_of(4096);
        let blocks = [slots(size, (memory / size).min(still.parts.len()))?, slots(indices, PLACES)?];
        println!("{} of {} portions of {} KB fit; {} KB of triangles for a place", blocks[0].len(), still.parts.len(), size / 1024, indices / 1024);
        let files = (0..still.list_files()).map(|n| File::open(format!("{dir}/street-lists{n}.bin"))).collect::<io::Result<_>>()?;
        let still = Arc::new(still);
        let counts = [blocks[0].len(), PLACES];
        let stream = Stream::new(still.clone(), File::open(format!("{dir}/street0.bin"))?, files, &sets, Slots { map: heap.map.clone(), blocks: blocks.clone() }, counts)?;
        let boxes = still.bounds().iter().map(|(low, high)| (std::array::from_fn(|k| (low[k] + high[k]) * 0.5), std::array::from_fn(|k| (high[k] - low[k]) * 0.5))).collect();
        Ok(Self { still, stream, blocks, boxes, materials })
    }
    /// What shows from `eye`. Places to have ready are around the eye, around
    /// where it goes, and on the circle it takes about `pivot`. `home` is where a
    /// cut will lead one day: ready when nothing else needs the memory.
    pub fn scene(&self, eye: Vec3, speed: Vec3, pivot: Vec3, mood: Mood, home: Option<(Vec3, Mood)>, exact: bool) -> io::Result<Arc<Place>> {
        let here = self.still.row(eye).unwrap_or_else(|| self.still.nearest(eye));
        let mut wanted: Vec<Key> = vec![(here, mood as usize)];
        let mut at = vec![(here, eye)];
        let mut add = |x: f32, y: f32| {
            if let Some(n) = self.still.row([x, y, eye[2]]) {
                if !wanted.contains(&(n, mood as usize)) {
                    wanted.push((n, mood as usize));
                    at.push((n, [x, y, eye[2]]));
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
        let size = self.still.square();
        for [i, j] in [[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]] {
            add(eye[0] + i * size, eye[1] + j * size);
        }
        // Weather changes: the other lists of the place we are in.
        wanted.truncate(13 - home.is_some() as usize);
        wanted.push((here, 1 - mood as usize));
        if let Some((at, mood)) = home {
            let key = (self.still.row(at).unwrap_or_else(|| self.still.nearest(at)), mood as usize);
            if !wanted.contains(&key) {
                wanted.push(key);
            }
        }
        // The next place will do for a moment.
        self.stream.place(&wanted, |(row, set)| {
            let (_, p) = at.iter().find(|(n, _)| *n == row).filter(|_| set == mood as usize && !exact)?;
            let d = sub(*p, eye);
            Some(dot(d, d)).filter(|d| *d < (1.5 * size).powi(2))
        })
    }
    /// What `cam` sees of it, near things first.
    pub fn choose(&self, place: &Place, cam: &Camera, mirror: bool, puddles: bool, choice: &mut Choice) -> Vec<Draw> {
        let Some(list) = place.lists.get(mirror as usize) else { return Vec::new() };
        self.still.pick(list, &cam.planes(), cam.eye, choice);
        let draw = |d: &threert_still::Draw| {
            let block = &self.still.blocks[d.block as usize];
            let (center, half) = self.boxes[d.block as usize];
            let material = self.materials[block.material as usize];
            if material == WATER && !puddles {
                return None;
            }
            // A long thing that starts near is mostly behind a short one there, and paving under other paving follows.
            let middle = sub(center, cam.eye);
            let order = d.near.sqrt() + dot(middle, middle).sqrt() + if d.behind { 1e6 } else { 0.0 };
            Some(Draw {
                center,
                half,
                origin: block.origin,
                unit: block.unit,
                material,
                vertices: self.blocks[0][place.vertices(block.part)?].bus + block.vertices,
                last: block.count - 1,
                indices: self.blocks[1][list.slot].bus + d.first * 2,
                count: d.count,
                order,
            })
        };
        let mut out: Vec<Draw> = choice.draws.iter().filter_map(draw).collect();
        out.sort_by(|a, b| a.order.total_cmp(&b.order));
        out
    }
    /// Places made so far, bytes read for them, and pictures that had to do with
    /// the place beside theirs.
    pub fn report(&self) -> [usize; 3] {
        let told = self.stream.report();
        [told.made, told.read, told.lent]
    }
}

/// The slope from `eye` up to the highest ground, in directions all around: the
/// mirror image has nothing above it.
pub fn rise(ground: &Ground, eye: Vec3) -> [f32; AROUND] {
    let step = std::f32::consts::TAU / AROUND as f32;
    std::array::from_fn(|n| {
        let mut top = -1.0f32;
        for part in [0.17, 0.5, 0.83] {
            let (s, c) = ((n as f32 + part) * step - std::f32::consts::PI).sin_cos();
            let mut far = 1.0;
            while far < 250.0 {
                let height = ground.elevation(eye[0] + c * far, eye[1] + s * far);
                if height > 0.0 {
                    top = top.max((height - eye[2]) / far);
                }
                far *= 1.12;
            }
        }
        top
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    /// With `EDINBURGH` at the prepared street: jumps between places far apart,
    /// with two frames on their way that hold their places until they are drawn.
    #[test]
    fn a_jump_waits_for_the_frames_before_it() {
        let Ok(dir) = std::env::var("EDINBURGH") else { return eprintln!("skipped: EDINBURGH is not set") };
        let memory = super::super::STREET;
        let mut heap = Heap::plain(memory + (40 << 20)).unwrap();
        let city = City::load(&dir, &mut heap, memory).unwrap();
        let (to_draw, draws) = std::sync::mpsc::sync_channel::<Arc<Place>>(1);
        let (made, told) = std::sync::mpsc::channel();
        let drawer = std::thread::spawn(move || {
            draws.into_iter().for_each(|place| {
                std::thread::sleep(std::time::Duration::from_millis(5));
                drop(place);
            })
        });
        std::thread::spawn(move || {
            for n in 0..150usize {
                let at = [-45.0 + (n * 577 % 90) as f32, 300.0 + (n * 131 % 30) as f32, 88.0];
                for step in 0..3 {
                    let eye = [at[0] + step as f32 * city.still.square(), at[1], at[2]];
                    to_draw.send(city.scene(eye, [0.0; 3], eye, if n % 5 == 4 { Mood::Dry } else { Mood::Wet }, None, false).unwrap()).unwrap();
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
