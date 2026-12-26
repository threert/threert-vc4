//! The EdinburghRT street on bare V3D: the survey `scenes/edinburgh/cook.py`
//! wrote, the walk `record.ts` recorded, and the materials `materials.ts`
//! compiled. Selection of batches and detail follows that project's
//! `vita/src/city.rs`.
use crate::{
    bench::{write_ppm, Rig},
    bundle::Bundle,
    gpu::{self, Arena, Env, List, Mesh, Pass, Target, Tiles},
    mem::{Firmware, Mapping},
    texture::{self, Format, Sampler, Texture},
};
use std::{
    fs::File,
    io::{self, Read},
    time::{Duration, Instant},
};

type Vec3 = [f32; 3];
const LEVELS: usize = 16;
const NAMES: [&str; 13] = ["plain", "blocks", "roof", "rubble", "plaster", "stone", "kirk", "fronts", "fabric", "road", "flags", "paving", "water"];
/// Materials from here on lie on the ground and carry the mirror image.
const WET: usize = 9;
const TOUR: usize = 144;
const LIGHT: usize = 22;
/// The surveyed paving, as `cook.py` has it.
const BASIN: [f32; 2] = [-80.0, 278.0];

fn dot(a: Vec3, b: Vec3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn sub(a: Vec3, b: Vec3) -> Vec3 {
    std::array::from_fn(|k| a[k] - b[k])
}
fn scale(a: Vec3, b: f32) -> Vec3 {
    a.map(|v| v * b)
}

#[derive(Clone, Copy)]
struct Camera {
    eye: Vec3,
    /// Right and up, divided by the tangents of the half angles, and forward.
    axes: [Vec3; 3],
    tan: [f32; 2],
}
impl Camera {
    fn new(eye: Vec3, yaw: f32, pitch: f32, tan: [f32; 2]) -> Self {
        let ((sy, cy), (sp, cp)) = (yaw.sin_cos(), pitch.sin_cos());
        let axes = [scale([sy, -cy, 0.0], 1.0 / tan[0]), scale([-sp * cy, -sp * sy, cp], 1.0 / tan[1]), [cp * cy, cp * sy, sp]];
        Self { eye, axes, tan }
    }
    /// The same view reflected in the plane through height `z` below the eye
    /// with slopes `sx`, `sy`.
    fn mirror(&self, [sx, sy, z]: Vec3) -> Self {
        let n = [-sx, -sy, 1.0];
        let k = 2.0 / dot(n, n);
        let eye = sub(self.eye, scale(n, k * (self.eye[2] - z)));
        Self { eye, axes: self.axes.map(|a| sub(a, scale(n, k * dot(a, n)))), tan: self.tan }
    }
    /// Local units at `origin` to clip space, z in -w..w. `turned` rotates the
    /// picture by a quarter turn, for a panel that lies on its side.
    /// z in clip space is the first times w plus the second. The street ends at
    /// 0.998 of the depth range; the dome is behind it.
    const DEPTH: [f32; 2] = {
        let (near, far) = (0.125, 790.0);
        [0.998 * (far + near) / (far - near), -0.998 * 2.0 * near * far / (far - near)]
    };
    fn matrix(&self, origin: Vec3, unit: f32, turned: bool) -> [f32; 16] {
        let offset = sub(origin, self.eye);
        let [x, y, f] = self.axes;
        let [x, y] = if turned { [y, scale(x, -1.0)] } else { [x, y] };
        let [a, b] = Self::DEPTH;
        let depth = dot(f, offset);
        let row = |v: Vec3, w: f32| [v[0] * unit, v[1] * unit, v[2] * unit, w];
        let rows = [row(x, dot(x, offset)), row(y, dot(y, offset)), row(scale(f, a), depth * a + b), row(f, depth)];
        std::array::from_fn(|n| rows[n / 4][n % 4])
    }
    fn distance2(&self, center: Vec3, half: Vec3) -> Option<f32> {
        let d = sub(center, self.eye);
        let [x, y, f] = self.axes;
        for n in [f, sub(f, x), sub(f, scale(x, -1.0)), sub(f, y), sub(f, scale(y, -1.0))] {
            if dot(n, d) < -(n[0].abs() * half[0] + n[1].abs() * half[1] + n[2].abs() * half[2]) {
                return None;
            }
        }
        let q: Vec3 = std::array::from_fn(|k| (d[k].abs() - half[k]).max(0.0));
        Some(dot(q, q))
    }
}

struct Batch {
    center: Vec3,
    half: Vec3,
    origin: Vec3,
    unit: f32,
    material: usize,
    vertices: u32,
    last: u32,
    /// The strongest lamps here: index and candela.
    lamps: [(usize, f32); 3],
}
struct Prefixes {
    batch: usize,
    indices: u32,
    counts: [u16; LEVELS],
}
impl Prefixes {
    fn count(&self, bias: i32, level: usize) -> u32 {
        if level > LEVELS {
            return 0;
        }
        self.counts[((level as i32 - bias).max(0) as usize).min(LEVELS - 1)] as u32
    }
}
struct Draw {
    list: usize,
    indices: u32,
    distance2: f32,
}
#[derive(Default)]
struct Draws {
    ranges: Vec<Draw>,
    scratch: Vec<(usize, i32, f32)>,
    triangles: u32,
    potential: u32,
}

struct Street {
    batches: Vec<Batch>,
    lists: Vec<Prefixes>,
    size: [i32; 2],
    grid: Vec3,
    heights: Vec<f32>,
    starts: Vec<u32>,
    entries: Vec<(u16, i16)>,
    lamps: Vec<[f32; 5]>,
    bed: Mesh,
    inside: Mesh,
}

fn words(bytes: &[u8]) -> Vec<u32> {
    bytes.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect()
}
fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

impl Street {
    fn load(path: &str, heap: &mut Firmware) -> io::Result<Self> {
        let mut file = File::open(path)?;
        let mut head = [0; 8];
        file.read_exact(&mut head)?;
        if &head[..4] != b"EDZ1" {
            return Err(io::Error::other("not a scene"));
        }
        let mut parts = std::collections::HashMap::new();
        let mut placed = std::collections::HashMap::new();
        for _ in 0..u32::from_le_bytes(head[4..].try_into().unwrap()) {
            let mut head = [0; 24];
            file.read_exact(&mut head)?;
            let name = String::from_utf8_lossy(&head[..16]).trim_end_matches('\0').to_string();
            let [size, pad] = [16, 20].map(|n| u32::from_le_bytes(head[n..n + 4].try_into().unwrap()) as usize);
            file.read_exact(&mut vec![0; pad])?;
            if ["bed.v", "bed.i", "inside.v", "inside.i", "index", "vertices"].contains(&name.as_str()) {
                // Straight to the GPU's memory, a piece at a time.
                let block = heap.alloc(size, 16)?;
                let mut piece = vec![0; 1 << 20];
                let mut at = 0;
                while at < size {
                    let n = piece.len().min(size - at);
                    file.read_exact(&mut piece[..n])?;
                    heap.map.copy(block.offset + at, &piece[..n]);
                    at += n;
                }
                placed.insert(name, block);
            } else {
                let mut data = vec![0; size];
                file.read_exact(&mut data)?;
                parts.insert(name, data);
            }
        }
        let lamps: Vec<[f32; 5]> = floats(&parts["lamps"]).as_chunks::<5>().0.to_vec();
        let (vertices, index) = (placed["vertices"].bus, placed["index"].bus);
        let batches = parts["batches"]
            .chunks_exact(52)
            .map(|row| {
                let f = floats(&row[..40]);
                let w = words(&row[40..]);
                let center = [f[0], f[1], f[2]];
                let mut near: Vec<(usize, f32)> = lamps
                    .iter()
                    .enumerate()
                    .map(|(n, l)| {
                        let d = sub([l[0], l[1], l[2]], center);
                        (n, l[4] / dot(d, d).max(0.5))
                    })
                    .collect();
                near.sort_by(|a, b| b.1.total_cmp(&a.1));
                Batch {
                    center,
                    half: [f[3], f[4], f[5]],
                    origin: [f[6], f[7], f[8]],
                    unit: f[9],
                    material: w[0] as usize,
                    vertices: vertices + w[1],
                    last: w[2] - 1,
                    lamps: std::array::from_fn(|n| (near[n].0, lamps[near[n].0][4])),
                }
            })
            .collect();
        let lists = parts["lists"]
            .chunks_exact(40)
            .map(|row| {
                let w = words(&row[..8]);
                Prefixes { batch: w[0] as usize, indices: index + w[1], counts: std::array::from_fn(|n| u16::from_le_bytes([row[8 + n * 2], row[9 + n * 2]])) }
            })
            .collect();
        let cells = &parts["cells"];
        let size = words(&cells[..8]);
        let grid = floats(&cells[8..20]);
        let n = (size[0] * size[1]) as usize;
        let mesh = |name: &str| {
            let (v, i) = (placed[&format!("{name}.v")], placed[&format!("{name}.i")]);
            Mesh { vertices: v.bus, indices: i.bus, count: i.size as u32 / 2, last: v.size as u32 / 20 - 1 }
        };
        Ok(Self {
            batches,
            lists,
            size: [size[0] as i32, size[1] as i32],
            grid: [grid[0], grid[1], grid[2]],
            heights: floats(&cells[20..20 + n * 4]),
            starts: words(&cells[20 + n * 4..]),
            entries: parts["entries"].as_chunks::<4>().0.iter().map(|e| (u16::from_le_bytes([e[0], e[1]]), u16::from_le_bytes([e[2], e[3]]) as i16 - 16)).collect(),
            bed: mesh("bed"),
            inside: mesh("inside"),
            lamps,
        })
    }
    fn cell(&self, eye: Vec3) -> Option<usize> {
        let [i, j] = [0, 1].map(|k| ((eye[k] - self.grid[k]) / self.grid[2]).round() as i32);
        if i < 0 || j < 0 || i >= self.size[0] || j >= self.size[1] {
            return None;
        }
        let cell = (i + j * self.size[0]) as usize;
        let z = self.heights[cell];
        (z > 0.0 && (eye[2] - z).abs() < 2.2 && self.starts[cell] < self.starts[cell + 1]).then_some(cell)
    }
    /// What `cam` sees from `cell`, with detail lowered until `budget`
    /// triangles remain, near batches first.
    fn choose(&self, cam: &Camera, draws: &mut Draws, budget: u32, cell: usize, mirror: bool) {
        draws.ranges.clear();
        draws.scratch.clear();
        let mut sums = [0u32; LEVELS + 2];
        for &(id, bias) in &self.entries[self.starts[cell] as usize..self.starts[cell + 1] as usize] {
            let (id, bias) = (id as usize, bias as i32);
            let list = &self.lists[id];
            let b = &self.batches[list.batch];
            if mirror && b.material >= WET {
                continue;
            }
            let Some(d2) = cam.distance2(b.center, b.half) else { continue };
            let bias = bias - b.paving_lod(d2);
            if list.count(bias, 0) == 0 {
                continue;
            }
            draws.scratch.push((id, bias, d2));
            for (level, sum) in sums.iter_mut().enumerate() {
                let count = list.count(bias, level);
                if count == 0 {
                    break;
                }
                *sum += count;
            }
        }
        draws.potential = sums[0];
        let shift = sums.iter().position(|&n| n <= budget).unwrap();
        // Between two levels of detail, so no step shows across the street.
        let finer = shift.saturating_sub(1);
        let factor = if shift == 0 { 0 } else { (((budget - sums[shift]) as u64) << 16) / (sums[finer] - sums[shift]) as u64 } as u32;
        draws.triangles = 0;
        let mut carry = 0;
        for &(id, bias, d2) in &draws.scratch {
            let list = &self.lists[id];
            let low = list.count(bias, shift);
            let extra = (list.count(bias, finer) - low) * factor + carry;
            let n = low + (extra >> 16);
            carry = extra & 65535;
            if n > 0 {
                draws.ranges.push(Draw { list: id, indices: n * 3, distance2: d2 });
                draws.triangles += n;
            }
        }
        draws.ranges.sort_by(|a, b| a.distance2.total_cmp(&b.distance2));
    }
}
impl Batch {
    /// Paving slabs are separate solids near the camera only.
    fn paving_lod(&self, d2: f32) -> i32 {
        if !matches!(self.material, 10 | 11) || self.center[0].abs() + self.half[0] > 92.0 || (self.center[1] - 328.0).abs() + self.half[1] > 46.0 || self.half[2] > 0.8 {
            return 0;
        }
        (((d2.to_bits() >> 23) as i32 - 134) * 2).clamp(0, 12)
    }
}

/// The recorded walk with its light, sampled at any time.
struct Tour {
    state: Vec<f32>,
    light: Vec<f32>,
}
struct Moment {
    state: Vec<f32>,
    light: Vec<f32>,
}
impl Tour {
    fn seconds(&self) -> f32 {
        (self.state.len() / TOUR - 1) as f32 / 30.0
    }
    fn at(&self, seconds: f32) -> Moment {
        let n = (seconds * 30.0).clamp(0.0, self.seconds() * 30.0);
        let (a, t) = ((n as usize).min(self.state.len() / TOUR - 2), n.fract());
        let blend = |v: &[f32], w: usize| (0..w).map(|k| v[a * w + k] + (v[(a + 1) * w + k] - v[a * w + k]) * t).collect::<Vec<f32>>();
        let mut state = blend(&self.state, TOUR);
        // The short way round.
        let (y0, y1) = (self.state[a * TOUR + 3], self.state[(a + 1) * TOUR + 3]);
        let turn = (y1 - y0 + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI;
        state[3] = y0 + turn * t;
        Moment { state, light: blend(&self.light, LIGHT) }
    }
}

struct Options {
    at: Vec<f32>,
    seconds: f32,
    mirror: bool,
    multisample: bool,
    turned: bool,
    budget: u32,
    mirror_budget: u32,
    exposure: f32,
    ripple: f32,
    gain: f32,
    cull: bool,
    tall: f32,
    shot: bool,
    from: f32,
    counters: bool,
    set: Vec<(String, f32)>,
}

/// Uniform slots written for every batch.
struct Slots {
    unit: Option<usize>,
    offset: [Option<usize>; 3],
    clip: [Option<usize>; 16],
    lamps: [[Option<usize>; 4]; 3],
    basin: [Option<usize>; 2],
}

struct Frame {
    arena: Arena,
    tiles: [Tiles; 2],
}

const MIRROR: [u32; 2] = [384, 640];

struct World {
    street: Street,
    bundle: Bundle,
    env: Env,
    slots: Slots,
    dome: Mesh,
    mirror: u32,
    /// Bundle indices of each street material: near and in the mirror.
    near: [usize; 13],
    far: [usize; 13],
    sky: [usize; 2],
    bed: usize,
    draws: [Draws; 2],
    cell: usize,
    wet: f32,
    debug: bool,
}

fn dome(heap: &mut Firmware) -> io::Result<Mesh> {
    let (nx, ny) = (48u16, 24u16);
    let (mut vertices, mut indices) = (Vec::new(), Vec::new());
    for j in 0..=ny {
        let v = j as f32 / ny as f32;
        let (h, r) = ((v - 0.5) * std::f32::consts::PI).sin_cos();
        for i in 0..=nx {
            let u = i as f32 / nx as f32;
            let (s, c) = ((u - 0.5) * std::f32::consts::TAU).sin_cos();
            for value in [c * r, -s * r, h, u, v * 2.0 - 1.0] {
                vertices.extend(value.to_le_bytes());
            }
            if j < ny && i < nx {
                let a = j * (nx + 1) + i;
                let b = a + nx + 1;
                for k in [a, b, b + 1, a, b + 1, a + 1] {
                    indices.extend(k.to_le_bytes());
                }
            }
        }
    }
    let count = indices.len() as u32 / 2;
    Ok(Mesh { vertices: heap.upload(&vertices, 16)?.bus, indices: heap.upload(&indices, 16)?.bus, count, last: (nx as u32 + 1) * (ny as u32 + 1) - 1 })
}

impl World {
    fn load(dir: &str, heap: &mut Firmware) -> io::Result<Self> {
        let start = Instant::now();
        let street = Street::load(&format!("{dir}/scene.bin"), heap)?;
        let bundle = Bundle::load(&std::fs::read(format!("{dir}/materials.qpu"))?, heap)?;
        let mut env = Env::new(&bundle);
        for name in bundle.names.clone() {
            let Ok(bytes) = std::fs::read(format!("{dir}/{name}.tex")) else { continue };
            let map = Texture::from_file(&bytes).ok_or_else(|| io::Error::other(format!("{name}.tex")))?;
            let at = heap.upload(&map.data, 4096)?;
            let clamp = match name.as_str() {
                "clouds" => [0, 1],
                "basin" | "bed" => [1, 1],
                _ => [0, 0],
            };
            env.texture(&bundle, &name, map.config(at.bus, Sampler { wrap: clamp, ..Default::default() }));
        }
        let mirror = heap.alloc((MIRROR[0] * MIRROR[1] * 4) as usize, 4096)?.bus;
        env.texture(&bundle, "mirror", texture::config(Format::Rgba8888, MIRROR, 1, mirror, Sampler { wrap: [1, 1], ..Default::default() }));
        let slot = |name: &str| bundle.name(name);
        let slots = Slots {
            unit: slot("unit"),
            offset: ["x", "y", "z"].map(|c| slot(&format!("offset.{c}"))),
            clip: std::array::from_fn(|n| slot(&format!("clip.{}{}", n / 4, n % 4))),
            lamps: std::array::from_fn(|n| ["x", "y", "z", "w"].map(|c| slot(&format!("lamp{n}.{c}")))),
            basin: ["x", "y"].map(|c| slot(&format!("basinOrigin.{c}"))),
        };
        let near = NAMES.map(|n| bundle.material(n));
        let far = NAMES.map(|n| if ["road", "flags", "paving", "water"].contains(&n) { 0 } else { bundle.material(&format!("{n}.far")) });
        let sky = ["sky", "sky.far"].map(|n| bundle.material(n));
        let bed = bundle.material("bed");
        let dome = dome(heap)?;
        println!("{} batches, {} lists; {:.1} MB of GPU memory, {:.1} s to load", street.batches.len(), street.lists.len(), heap.used() as f32 / 1e6, start.elapsed().as_secs_f32());
        Ok(Self { street, bundle, env, slots, dome, mirror, near, far, sky, bed, draws: Default::default(), cell: 0, wet: 0.0, debug: false })
    }
    fn set(&mut self, name: &str, value: f32) {
        self.env.set(&self.bundle, name, value);
    }
    fn set3(&mut self, name: &str, value: &[f32]) {
        for (c, v) in ["x", "y", "z", "w"].iter().zip(value) {
            self.env.set(&self.bundle, &format!("{name}.{c}"), *v);
        }
    }
    fn light(&mut self, m: &Moment, cam: &Camera, o: &Options) {
        const PI: f32 = std::f32::consts::PI;
        let (s, l) = (&m.state, &m.light);
        self.set3("sky", &l[16..19]);
        self.set3("sun", &[l[9], l[10], l[11]].map(|v| v / PI));
        // Flux is baked for 13.24 h and 16.51 h.
        let late = ((s[16] - 13.24) / 3.27).clamp(0.0, 1.0);
        self.set3("sunMix", &[1.0 - late, late]);
        self.set3("lampColour", &[1.0, 0.691, 0.417].map(|v| v / PI));
        self.set("lamps", s[20]);
        self.set("arcade", s[21]);
        self.set("signs", 0.05 + 0.95 * s[20]);
        self.set3("haze", &l[12..15]);
        self.set("fog", l[15] * l[15] * std::f32::consts::LOG2_E);
        self.set3("zenith", &l[0..3]);
        self.set3("horizonColour", &l[3..6]);
        self.set3("forward", &l[6..9]);
        self.set3("sunDirection", &s[27..30]);
        self.set("wet", s[18]);
        self.wet = s[18];
        // The picture adapts by about half of the change in light.
        let level = (l[17] + 0.35 * l[10] / PI).max(0.02);
        self.set("exposure", o.exposure * (1.5 / level).powf(0.5).clamp(0.4, 3.4));
        self.set("mirrorGain", o.gain);
        let [x, y, f] = cam.axes;
        let (x, y) = if o.turned { (y, scale(x, -1.0)) } else { (x, y) };
        // A film tilted by d turns the reflected ray by 2 d along the view and
        // by its share of the downward look across it.
        let _ = y;
        let across = scale(x, 0.12 * o.ripple);
        let along = scale([f[0], f[1], 0.0], -o.ripple / cam.tan[1]);
        self.set3("rippleX", &across);
        self.set3("rippleY", &along);
        for (name, value) in &o.set {
            self.set(name, *value);
        }
    }
    fn batch(&mut self, cam: &Camera, origin: Vec3, unit: f32, lamps: &[(usize, f32); 3], turned: bool) {
        let v = &mut self.env.values;
        let mut put = |slot: Option<usize>, value: f32| {
            if let Some(n) = slot {
                v[n] = value.to_bits();
            }
        };
        put(self.slots.unit, unit);
        let offset = sub(origin, cam.eye);
        for k in 0..3 {
            put(self.slots.offset[k], offset[k]);
        }
        for (slot, value) in self.slots.clip.iter().zip(cam.matrix(origin, unit, turned)) {
            put(*slot, value);
        }
        for (slots, &(n, cd)) in self.slots.lamps.iter().zip(lamps) {
            let l = self.street.lamps[n];
            for k in 0..3 {
                put(slots[k], l[k] - cam.eye[k]);
            }
            put(slots[3], cd);
        }
        for k in 0..2 {
            put(self.slots.basin[k], origin[k] - BASIN[k]);
        }
    }
    /// One picture of the street: `which` is 0 for the view, 1 for the mirror.
    fn pass(&mut self, map: &Mapping, frame: &mut Frame, target: Target, cam: &Camera, which: usize, o: &Options) -> io::Result<([List; 2], usize, usize)> {
        let mirror = which == 1;
        let mut pass = Pass::new(target, &frame.tiles[which]);
        pass.view(&self.bundle, &mut self.env);
        self.set("depthA", 0.5 + 0.5 * Camera::DEPTH[0]);
        self.set("depthB", 0.5 * Camera::DEPTH[1]);
        self.set("screen.invX", 1.0 / target.size[0] as f32);
        self.set("screen.invY", 1.0 / target.size[1] as f32);
        let table = if mirror { self.far } else { self.near };
        // One stream of fragment uniforms for each material.
        let mut streams = [0u32; 13];
        for (n, stream) in streams.iter_mut().enumerate() {
            if !(mirror && n >= WET) {
                *stream = frame.arena.stream(&self.bundle.materials[table[n]].fs, &self.env)?;
            }
        }
        // The mirror turns every triangle's winding around.
        pass.config(gpu::OPAQUE | if o.cull { if mirror { gpu::FRONT } else { gpu::BACK } } else { gpu::FRONT | gpu::BACK });
        let draws = std::mem::take(&mut self.draws[which]);
        for d in &draws.ranges {
            let list = &self.street.lists[d.list];
            let b = &self.street.batches[list.batch];
            // Puddles are their own shapes, there after rain.
            if b.material == 12 && self.wet < 0.5 {
                continue;
            }
            let (origin, unit, material, lamps) = (b.origin, b.unit, b.material, b.lamps);
            let mesh = Mesh { vertices: b.vertices, indices: list.indices, count: d.indices, last: b.last };
            self.batch(cam, origin, unit, &lamps, o.turned);
            pass.draw_with(&mut frame.arena, &self.bundle.materials[table[material]], streams[material], &self.env, &mesh)?;
        }
        self.draws[which] = draws;
        // The bed under the setts shows through gaps smaller than a pixel.
        let first = self.street.batches[0].lamps;
        pass.config(gpu::OPAQUE | gpu::FRONT | gpu::BACK);
        self.batch(cam, [0.0, 320.0, 86.0], 1.0 / 128.0, &first, o.turned);
        if !mirror {
            pass.draw(&mut frame.arena, &self.bundle.materials[self.bed], &self.env, &self.street.bed)?;
        }
        pass.draw_with(&mut frame.arena, &self.bundle.materials[table[0]], streams[0], &self.env, &self.street.inside)?;
        // The dome sits before the far plane, by more than the clipper's rounding.
        let mut clip = cam.matrix(cam.eye, 1.0, o.turned);
        for k in 0..4 {
            clip[8 + k] = clip[12 + k] * 0.999;
        }
        for (slot, value) in self.slots.clip.iter().zip(clip) {
            if let Some(n) = slot {
                self.env.values[*n] = value.to_bits();
            }
        }
        pass.config(gpu::FRONT | gpu::BACK | gpu::LESS_EQUAL | gpu::EARLY_Z);
        pass.draw(&mut frame.arena, &self.bundle.materials[self.sky[which]], &self.env, &self.dome)?;
        let (n, triangles) = (pass.draws, pass.triangles);
        Ok((pass.finish(map, &mut frame.arena, &frame.tiles[which], if self.debug { 0xffff_00ff } else { 0xff00_0000 })?, n, triangles))
    }
}

fn read(path: &str) -> io::Result<Vec<f32>> {
    Ok(floats(&std::fs::read(path)?))
}

/// The lists of one frame: the mirror image's, if there is one, and the view's.
struct Built {
    lists: Vec<[List; 2]>,
    draws: usize,
    triangles: usize,
    mirrored: usize,
    /// Milliseconds to choose what to draw and to write the lists.
    cpu: [f32; 2],
}

/// Builds the frame at `seconds` of the walk.
fn build(map: &Mapping, world: &mut World, tour: &Tour, frame: &mut Frame, target: Target, seconds: f32, o: &Options) -> io::Result<Built> {
    let start = Instant::now();
    let m = tour.at(seconds);
    let [w, h] = target.size.map(|n| n as f32);
    let ty = (m.state[5].to_radians() * 0.5).tan();
    let tan = if o.turned { [ty * h / w, ty] } else { [ty * o.tall * w / h, ty * o.tall] };
    let cam = Camera::new([m.state[0], m.state[1], m.state[2]], m.state[3], m.state[4], tan);
    world.cell = world.street.cell(cam.eye).unwrap_or(world.cell);
    let mirrored = cam.mirror([m.light[19], m.light[20], m.light[21]]);
    // Dry ground mirrors nothing.
    let mirror = o.mirror && m.state[18] > 0.02;
    let mut draws = std::mem::take(&mut world.draws);
    world.street.choose(&cam, &mut draws[0], o.budget, world.cell, false);
    if mirror {
        world.street.choose(&mirrored, &mut draws[1], o.mirror_budget, world.cell, true);
    }
    world.draws = draws;
    world.light(&m, &cam, o);
    let chosen = start.elapsed();
    frame.arena.reset();
    let mut lists = Vec::new();
    let mut second = 0;
    if mirror {
        let (made, _, triangles) = world.pass(map, frame, Target { bus: world.mirror, size: MIRROR, multisample: false, tiled: true }, &mirrored, 1, o)?;
        lists.push(made);
        second = triangles;
    }
    let (made, draws, triangles) = world.pass(map, frame, target, &cam, 0, o)?;
    lists.push(made);
    Ok(Built { lists, draws, triangles, mirrored: second, cpu: [chosen, start.elapsed() - chosen].map(|t| t.as_secs_f32() * 1e3) })
}

/// Plays the walk. The CPU writes one frame's lists while the binner works on
/// the frame before it and the renderer on the one before that.
fn film(rig: &mut Rig, world: &mut World, tour: &Tour, frames: &mut [Frame], o: &Options) -> io::Result<()> {
    use std::sync::mpsc::channel;
    struct Work {
        slot: usize,
        page: usize,
        lists: Vec<[List; 2]>,
    }
    let Rig { v3d, heap, panel } = rig;
    let (v3d, map) = (&*v3d, &heap.map);
    let targets: Vec<Target> = panel.pages.iter().map(|p| Target { bus: p.bus, size: panel.size, multisample: o.multisample, tiled: false }).collect();
    let limit = Duration::from_millis(1500);
    let start = Instant::now();
    let (mut count, mut cpu, mut triangles) = (0, [0f32; 2], 0);
    let mut stalls = [0f32; 2];
    std::thread::scope(|scope| {
        let (to_bin, bins) = channel::<Vec<List>>();
        let (to_render, renders) = channel::<Work>();
        let (free, freed) = channel::<(usize, [f32; 2])>();
        for slot in 0..frames.len() {
            let _ = free.send((slot, [0.0; 2]));
        }
        let binner = scope.spawn(move || -> io::Result<f32> {
            let mut busy = 0.0;
            for lists in bins {
                v3d.clear_caches();
                for list in lists {
                    let start = Instant::now();
                    let next = v3d.flushes().wrapping_add(1);
                    v3d.run(0, list.start, list.end);
                    v3d.wait_flush(next, limit)?;
                    busy += start.elapsed().as_secs_f32();
                }
            }
            Ok(busy)
        });
        let renderer = scope.spawn(move || -> io::Result<()> {
            for work in renders {
                let mut took = [0.0; 2];
                let views = work.lists.len();
                for (n, list) in work.lists.iter().enumerate() {
                    let start = Instant::now();
                    // The view reads the mirror image that is in memory now.
                    v3d.clear_caches();
                    let next = v3d.frames().wrapping_add(1);
                    v3d.run(1, list[1].start, list[1].end);
                    v3d.wait_frame(next, limit)?;
                    took[(n + 2 - views) & 1] = start.elapsed().as_secs_f32() * 1e3;
                }
                panel.flip(work.page)?;
                if free.send((work.slot, took)).is_err() {
                    break;
                }
            }
            panel.wait()
        });
        let mut made = || -> io::Result<()> {
            while start.elapsed() < Duration::from_secs_f32(o.seconds) {
                let Ok((slot, took)) = freed.recv() else { break };
                for k in 0..2 {
                    stalls[k] += took[k];
                }
                let page = count % targets.len();
                let built = build(map, world, tour, &mut frames[slot], targets[page], (o.from + start.elapsed().as_secs_f32()) % tour.seconds(), o)?;
                for k in 0..2 {
                    cpu[k] += built.cpu[k];
                }
                triangles += built.triangles;
                count += 1;
                if to_bin.send(built.lists.iter().map(|l| l[0]).collect()).is_err() || to_render.send(Work { slot, page, lists: built.lists }).is_err() {
                    break;
                }
            }
            Ok(())
        };
        let made = made();
        drop((to_bin, to_render));
        let busy = binner.join().unwrap()?;
        renderer.join().unwrap()?;
        made?;
        let n = count as f32;
        println!(
            "{count} frames, {:.1} fps, {} triangles; select {:.2} ms, lists {:.2} ms; binner {:.2} ms, mirror {:.2} ms, view {:.2} ms",
            n / start.elapsed().as_secs_f32(),
            triangles / count,
            cpu[0] / n,
            cpu[1] / n,
            busy * 1e3 / n,
            stalls[0] / n,
            stalls[1] / n
        );
        Ok(())
    })
}

/// `name=value` settings; a `/` between them starts another run that keeps
/// what the first one set.
pub fn run(args: &[String]) -> io::Result<()> {
    let mut rig = Rig::new(210 << 20)?;
    let mut world = World::load("edinburgh", &mut rig.heap)?;
    let tour = Tour { state: read("edinburgh/tour.bin")?, light: read("edinburgh/light.bin")? };
    let mut frames = Vec::new();
    for _ in 0..2 {
        frames.push(Frame { arena: Arena::new(&mut rig.heap, 1 << 20)?, tiles: [Tiles::new(&mut rig.heap, 10 << 20)?, Tiles::new(&mut rig.heap, 2 << 20)?] });
    }
    println!("{:.1} s of walk; {:.1} MB used", tour.seconds(), rig.heap.used() as f32 / 1e6);
    let mut groups = args.split(|a| a == "/");
    let base = groups.next().unwrap_or(&[]);
    let mut n = 0;
    play(&mut rig, &mut world, &tour, &mut frames, base, &mut n)?;
    for group in groups {
        play(&mut rig, &mut world, &tour, &mut frames, &[base, group].concat(), &mut n)?;
    }
    Ok(())
}

fn play(rig: &mut Rig, world: &mut World, tour: &Tour, frames: &mut [Frame], args: &[String], shots: &mut usize) -> io::Result<()> {
    let mut o = Options { at: Vec::new(), seconds: 0.0, mirror: true, multisample: true, turned: false, budget: 90_000, mirror_budget: 20_000, exposure: 1.0, ripple: 0.3, gain: 1.0, cull: true, tall: 1.6, shot: true, from: 0.0, counters: false, set: Vec::new() };
    for arg in args {
        let (key, value) = arg.split_once('=').unwrap_or((arg, "1"));
        let n: f32 = value.split(',').next().unwrap().parse().unwrap_or(0.0);
        match key {
            "at" => o.at = value.split(',').filter_map(|v| v.parse().ok()).collect(),
            "seconds" => o.seconds = n,
            "mirror" => o.mirror = n > 0.0,
            "msaa" => o.multisample = n > 0.0,
            "landscape" => o.turned = n > 0.0,
            "budget" => o.budget = n as u32,
            "mirror-budget" => o.mirror_budget = n as u32,
            "exposure" => o.exposure = n,
            "ripple" => o.ripple = n,
            "gain" => o.gain = n,
            "cull" => o.cull = n > 0.0,
            "tall" => o.tall = n,
            "shot" => o.shot = n > 0.0,
            "from" => o.from = n,
            "counters" => o.counters = n > 0.0,
            "debug" => world.debug = n > 0.0,
            name => o.set.push((name.to_string(), n)),
        }
    }
    let map = &rig.heap.map as *const Mapping;
    // The heap outlives this function and nothing replaces its mapping.
    let map = unsafe { &*map };
    for (n, &seconds) in o.at.iter().enumerate() {
        let page = n % 2;
        let target = Target { bus: rig.panel.pages[page].bus, size: rig.panel.size, multisample: o.multisample, tiled: false };
        let mut took = Vec::new();
        let mut built = None;
        for _ in 0..2 {
            took.clear();
            let made = build(map, world, tour, &mut frames[0], target, seconds, &o)?;
            for lists in &made.lists {
                rig.v3d.start_counters();
                took.push((rig.run(*lists)?, rig.v3d.pool_left()));
            }
            built = Some(made);
        }
        let counters = rig.v3d.counters();
        let made = built.unwrap();
        let ([bin, frame], left) = took.last().unwrap();
        println!(
            "{seconds:>5.1} s: {} draws, {} triangles of {}, {} mirrored; select {:.2} ms, lists {:.2} ms ({} KB); mirror {:.2} ms, bin {bin:.2} ms, frame {frame:.2} ms; {} KB of tile lists",
            made.draws,
            made.triangles,
            world.draws[0].potential,
            made.mirrored,
            made.cpu[0],
            made.cpu[1],
            frames[0].arena.used() / 1024,
            if took.len() > 1 { took[0].0[1] } else { 0.0 },
            (frames[0].tiles[0].lists.size as u32 - left) / 1024
        );
        if o.counters {
            let text: Vec<String> = crate::v3d::COUNTERS.iter().zip(counters).map(|((_, name), n)| format!("{name} {:.2}M", n as f32 / 1e6)).collect();
            println!("        {}", text.join(", "));
        }
        rig.panel.flip(page)?;
        rig.panel.wait()?;
        if o.shot {
            let pixels = rig.panel.pixels(page)?;
            *shots += 1;
            write_ppm(&format!("out/ed-{shots}.ppm"), rig.panel.size, rig.panel.pitch, &pixels)?;
        }
    }
    if o.seconds > 0.0 {
        film(rig, world, tour, frames, &o)?;
    }
    Ok(())
}
