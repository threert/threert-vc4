//! What a three.js scene asks for in one frame: geometry, textures and draws,
//! as ThreeRT's `ConsoleRenderer` (`console/js/renderer.ts`) hands them over.
//! Nothing here touches the GPU, so a build machine runs the same code to learn
//! which programs and textures a scene needs.
use crate::texture::{self, Format, Texture};
use std::collections::BTreeSet;

pub const DOUBLE_SIDED: u32 = 1;
pub const BACK_SIDE: u32 = 1 << 1;
pub const TRANSPARENT: u32 = 1 << 2;
pub const ADDITIVE: u32 = 1 << 3;
pub const WIREFRAME: u32 = 1 << 4;
pub const DEPTH_WRITE: u32 = 1 << 5;
pub const DEPTH_TEST: u32 = 1 << 6;
pub const REFLECTABLE: u32 = 1 << 7;
pub const UNLIT: u32 = 1 << 8;
pub const NORMAL_VIS: u32 = 1 << 9;
pub const EARTH: u32 = 1 << 11;
pub const ATMO: u32 = 1 << 12;
/// The strip of lines ends where it starts.
pub const LOOP: u32 = 1 << 13;
/// Its vertices move where only the program knows.
pub const UNCULLED: u32 = 1 << 14;
pub const CASTS: u32 = 1 << 15;
pub const RECEIVES: u32 = 1 << 16;

/// What a program does, and the digest of an app's nodes in it or 0; its name
/// says the same in words, for `materials.ts`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct Program(pub u32, pub u32);
impl Program {
    const KINDS: [&'static str; 12] = ["lit", "unlit", "normal", "earth", "atmo", "sky", "points", "lines", "extract", "blur", "glow", "shadow"];
    pub const LIT: u32 = 0;
    pub const UNLIT: u32 = 1;
    pub const NORMAL: u32 = 2;
    pub const EARTH: u32 = 3;
    pub const ATMO: u32 = 4;
    pub const SKY: u32 = 5;
    pub const POINTS: u32 = 6;
    pub const LINES: u32 = 7;
    pub const EXTRACT: u32 = 8;
    pub const BLUR: u32 = 9;
    pub const GLOW: u32 = 10;
    pub const SHADOW: u32 = 11;
    const WORDS: [&'static str; 16] = ["map", "mrao", "emap", "nmap", "vcol", "fog", "sun", "floor", "emit", "p1", "p2", "alpha", "add", "both", "shade", "wire"];
    pub const MAP: u32 = 1 << 4;
    pub const MRAO: u32 = 1 << 5;
    pub const EMAP: u32 = 1 << 6;
    pub const NMAP: u32 = 1 << 7;
    pub const VCOL: u32 = 1 << 8;
    pub const FOG: u32 = 1 << 9;
    pub const SUN: u32 = 1 << 10;
    /// Reads the mirror image.
    pub const FLOOR: u32 = 1 << 11;
    pub const EMIT: u32 = 1 << 12;
    /// Point lights: one and two of them, so both bits are three.
    pub const P1: u32 = 1 << 13;
    pub const ALPHA: u32 = 1 << 15;
    pub const ADD: u32 = 1 << 16;
    /// The normal of the back is the other way round.
    pub const BOTH: u32 = 1 << 17;
    /// Reads the sun's shadow map.
    pub const SHADE: u32 = 1 << 18;
    /// Triangles as lines.
    pub const WIRE: u32 = 1 << 19;
    pub fn name(self) -> String {
        let mut name = Self::KINDS[(self.0 & 15) as usize].to_string();
        for (n, word) in Self::WORDS.iter().enumerate() {
            if self.0 >> (n + 4) & 1 == 1 {
                name += " ";
                name += word;
            }
        }
        if self.1 != 0 {
            name += &format!(" node:{:08x}", self.1);
        }
        name
    }
}

/// What a texture is read as; it decides how it is stored.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub enum Usage {
    Colour,
    /// Occlusion, roughness, metalness.
    Surface,
    /// Tangent-space normals, stored as slopes x / z and y / z.
    Normal,
    Environment,
}
impl Usage {
    pub const ALL: [Usage; 4] = [Usage::Colour, Usage::Surface, Usage::Normal, Usage::Environment];
    pub fn name(self) -> &'static str {
        ["colour", "surface", "normal", "environment"][self as usize]
    }
}

/// Slopes up to this fit a normal map's texel.
pub const SLOPE: f32 = 2.0;

pub struct Image {
    pub hash: u64,
    pub size: [usize; 2],
    pub repeat: bool,
    pub linear: bool,
    /// As it came: rgb or rgba bytes. Dropped when a cooked file has it.
    pub bytes: Vec<u8>,
}
impl Image {
    /// Where a build leaves the texture made of the bytes with this hash.
    pub fn file(dir: &str, hash: u64, usage: Usage) -> String {
        format!("{dir}/{hash:016x}.{}.tex", usage.name())
    }
    fn rgba(&self) -> Vec<u8> {
        if self.bytes.len() == self.size[0] * self.size[1] * 4 {
            return self.bytes.clone();
        }
        self.bytes.chunks_exact(3).flat_map(|p| [p[0], p[1], p[2], 255]).collect()
    }
    /// The texture the hardware reads. `best` takes the time for ETC1.
    pub fn cook(&self, usage: Usage, best: bool) -> Texture {
        let (mut size, mut rgba) = (self.size, self.rgba());
        // three's rows start at the bottom with `flipY`; data textures' do not.
        let pot = size.map(|n| n.next_power_of_two().min(2048));
        if pot != size {
            rgba = resize(size, &rgba, pot);
            size = pot;
        }
        if usage == Usage::Normal {
            for p in rgba.chunks_exact_mut(4) {
                let n = [p[0], p[1], p[2]].map(|v| v as f32 / 127.5 - 1.0);
                let slope = [n[0], n[1]].map(|v| ((v / n[2].max(0.05) / SLOPE * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8);
                p.copy_from_slice(&[slope[0], slope[1], 0, 255]);
            }
        }
        let grey = rgba.chunks_exact(4).all(|p| p[0] == p[1] && p[1] == p[2]);
        let clear = rgba.chunks_exact(4).any(|p| p[3] < 255);
        let format = match usage {
            Usage::Normal => Format::LuminanceAlpha,
            _ if grey && clear => Format::LuminanceAlpha,
            _ if grey => Format::Luminance,
            _ if clear => Format::Rgba8888,
            Usage::Environment => Format::Rgba8888,
            // Small maps are seen from near, where blocks show.
            Usage::Colour if best && size[0] * size[1] > 512 * 512 => Format::Etc1,
            _ => Format::Rgb565,
        };
        let size = size.map(|n| n as u32);
        let levels = texture::mipmaps(size, &rgba);
        let packed: Vec<Vec<u8>> = levels
            .iter()
            .enumerate()
            .map(|(n, level)| {
                let size = size.map(|s| (s as usize >> n).max(1));
                if format == Format::LuminanceAlpha && usage != Usage::Normal {
                    return level.chunks_exact(4).flat_map(|p| [p[0], p[3]]).collect();
                }
                texture::encode(format, size, level)
            })
            .collect();
        Texture::new(format, size, &packed)
    }
}
fn resize(from: [usize; 2], rgba: &[u8], to: [usize; 2]) -> Vec<u8> {
    let mut out = Vec::with_capacity(to[0] * to[1] * 4);
    for y in 0..to[1] {
        for x in 0..to[0] {
            let at = [x, y].map(|n| n as f32 + 0.5);
            let p: [f32; 2] = std::array::from_fn(|k| (at[k] * from[k] as f32 / to[k] as f32 - 0.5).max(0.0));
            let (i, f) = (p.map(|v| v as usize), p.map(f32::fract));
            for c in 0..4 {
                let get = |dx: usize, dy: usize| rgba[((i[1] + dy).min(from[1] - 1) * from[0] + (i[0] + dx).min(from[0] - 1)) * 4 + c] as f32;
                let row = |dy: usize| get(0, dy) * (1.0 - f[0]) + get(1, dy) * f[0];
                out.push((row(0) * (1.0 - f[1]) + row(1) * f[1]).round() as u8);
            }
        }
    }
    out
}
/// A name for some bytes that is the same on every run.
pub fn hash(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ bytes.len() as u64;
    let mut chunks = bytes.chunks_exact(8);
    let mut mix = |v: u64| {
        h = (h ^ v).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        h ^= h >> 32;
    };
    for chunk in &mut chunks {
        mix(u64::from_le_bytes(chunk.try_into().unwrap()));
    }
    chunks.remainder().iter().for_each(|&b| mix(b as u64));
    h
}

/// 32-bit words of a vertex. 0..3 position, 3 normal x y, 4 normal z, 5 texture
/// coordinates, 6 tangent and its hand, 7 colour: `layout` in `materials.ts`.
pub const WORDS: usize = 8;
#[derive(Default)]
pub struct Geometry {
    pub words: Vec<u32>,
    pub indices: Vec<u16>,
    /// Further parts of a geometry with more vertices than an index reaches.
    pub parts: Vec<(Vec<u32>, Vec<u16>)>,
    pub center: [f32; 3],
    pub radius: f32,
    /// Texture coordinates are the stored ones times the first two plus the
    /// others.
    pub uv: [f32; 4],
    pub coloured: bool,
    /// Written anew in most frames.
    pub dynamic: bool,
    pub version: u32,
    pub skin: Option<Box<Skin>>,
}
pub fn halves(a: f32, b: f32) -> u32 {
    let q = |v: f32| (v.clamp(-1.0, 1.0) * 32767.0).round() as i32 as u16 as u32;
    q(a) | q(b) << 16
}
pub fn bytes(v: [f32; 4]) -> u32 {
    u32::from_le_bytes(v.map(|c| (c.clamp(0.0, 1.0) * 255.0 + 0.5) as u8))
}
impl Geometry {
    /// From three's attributes in 16 floats per vertex: position, normal, uv,
    /// colour, tangent.
    pub fn pack(&mut self, vertices: &[f32], indices: &[u32]) {
        self.version += 1;
        let mut low = [f32::MAX; 5];
        let mut high = [f32::MIN; 5];
        for v in vertices.chunks_exact(16) {
            for (k, at) in [0, 1, 2, 6, 7].into_iter().enumerate() {
                low[k] = low[k].min(v[at]);
                high[k] = high[k].max(v[at]);
            }
        }
        self.center = std::array::from_fn(|k| (low[k] + high[k]) * 0.5);
        self.radius = vertices.chunks_exact(16).map(|v| (0..3).map(|k| (v[k] - self.center[k]).powi(2)).sum::<f32>()).fold(0.0, f32::max).sqrt();
        let half: [f32; 2] = std::array::from_fn(|k| ((high[3 + k] - low[3 + k]) * 0.5).max(1e-9));
        let mid: [f32; 2] = std::array::from_fn(|k| (high[3 + k] + low[3 + k]) * 0.5);
        self.uv = [half[0] / 32767.0, half[1] / 32767.0, mid[0], mid[1]];
        self.coloured = false;
        self.words.clear();
        for v in vertices.chunks_exact(16) {
            let colour = bytes([v[8], v[9], v[10], v[11]]);
            self.coloured |= colour != u32::MAX;
            self.words.extend([v[0].to_bits(), v[1].to_bits(), v[2].to_bits(), halves(v[3], v[4]), halves(v[5], 0.0)]);
            self.words.extend([halves((v[6] - mid[0]) / half[0], (v[7] - mid[1]) / half[1]), bytes([v[12], v[13], v[14], v[15]].map(|c| c * 0.5 + 0.5)), colour]);
        }
        self.parts.clear();
        let count = vertices.len() / 16;
        if count <= 65535 {
            self.indices = indices.iter().map(|&i| i as u16).collect();
            return;
        }
        let all: Vec<u32> = if indices.is_empty() { (0..count as u32).collect() } else { indices.to_vec() };
        let words = std::mem::take(&mut self.words);
        let mut place = vec![(0u32, 0u16); count];
        let mut part = 0;
        for triangle in all.chunks_exact(3) {
            if part == 0 || self.parts.last().unwrap().0.len() / WORDS + 3 > 65535 {
                part += 1;
                self.parts.push(Default::default());
            }
            let (vertices, indices) = self.parts.last_mut().unwrap();
            for &i in triangle {
                let i = i as usize;
                if place[i].0 != part {
                    place[i] = (part, (vertices.len() / WORDS) as u16);
                    vertices.extend(&words[i * WORDS..(i + 1) * WORDS]);
                }
                indices.push(place[i].1);
            }
        }
        (self.words, self.indices) = self.parts.remove(0);
    }
}

/// Vertices at rest, and what each of them follows.
pub struct Skin {
    /// Position, normal, tangent.
    rest: Vec<[f32; 9]>,
    joints: Vec<[u16; 4]>,
    weights: Vec<[f32; 4]>,
}
impl Geometry {
    pub fn skin(&mut self, joints: &[u16], weights: &[f32]) {
        if !self.parts.is_empty() {
            return println!("a skinned mesh of more than 65535 vertices stays at rest");
        }
        let half = |w: u32, high: bool| (if high { w >> 16 } else { w } as u16 as i16) as f32 / 32767.0;
        let rest = self.words.chunks_exact(WORDS).map(|w| {
            let tangent = w[6].to_le_bytes().map(|b| b as f32 / 127.5 - 1.0);
            [f32::from_bits(w[0]), f32::from_bits(w[1]), f32::from_bits(w[2]), half(w[3], false), half(w[3], true), half(w[4], false), tangent[0], tangent[1], tangent[2]]
        });
        let skin = Skin { rest: rest.collect(), joints: joints.as_chunks().0.to_vec(), weights: weights.as_chunks().0.to_vec() };
        self.dynamic = true;
        self.skin = Some(Box::new(skin));
    }
    /// Moves the skin with its bones, on all cores. Matrices lie by columns.
    pub fn pose(&mut self, bones: &[f32], bind: &[f32; 16], unbind: &[f32; 16]) {
        type Rows = [[f32; 4]; 3];
        let Some(skin) = &self.skin else { return };
        let mul = |a: &[f32], b: &[f32]| -> [f32; 16] { std::array::from_fn(|n| (0..4).map(|k| a[k * 4 + n % 4] * b[n / 4 * 4 + k]).sum()) };
        let bones: Vec<Rows> = bones.chunks_exact(16).map(|bone| {
            let m = mul(unbind, &mul(bone, bind));
            std::array::from_fn(|r| std::array::from_fn(|c| m[c * 4 + r]))
        }).collect();
        let still: Rows = std::array::from_fn(|r| std::array::from_fn(|c| (r == c) as u32 as f32));
        let (count, bones) = (skin.rest.len(), &bones);
        let share = count.div_ceil(4).max(64);
        std::thread::scope(|s| {
            for (n, words) in self.words.chunks_mut(share * WORDS).enumerate() {
                let from = n * share..(n * share + share).min(count);
                let (rest, joints, weights) = (&skin.rest[from.clone()], &skin.joints[from.clone()], &skin.weights[from]);
                s.spawn(move || {
                    for (((out, p), joints), weights) in words.chunks_exact_mut(WORDS).zip(rest).zip(joints).zip(weights) {
                        let mut m: Rows = [[0.0; 4]; 3];
                        for (&joint, &weight) in joints.iter().zip(weights) {
                            let bone = bones.get(joint as usize).unwrap_or(&still);
                            for (sum, v) in m.as_flattened_mut().iter_mut().zip(bone.as_flattened()) {
                                *sum += v * weight;
                            }
                        }
                        let turn = |at: usize| -> [f32; 3] { std::array::from_fn(|r| m[r][0] * p[at] + m[r][1] * p[at + 1] + m[r][2] * p[at + 2]) };
                        let unit = |v: [f32; 3]| { let size = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-9); v.map(|c| c / size) };
                        let (place, normal, tangent) = (turn(0), unit(turn(3)), unit(turn(6)));
                        for r in 0..3 {
                            out[r] = (place[r] + m[r][3]).to_bits();
                        }
                        (out[3], out[4]) = (halves(normal[0], normal[1]), halves(normal[2], 0.0));
                        out[6] = out[6] & 0xff00_0000 | bytes([tangent[0], tangent[1], tangent[2], -1.0].map(|c| c * 0.5 + 0.5)) & 0x00ff_ffff;
                    }
                });
            }
        });
        self.version += 1;
    }
}

#[derive(Clone, Default)]
pub struct Draw {
    pub geometry: usize,
    /// Colour, surface, emissive and normal maps; 0 is none.
    pub maps: [usize; 4],
    pub model: [f32; 16],
    pub colour: [f32; 4],
    pub emissive: [f32; 3],
    pub roughness: f32,
    pub metalness: f32,
    pub environment: f32,
    pub uv: [f32; 4],
    pub flags: u32,
    /// 0 triangles, 1 points, 2 lines, 3 a strip of lines.
    pub shape: u32,
    /// Pixels across, and those times the distance where size follows it.
    pub point: [f32; 2],
    /// Where its instances are in `Frame::instances`, and how many; 0 is none.
    pub instances: [usize; 2],
    pub nodes: Nodes,
}
/// What the nodes of an app's material read in one draw.
#[derive(Clone, Copy, Default)]
pub struct Nodes {
    /// 0 is a material without nodes of its own.
    pub digest: u32,
    /// Where its numbers are in `Frame::values`, and how many.
    pub values: [usize; 2],
    /// Textures, and whether each holds normals.
    pub maps: [(usize, bool); 8],
}
impl Nodes {
    pub fn textures(&self) -> impl Iterator<Item = (usize, usize, Usage)> + '_ {
        self.maps.iter().enumerate().filter(|(_, m)| m.0 != 0).map(|(n, m)| (n, m.0, if m.1 { Usage::Normal } else { Usage::Colour }))
    }
}
impl Draw {
    /// From `extractMaterialParams`: colour, opacity, emissive, roughness,
    /// metalness, environment, repeat, offset.
    pub fn material(&mut self, p: &[f32]) {
        let mut at = p.iter().copied().chain(std::iter::repeat(0.0));
        let mut next = || at.next().unwrap();
        self.colour = [next(), next(), next(), next()];
        self.emissive = [next(), next(), next()];
        [self.roughness, self.metalness, self.environment] = [next(), next(), next()];
        self.uv = [next(), next(), next(), next()];
    }
}

#[derive(Clone, Default, PartialEq)]
pub struct Sky {
    pub on: bool,
    /// Zenith, horizon, ground, sun direction, sun colour.
    pub values: [f32; 15],
}
#[derive(Clone, Default)]
pub struct Mirror {
    pub on: bool,
    pub height: f32,
    pub share: f32,
    pub floor: Draw,
}
#[derive(Clone, Default)]
pub struct Frame {
    pub clear: [f32; 4],
    /// `setCamera`: view-projection by columns, eye, right, up, forward, tangent
    /// of half the field of view, aspect, exposure.
    pub camera: Vec<f32>,
    pub lights: Vec<f32>,
    pub fog: [f32; 4],
    pub environment: usize,
    pub sky: Sky,
    pub glow: Option<[f32; 2]>,
    pub mirror: Mirror,
    pub draws: Vec<Draw>,
    pub instances: Vec<([f32; 16], [f32; 3])>,
    /// Numbers that nodes read.
    pub values: Vec<f32>,
    /// Nodes of the next draw.
    pub next: Nodes,
    /// The sun's shadow camera by columns, and the width of its view.
    pub shadow: Option<[f32; 17]>,
}
impl Frame {
    /// Point light `n`: position, falloff, colour.
    pub fn point(&self, n: usize) -> &[f32] {
        &self.lights[6 + n * 8..14 + n * 8]
    }
}

#[derive(Default)]
pub struct Scene {
    pub geometries: Vec<Option<Geometry>>,
    pub images: Vec<Option<Image>>,
    pub frame: Frame,
    /// Frames ended so far.
    pub count: usize,
}
impl Scene {
    pub fn new() -> Self {
        // Numbers start at 1: 0 is nothing.
        Self { geometries: vec![None], images: vec![None], ..Default::default() }
    }
    pub fn geometry(&mut self, g: Geometry) -> usize {
        self.geometries.push(Some(g));
        self.geometries.len() - 1
    }
    pub fn program(&self, d: &Draw) -> Program {
        let f = &self.frame;
        let coloured = self.geometries.get(d.geometry).and_then(|g| g.as_ref()).is_some_and(|g| g.coloured);
        let mut bits = if d.shape == 1 {
            Program::POINTS
        } else if d.shape >= 2 {
            Program::LINES
        } else if d.flags & EARTH != 0 {
            Program::EARTH
        } else if d.flags & ATMO != 0 {
            Program::ATMO
        } else if d.flags & NORMAL_VIS != 0 {
            Program::NORMAL
        } else if d.flags & UNLIT != 0 {
            Program::UNLIT
        } else {
            Program::LIT
        };
        let kind = bits;
        let mut set = |on: bool, bit: u32| bits |= if on { bit } else { 0 };
        if kind != Program::EARTH && kind != Program::ATMO {
            set(coloured, Program::VCOL);
            set(f.fog[3] > 0.0, Program::FOG);
            set(d.maps[0] != 0, Program::MAP);
        }
        if kind == Program::LIT || kind == Program::NORMAL {
            set(d.maps[3] != 0, Program::NMAP);
        }
        if kind == Program::LIT {
            set(d.maps[1] != 0, Program::MRAO);
            let emits = d.emissive.iter().any(|&c| c > 0.0);
            set(emits, Program::EMIT);
            set(emits && d.maps[2] != 0, Program::EMAP);
            set(f.lights[3..6].iter().any(|&c| c > 0.0), Program::SUN);
            set(d.flags & DOUBLE_SIDED != 0 && d.shape == 0, Program::BOTH);
            let points = (0..3).filter(|&n| f.point(n)[4..7].iter().any(|&c| c > 0.0)).count() as u32;
            bits |= points * Program::P1;
        }
        if d.shape == 0 && d.flags & WIREFRAME != 0 {
            bits |= Program::WIRE;
        }
        if bits & Program::SUN != 0 && f.shadow.is_some() && d.flags & RECEIVES != 0 {
            bits |= Program::SHADE;
        }
        if d.flags & ADDITIVE != 0 {
            bits |= Program::ADD;
        } else if d.flags & TRANSPARENT != 0 {
            bits |= Program::ALPHA;
        }
        Program(bits, d.nodes.digest)
    }
    /// The program that puts a draw into the shadow map.
    pub fn caster(&self, d: &Draw) -> Program {
        Program(Program::SHADOW, d.nodes.digest)
    }
    /// What the sun's shadow map shows.
    pub fn casters(&self) -> impl Iterator<Item = &Draw> {
        let on = self.frame.shadow.is_some();
        self.frame.draws.iter().filter(move |d| on && d.shape == 0 && d.flags & CASTS != 0 && d.flags & (WIREFRAME | ADDITIVE) == 0)
    }
    pub fn floor(&self) -> Program {
        let mut p = self.program(&self.frame.mirror.floor);
        p.0 |= Program::FLOOR;
        p
    }
    /// The draws of the mirror image or of the view.
    pub fn draws(&self, mirrored: bool) -> impl Iterator<Item = &Draw> {
        self.frame.draws.iter().filter(move |d| !mirrored || d.flags & REFLECTABLE != 0)
    }
    /// Everything this frame needs that is made ahead of time.
    pub fn needs(&self, programs: &mut BTreeSet<Program>, textures: &mut BTreeSet<(usize, Usage)>) {
        let f = &self.frame;
        if f.sky.on {
            programs.insert(Program(Program::SKY, 0));
        }
        if f.glow.is_some() {
            programs.extend([Program::EXTRACT, Program::BLUR, Program::GLOW].map(|p| Program(p, 0)));
        }
        programs.extend(self.casters().map(|d| self.caster(d)));
        let mut read = |d: &Draw| {
            for (n, usage) in [Usage::Colour, Usage::Surface, Usage::Colour, Usage::Normal].into_iter().enumerate() {
                if d.maps[n] != 0 {
                    textures.insert((d.maps[n], usage));
                }
            }
            textures.extend(d.nodes.textures().map(|(_, id, usage)| (id, usage)));
        };
        for d in &f.draws {
            programs.insert(self.program(d));
            read(d);
        }
        if f.mirror.on {
            programs.insert(self.floor());
            read(&f.mirror.floor);
        }
        if f.environment != 0 {
            textures.insert((f.environment, Usage::Environment));
        }
    }
}
