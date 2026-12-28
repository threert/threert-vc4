//! The programs of `materials.ts` and `models.ts`, and the values they read.
use super::{
    camera::{dot, length, scale, sub, Camera, Vec3},
    light::{Air, Lit},
};
use crate::{
    bundle::{Bundle, Material},
    gpu::{Arena, Env, Mesh, Pass, Target},
    mem::Heap,
    texture::{Sampler, Texture},
};
use std::io;

/// Where the components of a named value are.
#[derive(Clone, Copy)]
pub struct Slot<const N: usize>([Option<usize>; N]);
impl<const N: usize> Slot<N> {
    pub fn new(bundle: &Bundle, name: &str) -> Self {
        let part = |n: usize| match N {
            1 => name.to_string(),
            9 => format!("{name}.{}{}", n / 3, n % 3),
            16 => format!("{name}.{}{}", n / 4, n % 4),
            _ => format!("{name}.{}", ["x", "y", "z", "w"][n]),
        };
        Self(std::array::from_fn(|n| bundle.name(&part(n))))
    }
    pub fn put(&self, env: &mut Env, value: [f32; N]) {
        for (slot, v) in self.0.iter().zip(value) {
            if let Some(n) = slot {
                env.values[*n] = v.to_bits();
            }
        }
    }
}
macro_rules! slots {
    ($($field:ident: $name:literal * $n:literal),* $(,)?) => {
        /// The values written for single draws, found once.
        pub struct Slots { $(pub $field: Slot<$n>),* }
        impl Slots {
            fn new(bundle: &Bundle) -> Self {
                Self { $($field: Slot::new(bundle, $name)),* }
            }
        }
    };
}
slots! {
    unit: "unit" * 1, offset: "offset" * 3, clip: "clip" * 16, basin: "basinOrigin" * 2,
    key_at: "keyAt" * 4, key: "keyLight" * 3, sky: "skyLight" * 3, ground: "groundLight" * 3, eye: "eyeAt" * 3, air: "air" * 3,
    head: "headTurn" * 1, frame: "frame" * 9, roll: "roll" * 2, steer: "steer" * 2,
    beams: "beams" * 1, brakes: "brakes" * 1, glowing: "glowing" * 1, keep: "keep" * 1, key_from: "keyFrom" * 3,
    horizon: "horizonGlow" * 3, zenith: "zenithGlow" * 3, stone: "stoneGlow" * 3, spread: "spread" * 1, cloth: "clothColour" * 3,
    shade: "shade" * 1, turn_x: "turnX" * 2, turn_y: "turnY" * 2, lean: "lean" * 2, spot: "spot" * 2,
}

pub struct Paint {
    pub bundle: Bundle,
    pub env: Env,
    pub slots: Slots,
    weights: [Option<usize>; 4],
    /// Slots of the traveller's and the crowd's cloth, and of the statistics.
    cloth: Option<usize>,
    panel: Option<usize>,
    /// What draws in place of each material into a picture with one sample to a
    /// pixel: a program that blends reads as many as there are.
    one: Vec<usize>,
    single: bool,
    /// Indices of a run of quads: 0 1 2, 2 1 3 and so on.
    quads: u32,
}
/// Quads that one draw can have.
pub const QUADS: usize = 2048;

impl Paint {
    /// Pictures and numbers for `materials.qpu`. Texels come from the nearest level
    /// alone: of two levels, a street's frame waits 5 ms longer for memory.
    pub fn load(dir: &str, heap: &mut Heap) -> io::Result<Self> {
        let bundle = Bundle::load(&std::fs::read(format!("{dir}/materials.qpu"))?, heap)?;
        let mut env = Env::new(&bundle);
        for name in bundle.names.clone() {
            let Ok(bytes) = std::fs::read(format!("{dir}/{name}.tex")) else { continue };
            let texture = Texture::from_file(&bytes).ok_or_else(|| io::Error::other(format!("{name}.tex")))?;
            let bus = heap.upload(&texture.data, 4096)?.bus;
            let wrap = match name.as_str() {
                "clouds" => [0, 1],
                "basin" | "bed" | "dome" | "metal" => [1, 1],
                _ => [0, 0],
            };
            env.texture(&bundle, &name, texture.config(bus, Sampler { wrap, bilinear: true, ..Default::default() }));
        }
        let quads: Vec<u8> = (0..QUADS as u16).flat_map(|n| [0, 1, 2, 2, 1, 3].map(|k| n * 4 + k)).flat_map(u16::to_le_bytes).collect();
        let quads = heap.upload(&quads, 16)?.bus;
        let named = |name: String| bundle.materials.iter().position(|m| m.name == name);
        let one = bundle.materials.iter().enumerate().map(|(n, m)| named(format!("{}.one", m.name)).unwrap_or(n)).collect();
        let weights = std::array::from_fn(|n| bundle.name(&format!("weight.{n}")));
        Ok(Self { slots: Slots::new(&bundle), weights, cloth: bundle.name("cloth"), panel: bundle.name("panel"), one, single: false, env, quads, bundle })
    }
    /// Loads one more texture that only a draw's own configuration names.
    pub fn picture(&mut self, dir: &str, name: &str, heap: &mut Heap) -> io::Result<[u32; 3]> {
        let bytes = std::fs::read(format!("{dir}/{name}.tex"))?;
        let texture = Texture::from_file(&bytes).ok_or_else(|| io::Error::other(format!("{name}.tex")))?;
        let bus = heap.upload(&texture.data, 4096)?.bus;
        Ok(texture.config(bus, Sampler { wrap: [1, 1], bilinear: true, ..Default::default() }))
    }
    pub fn set(&mut self, name: &str, value: f32) {
        self.env.set(&self.bundle, name, value);
    }
    pub fn set_all(&mut self, name: &str, value: &[f32]) {
        for (c, v) in ["x", "y", "z", "w"].iter().zip(value) {
            self.env.set(&self.bundle, &format!("{name}.{c}"), *v);
        }
    }
    /// What the programs know of the picture they draw into.
    pub fn target(&mut self, target: &Target) {
        self.single = !target.multisample;
        self.set("depthA", 0.5 + 0.5 * Camera::DEPTH[0]);
        self.set("depthB", 0.5 * Camera::DEPTH[1]);
        self.set("screen.invX", 1.0 / target.size[0] as f32);
        self.set("screen.invY", 1.0 / target.size[1] as f32);
    }
    /// The light on a model whose own axes are `axes`, `size` large, at `at`.
    /// Its programs work in that frame, with the haze up to it already in.
    pub fn lit(&mut self, lit: &Lit, air: &Air, cam: &Camera, at: Vec3, axes: [Vec3; 3], size: f32) {
        let own = |v: Vec3| axes.map(|a| dot(a, v));
        let eye = sub(cam.eye, at);
        let clear = air.clear(length(eye));
        let (s, env) = (&self.slots, &mut self.env);
        let [x, y, z, local] = lit.source;
        let [x, y, z] = own([x, y, z]);
        let per = if local > 0.0 { 1.0 / size } else { 1.0 };
        s.key_at.put(env, [x * per, y * per, z * per, local]);
        s.key.put(env, scale(lit.key, clear));
        s.sky.put(env, scale(lit.sky, clear));
        s.ground.put(env, scale(lit.ground, clear));
        s.eye.put(env, scale(own(eye), 1.0 / size));
        s.air.put(env, scale(air.haze, 1.0 - clear));
    }
    /// The weights of a pose's keys, which are in steps of 1/8192 m.
    pub fn pose(&mut self, weights: [f32; 4]) {
        for (slot, w) in self.weights.iter().zip(weights) {
            if let Some(n) = slot {
                self.env.values[*n] = (w / 8192.0).to_bits();
            }
        }
    }
    pub fn wear(&mut self, cloth: [u32; 3]) {
        if let Some(n) = self.cloth {
            self.env.textures[n] = cloth;
        }
    }
    pub fn show(&mut self, panel: [u32; 3]) {
        if let Some(n) = self.panel {
            self.env.textures[n] = panel;
        }
    }
    /// The program of this name for the picture's samples.
    pub fn material(&self, name: &str) -> &Material {
        let n = self.bundle.material(name);
        &self.bundle.materials[if self.single { self.one[n] } else { n }]
    }
    pub fn draw(&mut self, pass: &mut Pass, arena: &mut Arena, material: usize, mesh: &Mesh) -> io::Result<()> {
        let material = if self.single { self.one[material] } else { material };
        pass.draw(arena, &self.bundle.materials[material], &self.env, mesh)
    }
    /// Sprites, four corners each.
    pub fn sprites(&mut self, pass: &mut Pass, arena: &mut Arena, material: usize, corners: &[Corner]) -> io::Result<()> {
        for part in corners.chunks(QUADS * 4) {
            let bytes: Vec<u8> = part.iter().flat_map(Corner::bytes).collect();
            let mesh = Mesh { vertices: arena.write(&bytes, 16)?, stride: 20, indices: self.quads, count: part.len() as u32 / 4 * 6, last: part.len() as u32 - 1, ..Default::default() };
            self.draw(pass, arena, material, &mesh)?;
        }
        Ok(())
    }
}

/// A corner of a sprite: `sprites` in models.ts.
#[derive(Clone, Copy)]
pub struct Corner {
    pub at: Vec3,
    pub corner: [f32; 2],
    pub tint: [u8; 4],
}
impl Corner {
    fn bytes(&self) -> [u8; 20] {
        let mut out = [0; 20];
        for (n, v) in self.at.iter().enumerate() {
            out[n * 4..n * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        for (n, v) in self.corner.iter().enumerate() {
            out[12 + n * 2..14 + n * 2].copy_from_slice(&((v * 32767.0) as i16).to_le_bytes());
        }
        out[16..].copy_from_slice(&self.tint);
        out
    }
    /// A quad around `at` with these half sides.
    pub fn quad(out: &mut Vec<Corner>, at: Vec3, a: Vec3, b: Vec3, tint: [u8; 4]) {
        for corner in [[-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0], [1.0, 1.0]] {
            out.push(Corner { at: std::array::from_fn(|k| at[k] + a[k] * corner[0] + b[k] * corner[1]), corner, tint });
        }
    }
}
