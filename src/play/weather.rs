//! Rain, the glow of lamps, and the light map: the ground around the camera
//! from above, with the shade of everybody on it and the light of the cars.
use super::{
    camera::{add, dot, length, ramp, scale, sub, Camera, Vec3},
    cars::Rigid,
    light::{Air, Field},
    paint::{Corner, Paint},
    people::People,
};
use crate::{
    gpu::{self, Arena, Mesh, Pass, Shape},
    mem::Heap,
    texture::{self, Format, Sampler},
};
use std::io;

pub const EDGE: u32 = 384;
/// Metres across the light map.
const SIDE: f32 = 21.0;
/// Clip units to a metre.
const K: f32 = 2.0 / SIDE;
const DROPS: usize = 2560;
/// Metres across the box of rain that moves with the camera.
const BOX: f32 = 18.0;

pub struct Weather {
    pub map: u32,
    center: [f32; 2],
    /// Circles in which the light map has something.
    marks: Vec<([f32; 2], f32, bool)>,
    patches: Vec<Corner>,
    drops: Vec<[f32; 4]>,
    patch: usize,
    rain: usize,
    flare: usize,
}
fn byte(v: f32) -> u8 {
    v.clamp(0.0, 255.0) as u8
}

impl Weather {
    pub fn load(heap: &mut Heap, paint: &mut Paint) -> io::Result<Self> {
        let map = heap.alloc((EDGE * EDGE * 4) as usize, 4096)?;
        paint.env.texture(&paint.bundle, "moving", texture::config(Format::Rgba8888, [EDGE; 2], 1, map.bus, Sampler { wrap: [1, 1], ..Default::default() }));
        let mut seed = 19793u32;
        let mut random = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / 16777216.0
        };
        let drops = (0..DROPS).map(|_| std::array::from_fn(|_| random())).collect();
        let [patch, rain, flare] = ["patch", "rain", "flare"].map(|n| paint.bundle.material(n));
        Ok(Self { map: map.bus, center: [0.0; 2], marks: Vec::new(), patches: Vec::new(), drops, patch, rain, flare })
    }
    fn spot(&self, at: Vec3) -> [f32; 2] {
        [(at[0] - self.center[0]) * K, (self.center[1] - at[1]) * K]
    }
    /// An ellipse that is dark (`shade`) or lit (`light`), `cover` strong.
    fn mark(&mut self, at: Vec3, yaw: f32, [long, wide]: [f32; 2], [shade, light, cover]: [f32; 3]) {
        let (s, c) = yaw.sin_cos();
        let [x, y] = self.spot(at);
        let k = K * long;
        let across = K * wide;
        Corner::quad(&mut self.patches, [x, y, 0.0], [k * c, -k * s, 0.0], [across * s, across * c, 0.0], [byte(shade), byte(light), 0, byte(cover)]);
        self.marks.push(([at[0], at[1]], long.max(wide), light > 0.0));
    }
    /// Prepares the light map for this camera; false when nothing is on it.
    pub fn prepare(&mut self, cam: &Camera, people: &People, cars: &Rigid, beams: bool, paint: &mut Paint) -> bool {
        self.marks.clear();
        self.patches.clear();
        // Whole texels: shade that stands still must not crawl under a camera
        // that moves by less.
        let texel = EDGE as f32 / SIDE;
        self.center = [0, 1].map(|k| ((cam.eye[k] + cam.axes[2][k] * 4.95) * texel).round() / texel);
        paint.set("mapScale", 1.0 / SIDE);
        paint.set_all("mapCentre", &[0, 1].map(|k| (cam.eye[k] - self.center[k]) / SIDE + 0.5));
        for b in &people.bodies {
            let fade = self.fade(b.at);
            if fade == 0.0 {
                continue;
            }
            self.mark(b.at, b.yaw, [0.83, 0.68], [222.0, 0.0, 79.0 * fade]);
            for foot in b.feet {
                self.mark(foot, b.yaw, [0.31, 0.183], [236.0, 0.0, 181.0 * fade * (1.0 - ramp(foot[2], 0.12, 0.48))]);
            }
            if b.umbrella.spread > 0.05 {
                let k = b.umbrella.spread;
                self.mark(b.at, b.yaw, [0.6 + 0.46 * k, 0.6 + 0.48 * k], [185.0, 0.0, 46.0 * fade * k]);
            }
            // The silhouette is longer than the body is wide.
            self.marks.push(([b.at[0], b.at[1]], 4.0, false));
        }
        for (at, yaw) in cars.places() {
            let [x, y] = self.spot(at);
            if x.abs().max(y.abs()) > 2.4 {
                continue;
            }
            let (s, c) = yaw.sin_cos();
            let beside = |ahead: f32, side: f32| [at[0] + c * ahead - s * side, at[1] + s * ahead + c * side, at[2]];
            self.mark(at, yaw, [3.61, 1.68], [245.0, 0.0, 196.0]);
            for side in [-1.0, 1.0] {
                if beams {
                    self.mark(beside(7.2, side * 0.91), yaw, [5.34, 1.87], [0.0, 171.0, 194.0]);
                    self.mark(beside(5.45, side * 0.78), yaw, [3.31, 0.65], [0.0, 206.0, 85.0]);
                }
                for axle in [-1.42, 1.48] {
                    self.mark(beside(axle, side * 0.8), yaw, [0.54, 0.32], [250.0, 0.0, 161.0]);
                }
            }
        }
        let half = SIDE * 0.5;
        self.marks.retain(|([x, y], r, _)| (x - self.center[0]).abs() < half + r && (y - self.center[1]).abs() < half + r);
        !self.marks.is_empty()
    }
    /// Marks weaken towards the edge of the map.
    fn fade(&self, at: Vec3) -> f32 {
        let [x, y] = self.spot(at);
        1.0 - ramp(x.abs().max(y.abs()), 0.74, 1.06)
    }
    /// What of the light map falls into a box: 0 nothing, 1 shade, 2 beams too.
    pub fn touches(&self, center: Vec3, half: Vec3) -> usize {
        let inside = self.marks.iter().filter(|([x, y], r, _)| (x - center[0]).abs() < half[0] + r && (y - center[1]).abs() < half[1] + r);
        inside.map(|(_, _, lit)| 1 + *lit as usize).max().unwrap_or(0)
    }
    pub fn ground(&self, pass: &mut Pass, arena: &mut Arena, paint: &mut Paint, people: &People) -> io::Result<()> {
        pass.config(gpu::ALWAYS | gpu::FRONT | gpu::BACK);
        for b in &people.bodies {
            let dark = self.fade(b.at) * b.light.shade * 0.7;
            if dark > 0.02 {
                people.shade(pass, arena, paint, b, self.spot(b.at), K, dark)?;
            }
        }
        paint.sprites(pass, arena, self.patch, &self.patches)
    }
    /// Rain and glows, over everything else. `seconds` moves the drops.
    #[allow(clippy::too_many_arguments)]
    pub fn sky(&self, pass: &mut Pass, arena: &mut Arena, paint: &mut Paint, cam: &Camera, field: &Field, air: &Air, cars: &Rigid, rain: f32, seconds: f32, beams: bool, detail: f32) -> io::Result<()> {
        paint.slots.clip.put(&mut paint.env, cam.place([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], [0.0; 3]));
        pass.config(gpu::LESS_EQUAL | gpu::EARLY_Z | gpu::FRONT | gpu::BACK);
        if rain > 0.002 {
            self.drops(pass, arena, paint, cam, field, air, rain * detail, seconds)?;
        }
        let mut glows = Vec::new();
        let [x, y, forward] = cam.axes;
        let (x, y) = (scale(x, cam.tan[0]), scale(y, cam.tan[1]));
        let mut glow = |at: Vec3, radius: f32, power: f32, rings: [(f32, [u8; 3], f32); 3]| {
            let d = sub(at, cam.eye);
            let far = dot(d, forward);
            if far < 0.6 || !cam.sees(at, radius * 2.4) {
                return;
            }
            // In front of the lamp's own glass.
            let d = scale(d, 1.0 - 0.34 / length(d).max(0.7));
            for (k, [r, g, b], alpha) in rings {
                Corner::quad(&mut glows, d, scale(x, radius * k), scale(y, radius * k), [r, g, b, byte(alpha * power)]);
            }
        };
        for (at, circuit) in field.lamps() {
            let far = length(sub(at, cam.eye));
            let power = air.lamps[circuit] * (1.0 - ramp(far, 18.0, 42.0));
            if power > 0.01 {
                glow(at, 0.48 + 0.017 * far, power, [(2.4, [255, 156, 74], 34.0), (0.9, [255, 213, 137], 84.0), (0.34, [255, 246, 213], 190.0)]);
            }
        }
        if beams {
            for (at, toward) in cars.lenses() {
                let d = sub(at, cam.eye);
                let far = length(d);
                // Brightest when it points at the eye.
                let power = ramp(-dot(d, toward) / far.max(0.1), 0.12, 0.96) * (1.0 - ramp(far, 40.0, 70.0));
                if power > 0.0 {
                    glow(at, 0.13 + 0.011 * far, power, [(3.1, [176, 206, 255], 46.0), (1.15, [214, 230, 255], 128.0), (0.5, [255, 255, 255], 235.0)]);
                }
            }
        }
        if glows.is_empty() { Ok(()) } else { paint.sprites(pass, arena, self.flare, &glows) }
    }
    #[allow(clippy::too_many_arguments)]
    fn drops(&self, pass: &mut Pass, arena: &mut Arena, paint: &mut Paint, cam: &Camera, field: &Field, air: &Air, rain: f32, t: f32) -> io::Result<()> {
        let wind = (t * 0.37).sin() * 0.16;
        let tail = [-0.013 + wind * 0.009, 0.004, 0.104];
        let move_by = [(t * 0.91 - cam.eye[0]) / BOX, (-t * 0.284 - cam.eye[1]) / BOX].map(|v| v - v.floor());
        let forward = cam.axes[2];
        let mut bytes: Vec<u8> = Vec::with_capacity(DROPS * 32);
        for &[x, y, z, r] in &self.drops[..(DROPS as f32 * rain.min(1.0)) as usize] {
            let [dx, dy] = [((x + move_by[0]).fract() - 0.5) * BOX, ((y + move_by[1]).fract() - 0.5) * BOX];
            let along = dx * forward[0] + dy * forward[1];
            if !(-1.0..=10.0).contains(&along) {
                continue;
            }
            let (floor, open) = field.ground(cam.eye[0] + dx, cam.eye[1] + dy);
            if open < 0.36 {
                continue;
            }
            let fall = t * (1.13 + 0.22 * r) + 1.0 - z;
            let at = [dx, dy, floor + (1.0 - fall.fract()) * 6.7 - cam.eye[2]];
            let far = dot(at, forward);
            if far < 0.45 || !cam.sees(add(cam.eye, at), 0.1) {
                continue;
            }
            let strength = ramp(far, 0.48, 1.46) * (1.0 - ramp(far, 6.0, 10.0)) * open * (0.58 + 0.42 * r);
            let end = add(at, scale(tail, 0.56 + r * 0.59));
            for p in [at, end] {
                bytes.extend(p.iter().flat_map(|v| v.to_le_bytes()));
                bytes.extend([255, 255, 255, byte(255.0 * strength)]);
            }
        }
        if bytes.is_empty() {
            return Ok(());
        }
        // On the screen: a share of what the sky and the lamps send.
        let [r, g, b] = add(scale(air.sky, 0.22), scale(air.lamp(), 0.1 * air.lamps[1]));
        paint.set_all("rainColour", &[r, g, b].map(|v| v.sqrt().min(0.42)));
        pass.line_width(1.6);
        let count = bytes.len() as u32 / 16;
        let mesh = Mesh { vertices: arena.write(&bytes, 16)?, stride: 16, count, last: count - 1, shape: Shape::Lines, ..Default::default() };
        paint.draw(pass, arena, self.rain, &mesh)
    }
}
