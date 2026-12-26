//! The traveller and the crowd: key poses of EdinburghRT's Vita cook, blended by
//! the vertex programs.
use super::{
    camera::{ramp, scale, sub, Camera, Vec3},
    cars::{Fold, Rigid},
    data::Reader,
    game::{State, PEOPLE},
    light::{Air, Field, Lit},
    paint::Paint,
    world::Options,
};
use crate::{
    gpu::{self, Arena, Mesh, Pass},
    mem::Heap,
};
use std::io;

struct Key {
    bus: u32,
    hand: Vec3,
    feet: [Vec3; 2],
}
struct Rig {
    vertices: u32,
    /// Index lists from fine to coarse: address and count.
    levels: [(u32, u32); 5],
    uv: u32,
    /// Standing, walking and running; or, for the crowd, none, walking with the
    /// umbrella down and with it up.
    clips: [Vec<Key>; 3],
    cloth: [u32; 3],
}
pub struct Body {
    pub at: Vec3,
    pub yaw: f32,
    pub size: f32,
    pub feet: [Vec3; 2],
    pub light: Lit,
    pub umbrella: Fold,
    model: usize,
    /// The keys that count, one after another, and their weights.
    keys: usize,
    poses: [u32; 4],
    weights: [f32; 4],
    hand: Vec3,
    cloth: Vec3,
    head: f32,
}
pub struct People {
    rigs: Vec<Rig>,
    /// Model and umbrella colour of everybody in the crowd.
    cast: [(usize, u32); PEOPLE],
    pub bodies: Vec<Body>,
    programs: Programs,
    /// How much finer than the others the traveller stays: the coarse meshes of
    /// the suit have lost the seams of its texture, and nobody is nearer.
    keep: f32,
}
/// By the number of keys: four, then two.
struct Programs {
    hero: usize,
    cloth: [usize; 2],
    painted: [usize; 2],
    far: [usize; 2],
    cast: [usize; 2],
}
/// Squares of the distances beyond which nobody is drawn, and nobody mirrored.
const FAR: f32 = 1300.0;
const FAR_MIRROR: f32 = 152.0;

impl People {
    pub fn load(dir: &str, heap: &mut Heap, paint: &mut Paint) -> io::Result<Self> {
        let main = std::fs::read(format!("{dir}/actors.bin"))?;
        let mut r = Reader::new(&main, b"EAC5")?;
        let mut cast = [(0, 0); PEOPLE];
        for person in &mut cast {
            *person = (r.word()? as usize, r.word()?);
        }
        let cloth = paint.picture(dir, "cloth0", heap)?;
        let mut rigs = vec![Rig::load(r, heap, cloth)?];
        for n in 1..=4 {
            let bytes = std::fs::read(format!("{dir}/rig{n}.bin"))?;
            let cloth = paint.picture(dir, &format!("cloth{n}"), heap)?;
            rigs.push(Rig::load(Reader(&bytes), heap, cloth)?);
        }
        let by = |name: &str| ["4", "2"].map(|keys| paint.bundle.material(&format!("{name}.{keys}")));
        let programs = Programs { hero: paint.bundle.material("hero.4"), cloth: by("body"), painted: by("body.painted"), far: by("body.far"), cast: by("cast") };
        Ok(Self { rigs, cast, bodies: Vec::with_capacity(PEOPLE + 1), programs, keep: 1.0 })
    }
    /// Poses everybody near the camera, as vita/src/actors.rs does.
    pub fn prepare(&mut self, eye: Vec3, state: &State, field: &Field, air: &Air, o: &Options) {
        self.keep = (0.5 / o.detail).max(1.0);
        self.bodies.clear();
        let hero = state.hero();
        // The pace decides between standing, walking and running.
        let (first, blend, phases) = if hero.speed < 1.49 {
            (0, ramp(hero.speed, 0.0, 0.931), [hero.seconds * 0.371, hero.cycle])
        } else {
            (1, ramp(hero.speed, 1.49, 2.51), [hero.cycle; 2])
        };
        let head = -hero.facing * 0.45 - hero.turn.clamp(-3.0, 3.0) * 0.06;
        self.body(0, 1.0, hero.at, hero.yaw, first, blend, phases, (head, None), field, air);
        for n in 0..PEOPLE {
            let w = state.walker(n);
            let d = sub(eye, w.at);
            if w.at[2] < 70.0 || d[0] * d[0] + d[1] * d[1] > FAR.min(o.crowd * o.crowd) {
                continue;
            }
            let (model, tint) = self.cast[n];
            let size = 1.0 + 0.036 * (n as f32 * 13.64).sin();
            let cloth = [16, 8, 0].map(|k| ((tint >> k & 255) as f32 / 255.0).powi(2));
            let umbrella = (tint != 0).then(|| (Fold::at(w.canopy), cloth));
            self.body(model, size, w.at, w.yaw, 1, ramp(w.canopy, -0.018, 0.532), [w.cycle; 2], (0.0, umbrella), field, air);
        }
    }
    #[allow(clippy::too_many_arguments)]
    fn body(&mut self, model: usize, size: f32, at: Vec3, yaw: f32, first: usize, blend: f32, phases: [f32; 2], (head, umbrella): (f32, Option<(Fold, Vec3)>), field: &Field, air: &Air) {
        let rig = &self.rigs[model];
        let (mut hand, mut feet) = ([0.0; 3], [[0.0; 3]; 2]);
        let (mut poses, mut weights, mut keys) = ([0; 4], [0.0; 4], 0);
        for (clip, share, phase) in [(first, 1.0 - blend, phases[0]), (first + 1, blend, phases[1])] {
            if share < 0.004 {
                continue;
            }
            let clip = &rig.clips[clip];
            let q = (phase - phase.floor()) * clip.len() as f32;
            for (n, w) in [(q as usize, 1.0 - q.fract()), (q as usize + 1, q.fract())] {
                let key = &clip[n % clip.len()];
                (poses[keys], weights[keys]) = (key.bus, w * share);
                keys += 1;
                for k in 0..3 {
                    hand[k] += key.hand[k] * w * share;
                    for (foot, from) in feet.iter_mut().zip(&key.feet) {
                        foot[k] += from[k] * w * share;
                    }
                }
            }
        }
        let (s, c) = yaw.sin_cos();
        let feet = feet.map(|f| [at[0] + size * (c * f[0] - s * f[1]), at[1] + size * (s * f[0] + c * f[1]), f[2] * size]);
        let light = field.on(at, 1.2, air);
        let (umbrella, cloth) = umbrella.unwrap_or_default();
        self.bodies.push(Body { at, yaw, size, feet, light, umbrella, model, keys, poses, weights, hand, cloth, head });
    }
    /// The level of detail by the size of a head in pixels; none for whom `cam`
    /// does not see.
    fn level(b: &Body, cam: &Camera, height: f32, mirror: bool) -> Option<usize> {
        let d = sub(b.at, cam.eye);
        let d2 = d[0] * d[0] + d[1] * d[1];
        if d2 > if mirror { FAR_MIRROR } else { FAR } || !cam.sees([b.at[0], b.at[1], b.at[2] + 1.0], 1.31) {
            return None;
        }
        let head = 0.204 * b.size * cam.pixels(d2.sqrt(), height);
        let steps: &[f32] = if b.model == 0 { &[60.0, 20.0, 10.0] } else { &[70.0, 30.0, 11.0] };
        let level = steps.iter().take_while(|&&s| head < s).count();
        Some(if mirror { level.max(3) } else { level })
    }
    pub fn draw(&self, pass: &mut Pass, arena: &mut Arena, paint: &mut Paint, rigid: &Rigid, cam: &Camera, air: &Air, height: f32, mirror: bool) -> io::Result<()> {
        for b in &self.bodies {
            let height = if b.model == 0 { height * self.keep } else { height };
            let Some(level) = Self::level(b, cam, height, mirror) else { continue };
            let rig = &self.rigs[b.model];
            let two = (b.keys == 2) as usize;
            let p = &self.programs;
            let program = if mirror { p.far[two] } else if b.model == 0 && two == 0 { p.hero } else if level < 2 || b.model == 0 { p.cloth[two] } else { p.painted[two] };
            let axes = upright(b.yaw);
            paint.lit(&b.light, air, cam, b.at, axes, b.size);
            paint.pose(b.weights);
            paint.wear(rig.cloth);
            paint.slots.head.put(&mut paint.env, [b.head]);
            paint.slots.clip.put(&mut paint.env, cam.place(axes.map(|a| scale(a, b.size)), sub(b.at, cam.eye)));
            pass.config(gpu::OPAQUE | gpu::FRONT | gpu::BACK);
            paint.draw(pass, arena, program, &rig.mesh(b, level))?;
            if b.umbrella.spread > 0.0 || b.cloth != [0.0; 3] {
                let (s, c) = b.yaw.sin_cos();
                let h = b.hand;
                let at = [b.at[0] + (h[0] * c - h[1] * s) * b.size, b.at[1] + (h[0] * s + h[1] * c) * b.size, b.at[2] + (h[2] - 0.055) * b.size];
                rigid.umbrella(pass, arena, paint, cam, air, at, b.yaw, b.size, b.cloth, b.umbrella, &b.light, height, mirror)?;
            }
        }
        Ok(())
    }
    /// A silhouette on the light map: `k` is its half size in the map's units
    /// to a metre, `spot` where the feet are.
    pub fn shade(&self, pass: &mut Pass, arena: &mut Arena, paint: &mut Paint, b: &Body, spot: [f32; 2], k: f32, dark: f32) -> io::Result<()> {
        let [x, y, z, local] = b.light.source;
        // The light comes from a lamp's height above the middle of the body.
        let upward = (z - 0.86 * local).max(0.29);
        let reach = (1.0 / upward).min(2.12 / (x * x + y * y + 0.01).sqrt());
        let (s, c) = b.yaw.sin_cos();
        let k = k * b.size;
        let (slots, env) = (&paint.slots, &mut paint.env);
        slots.shade.put(env, [dark]);
        slots.turn_x.put(env, [k * c, -k * s]);
        slots.turn_y.put(env, [-k * s, -k * c]);
        slots.lean.put(env, [-x * reach * k, y * reach * k]);
        slots.spot.put(env, spot);
        paint.pose(b.weights);
        paint.draw(pass, arena, self.programs.cast[(b.keys == 2) as usize], &self.rigs[b.model].mesh(b, 4))
    }
}
/// The axes of something that stands and faces `yaw`.
pub fn upright(yaw: f32) -> [Vec3; 3] {
    let (s, c) = yaw.sin_cos();
    [[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]]
}
impl Rig {
    fn load(mut r: Reader, heap: &mut Heap, cloth: [u32; 3]) -> io::Result<Self> {
        let n = r.word()? as usize;
        let first = r.word()?;
        let keys = [r.word()?, r.word()?, r.word()?];
        let counts = [first, r.word()?, r.word()?, r.word()?, r.word()?];
        let mut levels = [(0, 0); 5];
        for (level, count) in levels.iter_mut().zip(counts) {
            *level = (heap.upload(r.take(count as usize * 2)?, 16)?.bus, count);
        }
        let uv = heap.upload(r.take(n * 8)?, 16)?.bus;
        let mut clips: [Vec<Key>; 3] = Default::default();
        for (clip, count) in clips.iter_mut().zip(keys) {
            for _ in 0..count {
                clip.push(Key { bus: heap.upload(r.take(n * 12)?, 16)?.bus, hand: r.floats()?, feet: [r.floats()?, r.floats()?] });
            }
        }
        Ok(Self { vertices: n as u32, levels, uv, clips, cloth })
    }
    fn mesh(&self, b: &Body, level: usize) -> Mesh {
        let mut more = [(0, 0); 4];
        for (n, &pose) in b.poses[1..b.keys].iter().enumerate() {
            more[n] = (pose, 12);
        }
        more[b.keys - 1] = (self.uv, 8);
        let (indices, count) = self.levels[level];
        Mesh { vertices: b.poses[0], stride: 12, more, indices, count, last: self.vertices - 1, ..Default::default() }
    }
}
