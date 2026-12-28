//! One frame of the walk: what is in it, its light, and the lists for the light
//! map, the mirror image in the wet ground and the view.
use super::{
    camera::{dot, length, ramp, scale, sub, Camera, Vec3},
    cars::Rigid,
    city::{rise, City, Mood, NAMES, WET},
    game::State,
    ground::Ground,
    light::{self, Air, Field},
    over,
    paint::Paint,
    people::People,
    stats::{Counts, Shown},
    weather::{Weather, EDGE},
};
use crate::{
    gpu::{self, Arena, List, Mesh, Pass, Target, Tiles},
    mem::{Heap, Mapping},
    texture::{self, Format, Sampler},
    ui::{Overlay, SCREEN},
};
use std::{io, sync::Arc, time::Instant};
use threert_still::{Choice, Meter, Place};

const MIRROR: [u32; 2] = [384, 640];
/// Less rain than this leaves no mark.
const DRY: f32 = 0.02;
/// The surveyed paving, as cook.py has it.
const BASIN: [f32; 2] = [-80.0, 278.0];

#[derive(Clone)]
pub struct Options {
    pub mirror: bool,
    pub multisample: bool,
    /// 1 or -1: the panel stands, and the picture lies on it.
    pub turn: f32,
    pub exposure: f32,
    pub ripple: f32,
    pub gain: f32,
    /// Of people and cars: 1 is as fine as they should be.
    pub detail: f32,
    /// Metres to the farthest of the crowd.
    pub crowd: f32,
    /// Frames a second.
    pub rate: u32,
    /// Layers of nothing over the picture, and milliseconds of nothing for the
    /// game's thread: a load to try the controller with.
    pub load: [f32; 2],
    pub set: Vec<(String, f32)>,
}
impl Default for Options {
    fn default() -> Self {
        Self { mirror: true, multisample: true, turn: 1.0, exposure: 1.0, ripple: 0.3, gain: 1.0, detail: 1.0, crowd: f32::MAX, rate: 30, load: [0.0; 2], set: Vec::new() }
    }
}

/// Memory one frame's lists are in while the GPU works on them.
pub struct Frame {
    pub arena: Arena,
    /// Of the view, the mirror image and the light map.
    tiles: [Tiles; 3],
}
impl Frame {
    pub fn new(heap: &mut Heap) -> io::Result<Self> {
        Ok(Self { arena: Arena::new(heap, 3 << 19)?, tiles: [Tiles::new(heap, 10 << 20)?, Tiles::new(heap, 2 << 20)?, Tiles::new(heap, 512 << 10)?] })
    }
}
/// The lists of a frame in the order they run; the last is the view's.
pub struct Built {
    pub lists: Vec<[List; 2]>,
    /// The part of the street they point into. Whoever waits for the GPU lets go
    /// of it: `World::build` may wait for that memory.
    pub scene: Arc<Place>,
    pub draws: usize,
    pub triangles: usize,
    /// Of the mirror image.
    pub mirrored: usize,
    /// Triangles of people, cars and the street.
    pub parts: [usize; 3],
    pub counts: Counts,
}

/// Lifts the camera over people who walk through it: vita/src/clearance.rs.
#[derive(Default)]
struct Clearance {
    last: Option<Vec3>,
    lift: f32,
}
impl Clearance {
    fn view(&mut self, state: &State, dt: f32) -> (Vec3, f32) {
        let (mut eye, mut pitch) = (state.eye(), state.pitch());
        let jump = self.last.is_none_or(|p| (p[0] - eye[0]).hypot(p[1] - eye[1]) > 1.5);
        self.last = Some(eye);
        let (mut target, mut least) = (0f32, 0f32);
        for n in 0..super::game::PEOPLE {
            let w = state.walker(n);
            let d = (w.at[0] - eye[0]).hypot(w.at[1] - eye[1]);
            if d > 5.0 || w.at[2] < 70.0 {
                continue;
            }
            let umbrella = ramp(w.canopy, 0.065, 0.365);
            let lift = w.at[2] + 2.09 + 0.29 * umbrella - eye[2];
            if lift > 0.0 {
                let gap = d - (0.54 + 0.54 * umbrella);
                let lead = (1.61 + (lift - 0.5).max(0.0)).min(3.78);
                target = target.max(lift * (1.0 - ramp(gap, 0.0, lead)));
                least = least.max(lift * (1.0 - ramp(gap, 0.0, 0.27)));
            }
        }
        let hero = state.hero().at;
        let (s, c) = state.yaw().sin_cos();
        let depth = ((hero[0] - eye[0]) * c + (hero[1] - eye[1]) * s).max(0.9);
        self.lift = if jump {
            target
        } else {
            let rate = if target > self.lift { 24.0 } else { 6.0 };
            let limit = dt * 1.18 * depth.clamp(1.0, 3.0);
            least.max(self.lift + ((target - self.lift) * (1.0 - (-dt * rate).exp())).clamp(-limit, limit))
        };
        if self.lift < 0.00085 {
            self.lift = 0.0;
        }
        // The traveller keeps their row of the picture.
        let h = hero[2] + 1.5 - eye[2];
        eye[2] += self.lift;
        pitch -= (depth * self.lift).atan2(depth * depth + h * (h - self.lift));
        (eye, pitch)
    }
}

pub struct World {
    pub paint: Paint,
    pub city: City,
    pub field: Field,
    pub people: People,
    pub rigid: Rigid,
    pub weather: Weather,
    /// How bright the next picture is. Whoever draws it tells how the last one came out.
    pub meter: Meter,
    /// What the game shows over the picture.
    pub hud: Overlay,
    ground: Arc<Ground>,
    dome: Mesh,
    mirror: u32,
    clearance: Clearance,
    before: Option<Vec3>,
    /// The eye and the ground of the last picture.
    pub here: (Vec3, Mood),
    /// Those of a picture that a cut will lead back to, to have its street ready.
    pub home: Option<(Vec3, Mood)>,
    /// Bundle indices of each street material: with lights or with none, on
    /// wet ground or on dry, without the light map or with it.
    street: [[[[usize; NAMES.len()]; 2]; 2]; 2],
    /// In the mirror.
    far: [usize; NAMES.len()],
    sky: [usize; 2],
    choice: Choice,
}

fn dome(heap: &mut Heap) -> io::Result<Mesh> {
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
    Ok(Mesh { vertices: heap.upload(&vertices, 16)?.bus, indices: heap.upload(&indices, 16)?.bus, stride: 20, count, last: (nx as u32 + 1) * (ny as u32 + 1) - 1, ..Default::default() })
}

impl World {
    /// `memory` bytes are for the street's vertices; `turn` as in `Camera`.
    pub fn load(dir: &str, heap: &mut Heap, ground: Arc<Ground>, memory: usize, turn: f32) -> io::Result<Self> {
        let start = Instant::now();
        let mut paint = Paint::load(dir, heap)?;
        let people = People::load(dir, heap, &mut paint)?;
        let rigid = Rigid::load(dir, heap, &paint)?;
        let weather = Weather::load(heap, &mut paint)?;
        let mirror = heap.alloc((MIRROR[0] * MIRROR[1] * 4) as usize, 4096)?.bus;
        paint.env.texture(&paint.bundle, "mirror", texture::config(Format::Rgba8888, MIRROR, 1, mirror, Sampler { wrap: [1, 1], ..Default::default() }));
        let hud = Overlay::new(heap, SCREEN, turn)?;
        paint.env.texture(&paint.bundle, "hud", hud.texture());
        let find = |name: String| paint.bundle.materials.iter().position(|m| m.name == name);
        // A material without a program of its own for a case has a more general one.
        let named = |ends: &[&str]| NAMES.map(|n| ends.iter().find_map(|end| find(format!("{n}{end}"))).unwrap_or_else(|| find(n.to_string()).unwrap()));
        let street = [
            [[named(&[]), named(&[".near"])], [named(&[".dry"]), named(&[".dry.near"])]],
            [
                [named(&[".day"]), named(&[".near.day", ".near", ".day"])],
                [named(&[".dry.day", ".dry", ".day"]), named(&[".dry.near.day", ".dry.near", ".day"])],
            ],
        ];
        let far = named(&[".far"]);
        let sky = ["sky", "sky.far"].map(|n| paint.bundle.material(n));
        let dome = dome(heap)?;
        let field = Field::load(dir)?;
        let city = City::load(dir, heap, memory)?;
        println!("{:.1} MB of GPU memory, {:.1} s to load", heap.used() as f32 / 1e6, start.elapsed().as_secs_f32());
        Ok(Self { paint, city, field, people, rigid, weather, hud, ground, dome, mirror, clearance: Clearance::default(), before: None, here: ([0.0; 3], Mood::Dry), home: None, street, far, sky, choice: Choice::default(), meter: light::meter(1) })
    }
    fn light(&mut self, state: &State, air: &Air, cam: &Camera, o: &Options) {
        let p = &mut self.paint;
        let e = air.exposure;
        p.set_all("sky", &air.sky);
        p.set_all("sun", &air.sun);
        p.set_all("sunMix", &air.hours);
        p.set_all("lampColour", &air.lamp());
        p.set("lamps", air.lamps[1]);
        p.set("arcade", air.lamps[0]);
        p.set("signs", air.lamps[1] * e);
        p.set_all("haze", &air.haze);
        p.set("fog", air.fog);
        p.set_all("zenith", &air.zenith);
        p.set_all("horizonColour", &air.horizon);
        p.set_all("forward", &air.glare);
        p.set_all("sunDirection", &air.direction);
        p.set("wet", state.wet());
        p.set("flood", (state.wet() * 0.79 - 0.185) / 1.045);
        // Without a new mirror image the ground has none.
        p.set("mirrorGain", if o.mirror { o.gain } else { 0.0 });
        p.set_all("beamLight", &scale([1.0, 1.04, 1.1], 1.1 * e));
        // A film tilted by d turns the reflected ray by 2 d along the view and
        // by its share of the downward look across it.
        let [x, _, f] = cam.axes;
        let across = scale(x, 0.12 * o.ripple);
        let along = scale([f[0], f[1], 0.0], -o.ripple / cam.tan[1]);
        let (u, v) = if o.turn != 0.0 { (scale(along, -o.turn), scale(across, o.turn)) } else { (across, along) };
        p.set_all("rippleX", &u);
        p.set_all("rippleY", &v);
        for (name, value) in &o.set {
            p.set(name, *value);
        }
    }
    fn street(&mut self, pass: &mut Pass, arena: &mut Arena, scene: &Place, cam: &Camera, mirror: bool, wet: bool, puddles: bool, near: bool, lamps: bool) -> io::Result<()> {
        // With nothing of the light map on them, with shade, and with beams.
        let [open, shade] = self.street[!lamps as usize][!wet as usize];
        let tables = if mirror { [self.far; 3] } else { [open, shade, self.street[0][!wet as usize][1]] };
        // One stream of fragment uniforms for each material.
        let mut streams = [[0u32; NAMES.len()]; 3];
        let chosen = self.city.choose(scene, cam, mirror, puddles, &mut self.choice);
        pass.config(gpu::OPAQUE | gpu::FRONT | gpu::BACK);
        for d in &chosen {
            let close = if near && !mirror && d.material >= WET && open[d.material] != shade[d.material] { self.weather.touches(d.center, d.half) } else { 0 };
            let material = &self.paint.bundle.materials[tables[close][d.material]];
            let stream = &mut streams[close][d.material];
            if *stream == 0 {
                *stream = arena.stream(&material.fs, &self.paint.env)?;
            }
            let (slots, env) = (&self.paint.slots, &mut self.paint.env);
            slots.unit.put(env, [d.unit]);
            slots.offset.put(env, sub(d.origin, cam.eye));
            slots.clip.put(env, cam.matrix(d.origin, d.unit));
            slots.basin.put(env, [d.origin[0] - BASIN[0], d.origin[1] - BASIN[1]]);
            let mesh = Mesh { vertices: d.vertices, stride: 20, indices: d.indices, count: d.count, last: d.last, ..Default::default() };
            pass.draw_with(arena, material, *stream, env, &mesh)?;
        }
        Ok(())
    }
    fn heavens(&mut self, pass: &mut Pass, arena: &mut Arena, cam: &Camera, mirror: bool) -> io::Result<()> {
        // The dome sits before the far plane, by more than the clipper's rounding.
        let mut clip = cam.matrix(cam.eye, 1.0);
        for k in 0..4 {
            clip[8 + k] = clip[12 + k] * 0.999;
        }
        self.paint.slots.clip.put(&mut self.paint.env, clip);
        pass.config(gpu::FRONT | gpu::BACK | gpu::LESS_EQUAL | gpu::EARLY_Z);
        self.paint.draw(pass, arena, self.sky[mirror as usize], &self.dome)
    }
    /// The frame that shows `state`, `dt` seconds after the last one, with the
    /// HUD and the panel of statistics over it.
    #[allow(clippy::too_many_arguments)]
    pub fn build(&mut self, map: &Mapping, frame: &mut Frame, target: Target, state: &State, dt: f32, shown: Option<&Shown>, o: &Options) -> io::Result<Built> {
        let [w, h] = target.size.map(|n| n as f32);
        let ty = (state.lens().to_radians() * 0.5).tan();
        let tan = if o.turn != 0.0 { [ty * h / w, ty] } else { [ty * w / h, ty] };
        let height = if o.turn != 0.0 { w } else { h } * o.detail;
        let (eye, pitch) = self.clearance.view(state, dt);
        let cam = Camera::new(eye, state.yaw(), pitch, tan, o.turn);
        let wet = state.wet() > DRY;
        let speed = match self.before.replace(eye) {
            Some(last) if dt > 0.0 && length(sub(eye, last)) < 1.5 => scale(sub(eye, last), 1.0 / dt),
            Some(_) if dt > 0.0 => {
                self.meter.cut();
                [0.0; 3]
            }
            _ => [0.0; 3],
        };
        let hero = state.hero().at;
        self.here = (eye, if wet { Mood::Wet } else { Mood::Dry });
        let scene = self.city.scene(eye, speed, hero, self.here.1, self.home, dt == 0.0)?;
        let air = Air::new(state, o.exposure * self.meter.gain());
        self.light(state, &air, &cam, o);
        self.people.prepare(eye, state, &self.field, &air, o);
        self.rigid.prepare(eye, state, &self.field, &air);
        let beams = state.beams();

        frame.arena.reset();
        let mut lists = Vec::new();
        let mut counts = Counts::default();
        let mut count = |name, pass: &Pass| {
            counts.passes[counts.count] = (name, pass.draws, pass.target.size);
            (counts.count, counts.draws, counts.triangles) = (counts.count + 1, counts.draws + pass.draws, counts.triangles + pass.triangles);
        };
        let near = self.weather.prepare(&cam, &self.people, &self.rigid, beams, &mut self.paint);
        if near {
            // Texels at the edge stay empty: what lies beyond repeats them.
            let target = Target { tiled: true, window: [[0, EDGE]; 2], ..Target::new(self.weather.map, [EDGE; 2]) };
            let mut pass = Pass::new(target, &frame.tiles[2]);
            pass.clip([[1, EDGE - 1]; 2]);
            pass.view(&self.paint.bundle, &mut self.paint.env);
            self.weather.ground(&mut pass, &mut frame.arena, &mut self.paint, &self.people)?;
            count("light map", &pass);
            lists.push(pass.finish(map, &mut frame.arena, &frame.tiles[2], 0)?);
        }
        let plane = self.ground.plane(eye[0], eye[1], hero[2]);
        // How far a metre above the plane moves down in the mirror image, a metre away.
        let normal = [-plane[0], -plane[1], 1.0];
        let shift = dot(cam.axes[1], normal) / dot(normal, normal);
        self.paint.set_all("planeNormal", &normal);
        self.paint.set("planeHeight", cam.eye[2] - plane[2]);
        self.paint.set_all("ahead", &cam.axes[2]);
        self.paint.set_all("lowered", &if o.turn != 0.0 { [-o.turn * shift, 0.0] } else { [0.0, shift] });
        let mut mirrored = 0;
        // Dry ground mirrors nothing.
        if o.mirror && wet {
            let cam = cam.below(state.yaw(), pitch, &rise(&self.ground, eye)).mirror(plane);
            let target = Target { tiled: true, window: cam.window(MIRROR), ..Target::new(self.mirror, MIRROR) };
            let mut pass = Pass::new(target, &frame.tiles[1]);
            pass.view(&self.paint.bundle, &mut self.paint.env);
            self.paint.target(&target);
            let height = if o.turn != 0.0 { MIRROR[0] } else { MIRROR[1] } as f32 * o.detail;
            self.people.draw(&mut pass, &mut frame.arena, &mut self.paint, &self.rigid, &cam, &air, height, true)?;
            self.rigid.draw(&mut pass, &mut frame.arena, &mut self.paint, &cam, &air, height, true, false, beams)?;
            self.street(&mut pass, &mut frame.arena, &scene, &cam, true, true, false, false, false)?;
            self.heavens(&mut pass, &mut frame.arena, &cam, true)?;
            mirrored = pass.triangles;
            count("mirror image", &pass);
            lists.push(pass.finish(map, &mut frame.arena, &frame.tiles[1], 0xff00_0000)?);
        }
        let mut pass = Pass::new(target, &frame.tiles[0]);
        pass.view(&self.paint.bundle, &mut self.paint.env);
        self.paint.target(&target);
        let arena = &mut frame.arena;
        self.people.draw(&mut pass, arena, &mut self.paint, &self.rigid, &cam, &air, height, false)?;
        let mut parts = [pass.triangles; 3];
        self.rigid.draw(&mut pass, arena, &mut self.paint, &cam, &air, height, false, false, beams)?;
        parts[1] = pass.triangles - parts[0];
        self.street(&mut pass, arena, &scene, &cam, false, wet, state.wet() >= 0.5, near, air.lamps != [0.0; 2])?;
        parts[2] = pass.triangles - parts[1] - parts[0];
        self.heavens(&mut pass, arena, &cam, false)?;
        self.rigid.draw(&mut pass, arena, &mut self.paint, &cam, &air, height, false, true, beams)?;
        self.weather.sky(&mut pass, arena, &mut self.paint, &cam, &self.field, &air, &self.rigid, state.rain(), state.seconds(), beams, o.detail)?;
        if o.load[0] >= 1.0 {
            over::nothing(&mut pass, arena, &mut self.paint, o.load[0] as usize)?;
        }
        self.hud.draw(&mut pass, arena, self.paint.material("hud"), &self.paint.env)?;
        if let Some(shown) = shown {
            over::panel(&mut pass, arena, &mut self.paint, shown, o.turn)?;
        }
        count("view", &pass);
        let (draws, triangles) = (pass.draws, pass.triangles);
        lists.push(pass.finish(map, arena, &frame.tiles[0], 0xff00_0000)?);
        counts.written = frame.arena.used();
        Ok(Built { lists, scene, draws, triangles, mirrored, parts, counts })
    }
}
