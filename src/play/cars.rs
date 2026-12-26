//! The two Model Y Performance and the crowd's umbrellas: `rigid.bin` of
//! EdinburghRT's Vita cook.
use super::{
    camera::{add, length, ramp, scale, sub, Camera, Vec3},
    data::Reader,
    game::{Car, State},
    light::{Air, Field, Lit},
    paint::Paint,
};
use crate::{
    gpu::{self, Arena, Mesh, Pass},
    mem::Heap,
};
use std::io;

struct Part {
    vertices: u32,
    last: u32,
    /// Near, middle and far index lists over the same vertices.
    levels: [(u32, u32); 3],
}
/// An umbrella on its way from the closed to the open one.
#[derive(Clone, Copy, Default)]
pub struct Fold {
    pitch: f32,
    roll: f32,
    pub spread: f32,
}
impl Fold {
    pub fn at(amount: f32) -> Self {
        let t = ramp(amount, 0.0, 1.0);
        // Straight to its last angle it would swing through the face: it opens
        // to the front and the side first.
        let (raise, settle) = (ramp(t, 0.0, 0.5), ramp(t, 0.5, 1.0));
        Self { pitch: 2.537 - 2.847 * raise + 0.62 * (raise - settle), roll: -0.23 + 0.47 * settle, spread: ramp(t, 0.24, 0.75) }
    }
}
struct Seen {
    car: Car,
    axes: [Vec3; 3],
    light: Lit,
    walls: Vec3,
}
pub struct Rigid {
    parts: Vec<Part>,
    programs: Programs,
    cars: Vec<(usize, Seen)>,
}
struct Programs {
    near: usize,
    matt: usize,
    far: usize,
    glass: usize,
    canopy: [usize; 2],
}
/// The axes of a model with this yaw, pitch and roll.
pub fn axes([yaw, pitch, roll]: Vec3) -> [Vec3; 3] {
    let ((s, c), (u, v), (a, b)) = (yaw.sin_cos(), pitch.sin_cos(), roll.sin_cos());
    [[c * v, s * v, -u], [c * u * a - s * b, s * u * a + c * b, v * a], [c * u * b + s * a, s * u * b - c * a, v * b]]
}
const UMBRELLA: usize = 4;

impl Rigid {
    pub fn load(dir: &str, heap: &mut Heap, paint: &Paint) -> io::Result<Self> {
        let bytes = std::fs::read(format!("{dir}/rigid.bin"))?;
        let mut r = Reader::new(&bytes, b"ERG3")?;
        let mut parts = Vec::new();
        while !r.0.is_empty() {
            let n = r.word()?;
            let counts = [r.word()?, r.word()?, r.word()?];
            let vertices = heap.upload(r.take(n as usize * 24)?, 16)?.bus;
            let mut levels = [(0, 0); 3];
            for (level, count) in levels.iter_mut().zip(counts) {
                *level = (heap.upload(r.take(count as usize * 2)?, 16)?.bus, count);
            }
            parts.push(Part { vertices, last: n - 1, levels });
        }
        if parts.len() != UMBRELLA + 1 {
            return Err(io::Error::other(format!("rigid.bin has {} parts", parts.len())));
        }
        let by = |name: &str| paint.bundle.material(name);
        let programs = Programs { near: by("car"), matt: by("car.matt"), far: by("car.far"), glass: by("glass"), canopy: [by("canopy"), by("canopy.far")] };
        Ok(Self { parts, programs, cars: Vec::new() })
    }
    pub fn prepare(&mut self, eye: Vec3, state: &State, field: &Field, air: &Air) {
        self.cars.clear();
        for n in 0..2 {
            let car = state.car(n);
            let d = sub(car.at, eye);
            if car.at[2] >= 70.0 && d[0] * d[0] + d[1] * d[1] < 4900.0 {
                self.cars.push((n, Seen { car, axes: axes(car.turn), light: field.on(car.at, 1.0, air), walls: field.walls(car.at, air) }));
            }
        }
    }
    fn mesh(&self, part: usize, level: usize) -> Mesh {
        let p = &self.parts[part];
        let (indices, count) = p.levels[level];
        Mesh { vertices: p.vertices, stride: 24, indices, count, last: p.last, ..Default::default() }
    }
    /// The cars, or what is glass of them, which blends over all that is behind.
    #[allow(clippy::too_many_arguments)]
    pub fn draw(&self, pass: &mut Pass, arena: &mut Arena, paint: &mut Paint, cam: &Camera, air: &Air, height: f32, mirror: bool, glass: bool, beams: bool) -> io::Result<()> {
        for (n, seen) in &self.cars {
            let (car, d) = (&seen.car, sub(seen.car.at, cam.eye));
            let distance = length(d);
            if mirror && distance > 22.0 || !cam.sees([car.at[0], car.at[1], car.at[2] + 0.8], 2.95) {
                continue;
            }
            let pixels = cam.pixels(distance, height);
            let level = [76.0, 33.0].iter().filter(|&&s| pixels < s).count();
            if glass && level == 2 {
                continue;
            }
            let clear = air.clear(distance);
            paint.lit(&seen.light, air, cam, car.at, super::people::upright(0.0), 1.0);
            let (s, env) = (&paint.slots, &mut paint.env);
            s.clip.put(env, cam.place(seen.axes, d));
            s.frame.put(env, std::array::from_fn(|k| seen.axes[k % 3][k / 3]));
            let ((rs, rc), (ts, tc)) = (car.wheel.sin_cos(), car.steer.sin_cos());
            s.roll.put(env, [rc - 1.0, rs]);
            s.steer.put(env, [tc - 1.0, ts]);
            s.beams.put(env, [beams as u32 as f32]);
            s.brakes.put(env, [if car.braking { 1.0 } else if beams { 0.4 } else { 0.0 }]);
            s.glowing.put(env, [clear * (0.5 + 0.5 * air.exposure)]);
            s.keep.put(env, [clear]);
            let [x, y, z, local] = seen.light.source;
            let from = if local > 0.0 { [x, y, z - 0.8] } else { [x, y, z] };
            s.key_from.put(env, scale(from, 1.0 / length(from)));
            // The dome multiplies its picture of the clouds by four.
            s.horizon.put(env, scale(air.horizon, 4.0));
            s.zenith.put(env, scale(air.zenith, 4.0));
            s.stone.put(env, seen.walls);
            if glass {
                pass.config(gpu::LESS_EQUAL | gpu::EARLY_Z | gpu::FRONT | gpu::BACK);
                paint.draw(pass, arena, self.programs.glass, &self.mesh(n * 2 + 1, level))?;
            } else {
                pass.config(gpu::OPAQUE | gpu::FRONT | gpu::BACK);
                let program = if mirror { self.programs.far } else if level < 2 { self.programs.near } else { self.programs.matt };
                paint.draw(pass, arena, program, &self.mesh(n * 2, if mirror { 2 } else { level }))?;
            }
        }
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub fn umbrella(&self, pass: &mut Pass, arena: &mut Arena, paint: &mut Paint, cam: &Camera, air: &Air, at: Vec3, yaw: f32, size: f32, cloth: Vec3, fold: Fold, light: &Lit, height: f32, mirror: bool) -> io::Result<()> {
        let own = axes([yaw, fold.pitch, fold.roll]).map(|a| scale(a, size));
        paint.lit(light, air, cam, at, super::people::upright(0.0), 1.0);
        let d = sub(at, cam.eye);
        let (s, env) = (&paint.slots, &mut paint.env);
        s.clip.put(env, cam.place(own, d));
        s.frame.put(env, std::array::from_fn(|k| own[k % 3][k / 3]));
        s.spread.put(env, [fold.spread]);
        s.cloth.put(env, cloth);
        let level = if cam.pixels(length(d), height) < 57.0 { 2 } else { 0 };
        pass.config(gpu::OPAQUE | gpu::FRONT | gpu::BACK);
        paint.draw(pass, arena, self.programs.canopy[mirror as usize], &self.mesh(UMBRELLA, level))
    }
    /// Where the front lenses are, the way they shine, and the car they are on.
    pub fn lenses(&self) -> impl Iterator<Item = (Vec3, Vec3)> + '_ {
        self.cars.iter().flat_map(|(_, s)| [-0.71, 0.71].map(|side| (add(s.car.at, add(add(scale(s.axes[0], 2.17), scale(s.axes[1], side)), scale(s.axes[2], 0.64))), s.axes[0])))
    }
    /// Cars on the ground: place and yaw.
    pub fn places(&self) -> impl Iterator<Item = (Vec3, f32)> + '_ {
        self.cars.iter().map(|(_, s)| (s.car.at, s.car.turn[0]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn an_umbrella_opens_before_its_handle_tips_inward() {
        let (closed, middle, open) = (Fold::at(0.0), Fold::at(0.5), Fold::at(1.0));
        assert_eq!([closed.pitch, closed.roll, closed.spread], [2.537, -0.23, 0.0]);
        assert!((middle.pitch - 0.31).abs() < 1e-6 && middle.roll == closed.roll && middle.spread > 0.5);
        assert!((open.pitch + 0.31).abs() < 1e-6 && (open.roll - 0.24).abs() < 1e-6 && open.spread == 1.0);
    }
}
