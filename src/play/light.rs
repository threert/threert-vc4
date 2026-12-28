//! Light in the walk: what the sky, the sun and the lamps send, scaled for the
//! picture, and how much of each arrives where a model stands.
use super::{
    camera::{add, dot, scale, sub, Vec3},
    data::{halves, Reader},
    game::{facts::BAKED, State},
};
use std::{f32::consts::PI, io};
use threert_still::{Meter, Metering};

/// Full scale of the street's emission: `GLOW` in cook.py.
const LAMP: Vec3 = [1.0 / PI, 0.691 / PI, 0.417 / PI];

/// The light of one moment. Colours are radiance times the exposure.
#[derive(Clone, Default)]
pub struct Air {
    pub exposure: f32,
    /// A white floor under the whole sky, and one that faces the sun.
    pub sky: Vec3,
    pub sun: Vec3,
    pub haze: Vec3,
    /// Of `exp2(-fog d^2)`.
    pub fog: f32,
    pub zenith: Vec3,
    pub horizon: Vec3,
    pub glare: Vec3,
    pub direction: Vec3,
    /// Shares of the two hours the sun's flux is baked for.
    pub hours: [f32; 2],
    /// Power of the arcade's lamps and of the street's.
    pub lamps: [f32; 2],
}
/// The walk's picture adapts to its own light, as walk/picture.ts of EdinburghRT
/// asks of every renderer.
const LIKE: Metering = Metering { grey: 0.103, least: 0.75, most: 3.16, brighten: 0.42, dim: 0.16 };
/// Fits the display curve of materials.ts to the desktop's filmic one at its 1.065.
const FILM: f32 = 0.959;
/// `late`: pictures from the one that is measured to the next one. The light
/// behind a grey is what materials.ts shows as that.
pub fn meter(late: usize) -> Meter {
    Meter::new(LIKE, late, |grey| {
        let v = grey * grey;
        let b = 0.3178 * v;
        (b + (b * b + 4.0 * (1.0 - v) * 0.0217 * v).sqrt()) / (2.0 * (1.0 - v)) / FILM
    })
}
fn mix(a: Vec3, b: Vec3, t: f32) -> Vec3 {
    std::array::from_fn(|k| a[k] + (b[k] - a[k]) * t)
}
impl Air {
    pub fn new(state: &State, exposure: f32) -> Self {
        let (now, sky) = (&state.weather, &state.sky);
        let e = FILM * exposure;
        let lit = |colour: Vec3, by: f32| scale(colour, by * e);
        let [early, after] = BAKED;
        let late = ((now.hour - early) / (after - early)).clamp(0.0, 1.0);
        Self {
            exposure: e,
            sky: lit(sky.ground, 1.0),
            sun: lit(sky.sunlight, sky.power / PI),
            haze: lit(sky.haze, 1.0),
            fog: sky.density * sky.density * std::f32::consts::LOG2_E,
            zenith: lit(sky.zenith, sky.brightness),
            horizon: lit(sky.horizon, sky.brightness),
            glare: lit(sky.glare, sky.brightness),
            // The scene's y is up, and its z points south.
            direction: [sky.sun[0], -sky.sun[2], sky.sun[1]],
            hours: [1.0 - late, late],
            lamps: [now.lamp as u8 as f32, now.street],
        }
    }
    /// The colour of a lamp's light on a white wall, for an irradiance of one.
    pub fn lamp(&self) -> Vec3 {
        scale(LAMP, self.exposure)
    }
    /// What is left of light after `distance` metres.
    pub fn clear(&self, distance: f32) -> f32 {
        (-self.fog * distance * distance).exp2()
    }
}

struct Lamp {
    at: Vec3,
    range: f32,
    candela: f32,
}
/// How much light arrives a little above the ground, on a grid: `edrt-light.bin`
/// of EdinburghRT's Vita cook.
pub struct Field {
    size: [usize; 2],
    origin: [f32; 2],
    scale: f32,
    /// Open sky, the sun at two hours, the street's lamps and the arcade's,
    /// shelter; then what the ground and the walls give back of the four.
    samples: Vec<[u8; 10]>,
    heights: Vec<u16>,
    lamps: Vec<Lamp>,
    /// Irradiance behind a lamp's byte.
    curve: [f32; 256],
}
/// Light on one model, for models.ts.
#[derive(Clone, Copy, Default, Debug)]
pub struct Lit {
    pub sky: Vec3,
    pub ground: Vec3,
    pub key: Vec3,
    /// A direction, or with a 1 a place from the model's own.
    pub source: [f32; 4],
    /// How dark the shade is that the key casts, 0 to 1.
    pub shade: f32,
}
impl Field {
    pub fn load(dir: &str) -> io::Result<Self> {
        let bytes = std::fs::read(format!("{dir}/light.bin"))?;
        let mut r = Reader::new(&bytes, b"ELT2")?;
        let size = [r.word()? as usize, r.word()? as usize];
        let origin = r.floats()?;
        let step = r.float()?;
        let lamps = (0..r.word()?)
            .map(|_| {
                let [x, y, z, range, candela] = r.floats()?;
                Ok(Lamp { at: [x, y, z], range, candela })
            })
            .collect::<io::Result<_>>()?;
        let n = size[0] * size[1];
        let direct = r.take(n * 6)?;
        let heights = halves(r.take(n * 2)?);
        let back = r.take(n * 4)?;
        let samples = (0..n).map(|k| std::array::from_fn(|c| if c < 6 { direct[k * 6 + c] } else { back[k * 4 + c - 6] })).collect();
        // vita/cook/radiance.py: (1 - exp(-0.144 e))^0.76.
        let curve = std::array::from_fn(|v| -(1.0 - (v as f32 / 255.0).min(0.99).powf(1.0 / 0.76)).ln() / 0.144);
        Ok(Self { size, origin, scale: 1.0 / step, samples, heights, lamps, curve })
    }
    fn at(&self, p: Vec3) -> [f32; 10] {
        let [x, y] = [0, 1].map(|k| ((p[k] - self.origin[k]) * self.scale).clamp(0.0, self.size[k] as f32 - 1.001));
        let (u, v) = (x.fract(), y.fract());
        let k = y as usize * self.size[0] + x as usize;
        let near = [k, k + 1, k + self.size[0], k + self.size[0] + 1].map(|k| &self.samples[k]);
        let share = [(1.0 - u) * (1.0 - v), u * (1.0 - v), (1.0 - u) * v, u * v];
        std::array::from_fn(|c| {
            let value = |s: &[u8; 10]| if c == 3 || c == 4 { self.curve[s[c] as usize] } else { s[c] as f32 / 255.0 };
            near.iter().zip(share).map(|(s, w)| value(s) * w).sum()
        })
    }
    /// Height of the ground, and how open the sky above it is to rain.
    pub fn ground(&self, x: f32, y: f32) -> (f32, f32) {
        let [i, j] = [x - self.origin[0], y - self.origin[1]].map(|v| (v * self.scale + 0.5).max(0.0) as usize);
        let k = j.min(self.size[1] - 1) * self.size[0] + i.min(self.size[0] - 1);
        (70.0 + self.heights[k] as f32 * 0.001, self.samples[k][5] as f32 / 255.0)
    }
    pub fn lamps(&self) -> impl Iterator<Item = (Vec3, usize)> + '_ {
        // The first one hangs in the arcade and has its own switch.
        self.lamps.iter().enumerate().map(|(n, l)| (l.at, (n != 0) as usize))
    }
    /// `at` is on the ground; `tall` is the middle of the model above it.
    pub fn on(&self, at: Vec3, tall: f32, air: &Air) -> Lit {
        let p = self.at(at);
        let solar = (p[1] * air.hours[0] + p[2] * air.hours[1]).clamp(0.0, 1.0);
        let lamp = p[3] * air.lamps[1] + p[4] * air.lamps[0];
        // Light that bounced once, out of all around: 0 to a half in a byte.
        let back = add(scale(air.sun, 0.5 * (p[6] * air.hours[0] + p[7] * air.hours[1])), scale(air.lamp(), 0.5 * (p[8] * air.lamps[1] + p[9] * air.lamps[0]) * 6.0));
        let sky = add(scale(air.sky, 0.08 + 0.92 * p[0]), back);
        // Paving gives back a fifth, more of it warm where the sun is on it.
        let ground = add(add(scale(sky, 0.2), scale(air.sun, 0.13 * solar * air.direction[2].max(0.0))), scale(back, 0.5));
        let sunlight = scale(air.sun, solar);
        let warm = scale(air.lamp(), lamp);
        let mut lit = Lit { sky, ground, key: sunlight, source: [air.direction[0], air.direction[1], air.direction[2], 0.0], shade: 0.0 };
        let bright = |c: Vec3| dot(c, [0.21, 0.72, 0.07]);
        let mut best = 0.0;
        let mut from = [0.0; 4];
        if lamp > 0.01 {
            for (bulb, (_, circuit)) in self.lamps.iter().zip(self.lamps()) {
                let d = sub(bulb.at, at);
                let d2 = d[0] * d[0] + d[1] * d[1] + (d[2] - tall).powi(2);
                let energy = air.lamps[circuit] * bulb.candela / (d2 + 1.3);
                if d2 < bulb.range * bulb.range + 2.0 && energy > best {
                    best = energy;
                    from = [d[0], d[1], d[2], 1.0];
                }
            }
        }
        if best > 0.0 && bright(warm) > bright(sunlight) {
            // The nearest lamp is the key; the others and the sun fill in.
            lit.sky = add(lit.sky, add(scale(sunlight, 0.3), scale(warm, 0.3)));
            lit.ground = add(lit.ground, scale(warm, 0.12));
            lit.key = warm;
            lit.source = from;
        } else {
            lit.sky = add(lit.sky, scale(warm, 0.35));
            lit.ground = add(lit.ground, scale(warm, 0.12));
        }
        lit.shade = (bright(lit.key) / (bright(lit.key) + bright(lit.sky)).max(1e-4)).clamp(0.0, 1.0);
        lit
    }
    /// The walls of the street, in a car's coat.
    pub fn walls(&self, at: Vec3, air: &Air) -> Vec3 {
        let p = self.at(at);
        let solar = p[1] * air.hours[0] + p[2] * air.hours[1];
        let lamp = p[3] * air.lamps[1] + p[4] * air.lamps[0];
        add(add(scale(air.sky, 0.14), scale(air.sun, 0.05 + 0.05 * solar)), mix([0.0; 3], air.lamp(), (lamp * 0.12).min(0.8)))
    }
}
