//! The controls on the panel: a stick under each thumb and round buttons, as the
//! web version lays them out. Places are pixels of a picture 1280 x 720.
use super::{
    game::{button, Input, State},
    paint::{Corner, Paint},
};
use crate::gpu::{self, Arena, Pass};
use std::io;

const SIZE: [f32; 2] = [1280.0, 720.0];
const ICON: f32 = 44.0;
/// Of a button, and how far around it a finger still counts.
const RADIUS: f32 = 41.0;
const REACH: f32 = 56.0;
const RING: f32 = 92.0;
/// Seconds without a finger until the controls fade, and how long they take.
const REST: f32 = 5.0;
const FADE: f32 = 0.6;

/// Icons in `glyphs`, in the order of hud.py.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Icon {
    Night,
    Weather,
    Lights,
    Run,
    View,
    Tour,
    Next,
    Exit,
    Tesla,
    Beams,
}
use Icon::*;
const BUTTONS: [(Icon, [f32; 2]); 10] = [
    (Exit, [68.0, 64.0]),
    (Tesla, [740.0, 64.0]),
    (Beams, [848.0, 64.0]),
    (Night, [996.0, 64.0]),
    (Weather, [1104.0, 64.0]),
    (Lights, [1212.0, 64.0]),
    (Run, [318.0, 640.0]),
    (Tour, [586.0, 640.0]),
    (Next, [694.0, 640.0]),
    (View, [962.0, 640.0]),
];
const HOMES: [[f32; 2]; 2] = [[156.0, 564.0], [1124.0, 564.0]];

#[derive(Clone, Copy)]
struct Stick {
    slot: usize,
    from: [f32; 2],
    at: [f32; 2],
}
impl Stick {
    /// -1 to 1 right and down, with a quiet middle.
    fn value(&self) -> [f32; 2] {
        let d = [0, 1].map(|k| (self.at[k] - self.from[k]) / RING);
        let far = d[0].hypot(d[1]);
        if far < 0.1 { [0.0; 2] } else { d.map(|v| v / far * ((far - 0.1) / 0.9).min(1.0)) }
    }
}
#[derive(Default)]
pub struct Pad {
    sticks: [Option<Stick>; 2],
    /// Slots whose finger is on a button, until it lifts.
    busy: Vec<(usize, Icon)>,
    running: bool,
    /// A button to press in the next tick.
    press: u32,
    pub leave: bool,
    /// Seconds since a finger was down.
    quiet: f32,
    /// The stop shown, and seconds since it changed.
    title: (usize, f32),
}
impl Pad {
    /// Takes the fingers that are down, in 0..1 of the picture, `dt` seconds
    /// after the last call.
    pub fn read(&mut self, down: &[(usize, [f32; 2])], dt: f32) -> Input {
        let hidden = self.alpha() == 0.0;
        self.quiet = if down.is_empty() { self.quiet + dt } else { 0.0 };
        self.busy.retain(|(slot, _)| down.iter().any(|d| d.0 == *slot));
        for stick in &mut self.sticks {
            *stick = stick.and_then(|s| down.iter().find(|d| d.0 == s.slot).map(|d| Stick { at: [d.1[0] * SIZE[0], d.1[1] * SIZE[1]], ..s }));
        }
        for &(slot, at) in down {
            if self.busy.iter().any(|b| b.0 == slot) || self.sticks.iter().flatten().any(|s| s.slot == slot) {
                continue;
            }
            let at = [at[0] * SIZE[0], at[1] * SIZE[1]];
            let hit = BUTTONS.iter().find(|(_, c)| (c[0] - at[0]).hypot(c[1] - at[1]) < REACH).map(|b| b.0);
            match hit {
                // The first touch shows the buttons and presses none.
                Some(icon) if !hidden => {
                    self.busy.push((slot, icon));
                    self.push(icon);
                }
                _ => {
                    let side = (at[0] > SIZE[0] * 0.5) as usize;
                    if self.sticks[side].is_none() {
                        self.sticks[side] = Some(Stick { slot, from: at, at });
                    }
                }
            }
        }
        let [walk, look] = self.sticks.map(|s| s.map_or([0.0; 2], |s| s.value()));
        // A press goes alone: with `RUN` it would mean another one.
        let run = if self.running && self.sticks[0].is_some() { button::RUN } else { 0 };
        let buttons = std::mem::take(&mut self.press);
        Input { buttons: if buttons != 0 { buttons } else { run }, sticks: [walk[0], walk[1], look[0], look[1]], jump: 0 }
    }
    fn push(&mut self, icon: Icon) {
        self.press |= match icon {
            Night => button::NIGHT,
            Weather => button::WEATHER,
            Lights => button::LAMPS,
            View => button::DISTANCE,
            Tour => button::TOUR,
            Next => button::NEXT,
            Tesla => button::VIEW | button::RUN,
            Beams => button::WEATHER | button::RUN,
            Run => {
                self.running = !self.running;
                0
            }
            Exit => {
                self.leave = true;
                0
            }
        };
    }
    fn alpha(&self) -> f32 {
        (1.0 - (self.quiet - REST) / FADE).clamp(0.0, 1.0)
    }
    /// Draws the controls over the picture. `turn` as in `Camera`.
    pub fn draw(&mut self, pass: &mut Pass, arena: &mut Arena, paint: &mut Paint, state: &State, turn: f32, dt: f32) -> io::Result<()> {
        let mut out = Sheet { corners: Vec::new(), turn };
        self.title = if state.stop() == self.title.0 { (self.title.0, self.title.1 + dt) } else { (state.stop(), 0.0) };
        let title = (self.title.1 / 0.4).min((3.4 - self.title.1) / 0.6).clamp(0.0, 1.0);
        if title > 0.0 && !state.touring() {
            let n = self.title.0.min(8);
            let from = [(n % 2 * 256) as f32, (256 + n / 2 * 48) as f32];
            for (shift, tint) in [(2.0, [0, 0, 0, (150.0 * title) as u8]), (0.0, [255, 250, 240, (240.0 * title) as u8])] {
                out.quad([640.0, 152.0 + shift], [256.0, 48.0], [from, [256.0, 48.0]], tint);
            }
        }
        let shown = self.alpha();
        if shown > 0.0 {
            let ink = |a: f32| [16, 20, 28, (a * shown) as u8];
            let light = |a: f32| [244, 240, 230, (a * shown) as u8];
            for (n, home) in HOMES.iter().enumerate() {
                let stick = self.sticks[n];
                let c = stick.map_or(*home, |s| s.from);
                let v = stick.map_or([0.0; 2], |s| {
                    let d = [s.at[0] - s.from[0], s.at[1] - s.from[1]];
                    let k = (RING / d[0].hypot(d[1]).max(1.0)).min(1.0);
                    d.map(|v| v * k)
                });
                out.disc(c, RING, ink(56.0));
                out.ring(c, RING, light(if stick.is_some() { 190.0 } else { 96.0 }));
                out.disc([c[0] + v[0], c[1] + v[1]], 36.0, light(if stick.is_some() { 210.0 } else { 110.0 }));
            }
            for (icon, c) in BUTTONS {
                let on = match icon {
                    Night => state.night(),
                    Weather => state.rain() > 0.05,
                    Lights => state.lamps()[0] > 0.25 || state.lamps()[1] > 0.0,
                    Beams => state.beams(),
                    Tour => state.touring(),
                    Run => self.running,
                    _ => false,
                } || self.busy.iter().any(|b| b.1 == icon);
                out.disc(c, RADIUS, if on { light(214.0) } else { ink(110.0) });
                let tint = if on { [24, 28, 36, (235.0 * shown) as u8] } else { light(235.0) };
                let n = icon as usize;
                out.quad([c[0], c[1] - 6.0], [ICON; 2], [[(n % 8 * 64) as f32, (n / 8 * 64) as f32], [64.0; 2]], tint);
                out.quad([c[0], c[1] + 23.0], [92.0, 17.25], [[(256 + n % 2 * 128) as f32, (128 + n / 2 * 24) as f32], [128.0, 24.0]], tint);
            }
        }
        if out.corners.is_empty() {
            return Ok(());
        }
        pass.config(gpu::ALWAYS | gpu::FRONT | gpu::BACK);
        let material = paint.bundle.material("hud");
        paint.sprites(pass, arena, material, &out.corners)
    }
}
struct Sheet {
    corners: Vec<Corner>,
    turn: f32,
}
impl Sheet {
    /// `size` pixels around `c`, from a place and size in `glyphs`.
    fn quad(&mut self, c: [f32; 2], size: [f32; 2], [from, part]: [[f32; 2]; 2], tint: [u8; 4]) {
        for k in [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0f32]] {
            let [x, y] = [0, 1].map(|n| (c[n] + (k[n] - 0.5) * size[n]) / SIZE[n] * 2.0 - 1.0);
            let at = if self.turn != 0.0 { [-y * self.turn, -x * self.turn, 0.0] } else { [x, -y, 0.0] };
            self.corners.push(Corner { at, corner: [0, 1].map(|n| (from[n] + k[n] * part[n]) / 512.0), tint });
        }
    }
    fn disc(&mut self, c: [f32; 2], r: f32, tint: [u8; 4]) {
        self.quad(c, [r * 2.0; 2], [[0.0, 128.0], [128.0; 2]], tint);
    }
    fn ring(&mut self, c: [f32; 2], r: f32, tint: [u8; 4]) {
        self.quad(c, [r * 2.0; 2], [[128.0, 128.0], [128.0; 2]], tint);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fingers_walk_look_and_press() {
        let mut pad = Pad::default();
        let on = |icon: Icon| BUTTONS.iter().find(|b| b.0 == icon).map(|b| [b.1[0] / SIZE[0], b.1[1] / SIZE[1]]).unwrap();
        // A thumb that comes down is a stick's middle.
        assert_eq!(pad.read(&[(0, [0.2, 0.5])], 0.03).sticks, [0.0; 4]);
        let i = pad.read(&[(0, [0.2, 0.3]), (1, on(Night))], 0.03);
        assert!((i.sticks[1] + 1.0).abs() < 1e-6 && i.sticks[0] == 0.0 && i.buttons == button::NIGHT);
        // Held, it presses once.
        assert_eq!(pad.read(&[(0, [0.2, 0.3]), (1, on(Night))], 0.03).buttons, 0);
        // The other thumb looks around, whatever it passes over.
        pad.read(&[(2, [0.8, 0.5])], 0.03);
        let i = pad.read(&[(2, on(Lights))], 0.03);
        assert!(i.sticks[2] > 0.5 && i.sticks[3] < -0.5 && i.buttons == 0, "{i:?}");
        // Running counts while walking.
        pad.read(&[], 0.03);
        assert_eq!(pad.read(&[(0, on(Run))], 0.03).buttons, 0);
        pad.read(&[], 0.03);
        assert_eq!(pad.read(&[(0, [0.1, 0.5])], 0.03).buttons, button::RUN);
        // After a while the first touch only shows the buttons.
        pad.read(&[], 10.0);
        assert_eq!(pad.read(&[(0, on(Tour))], 0.03).buttons & button::TOUR, 0);
        pad.read(&[], 0.03);
        assert_eq!(pad.read(&[(0, on(Tour))], 0.03).buttons, button::TOUR);
    }
}
