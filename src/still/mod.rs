//! Any prepared scene that ThreeRT's console/still/app cooked: the script that comes with it says what each picture
//! shows, and nothing here knows which scene it is.
//!
//! `vc4rt still <dir> at=1,20` writes pictures, with `soft=1` on a computer without the V3D block; without times it plays
//! on the panel. Four fingers show the statistics there.
mod camera;
mod game;
mod live;
mod scene;
mod script;
mod stats;

use crate::{
    bench::{alone, upright, Rig},
    gpu::Target,
    mem::{Heap, BUS_ALIAS},
    soft::{Soft, Work},
    ui::Change,
    v3d::COUNTERS,
};
use game::{Ahead, Input};
use scene::{Frame, Scene};
use script::{Pad, Script};
use stats::{Levels, Trial};
use std::{io, time::Instant};
use threert_still::Meter;

const TICK: f32 = 1.0 / 30.0;
const LOOKS: usize = 3;

struct Setup {
    /// Seconds to take a picture at.
    at: Vec<f32>,
    /// The pad's buttons, held from one time to another.
    press: Vec<(u32, f32, f32)>,
    /// Fingers on the panel, each from one time to another.
    touch: Vec<([f32; 2], f32, f32)>,
    soft: bool,
    /// As in `camera::Camera`: the panel lies on its side. If nobody says so, one does that is higher than wide.
    turn: Option<f32>,
    /// Bytes for the GPU in all, and what of it holds vertices.
    memory: [usize; 2],
    seconds: f32,
    /// After so many seconds buttons and fingers begin again.
    every: f32,
    /// The GPU stops at this picture, to see that it goes on.
    stall: Option<usize>,
    /// What it starts with. A `quality.json` moves them, unless `trial` says that nothing does.
    levels: Levels,
    trial: Trial,
    /// Says what the GPU was busy with, for each pass of a picture.
    counters: bool,
    /// What the names of the pictures begin with. A scene that plays leaves its last one.
    out: Option<String>,
}
impl Setup {
    fn turned(&self, [w, h]: [u32; 2]) -> f32 {
        self.turn.unwrap_or(if h > w { 1.0 } else { 0.0 })
    }
    /// What is pressed and touched at a time.
    fn input(&self, t: f32) -> Input {
        let t = t.max(0.0) % self.every;
        let held = self.press.iter().filter(|(_, from, to)| t >= *from && t < *to);
        // Numbers that the panel's own fingers never have.
        let down = self.touch.iter().enumerate().filter(|(_, (_, from, to))| t >= *from && t < *to).map(|(n, (at, ..))| (u32::MAX - n as u32, *at));
        Input { pad: Pad { buttons: held.fold(0, |all, (bit, ..)| all | bit), ..Default::default() }, down: down.collect(), ..Default::default() }
    }
}
/// The bits that a pad has on every console.
fn button(name: &str) -> Option<u32> {
    let names = [("right", 0x20), ("left", 0x80), ("fast", 0x800), ("cross", 0x4000)];
    names.iter().find(|(n, _)| *n == name).map(|(_, bit)| *bit)
}
fn setup(args: &[String]) -> io::Result<Setup> {
    let mut s = Setup { at: Vec::new(), press: Vec::new(), touch: Vec::new(), soft: false, turn: None, memory: [196 << 20, 96 << 20], seconds: f32::INFINITY, every: f32::INFINITY, stall: None, levels: Levels::default(), trial: Trial { pace: 2, ..Default::default() }, counters: false, out: None };
    for arg in args {
        let bad = || io::Error::other(format!("what is {arg}?"));
        let (key, value) = arg.split_once('=').ok_or_else(bad)?;
        let all: Vec<f32> = value.split(',').filter_map(|v| v.parse().ok()).collect();
        let n = all.first().copied();
        match key {
            "at" => s.at = all,
            // right@2-2.5,cross@9-9.1, and with two shares of the picture 0.12:0.7@1-4
            "press" | "touch" => {
                for one in value.split(',') {
                    let number = |text: &str| text.parse::<f32>().map_err(|_| bad());
                    let (what, when) = one.split_once('@').ok_or_else(bad)?;
                    let (from, to) = when.split_once('-').ok_or_else(bad)?;
                    let (from, to) = (number(from)?, number(to)?);
                    if key == "press" {
                        s.press.push((button(what).ok_or_else(bad)?, from, to));
                    } else {
                        let (x, y) = what.split_once(':').ok_or_else(bad)?;
                        s.touch.push(([number(x)?, number(y)?], from, to));
                    }
                }
            }
            "soft" => s.soft = n.ok_or_else(bad)? > 0.0,
            "turn" => s.turn = Some(n.ok_or_else(bad)?),
            "memory" => s.memory[1] = (n.ok_or_else(bad)? as usize) << 20,
            "stall" => s.stall = Some(n.ok_or_else(bad)? as usize),
            "seconds" => s.seconds = n.ok_or_else(bad)?,
            "every" => s.every = n.ok_or_else(bad)?,
            "detail" => s.levels.coarser = n.ok_or_else(bad)?,
            "mirror" => s.levels.mirror = n.ok_or_else(bad)? > 0.0,
            "counters" => s.counters = n.ok_or_else(bad)? > 0.0,
            "smooth" => s.levels.smooth = n.ok_or_else(bad)? > 0.0,
            "pace" => s.trial.pace = n.ok_or_else(bad)? as u32,
            "stats" => s.trial.shown = n.ok_or_else(bad)? > 0.0,
            "hold" => s.trial.still = n.ok_or_else(bad)? > 0.0,
            "log" => s.trial.log = Some(value.into()),
            "state" => s.trial.state = Some(value.into()),
            "out" => s.out = Some(value.into()),
            _ => return Err(bad()),
        }
    }
    Ok(s)
}

fn ms(cycles: usize) -> f32 {
    // Twelve QPUs at 300 MHz.
    cycles as f32 / 12.0 / 300e3
}
fn write(path: &str, [w, h]: [u32; 2], rgb: Vec<u8>) -> io::Result<()> {
    std::fs::write(path, [format!("P6\n{w} {h}\n255\n").into_bytes(), rgb].concat())
}
/// What a script needs to go on: the game beside it if the scene has one, and what that has to say of its HUD.
struct Playing {
    game: Option<Ahead>,
    /// The axes that the game applies.
    hands: Vec<String>,
    script: Script,
}
impl Playing {
    fn start(dir: &str, dt: f32, stack: &mut u64) -> io::Result<Self> {
        let (game, first) = Ahead::new(dir, dt)?.map_or_else(Default::default, |(game, step)| (Some(game), step));
        Ok(Self { game, hands: first.hands, script: script::start(dir, stack, first.row)? })
    }
    /// A step of both. With a game beside it, that one is a step ahead of the picture. Returns the HUD if it looks different, and
    /// the milliseconds of that game.
    fn step(&self, dt: f32, input: Input) -> io::Result<(Option<Change>, f32)> {
        let pad = input.pad;
        let step = self.game.as_ref().map(|game| game.next(dt, input)).transpose()?.unwrap_or_default();
        if self.game.is_some() {
            let mut app = self.script.app.borrow_mut();
            app.far = step.row;
            app.leave |= step.leave;
        }
        self.script.frame(dt, pad)?;
        Ok((step.hud, step.took))
    }
}
/// Pictures at the times that `s` has.
fn stills(dir: &str, s: &Setup, stack: &mut u64) -> io::Result<()> {
    let playing = Playing::start(dir, TICK, stack)?;
    let script = &playing.script;
    let (mut heap, soft, mut rig) = if s.soft {
        (Heap::plain(s.memory[0] + (64 << 20))?, Some(Soft::new(BUS_ALIAS)), None)
    } else {
        let Rig { heap, v3d, panel } = Rig::new(s.memory[0])?;
        (heap, None, Some((v3d, panel)))
    };
    let turn = s.turned(rig.as_ref().map_or([1280, 720], |(_, panel)| panel.size));
    let mut scene = Scene::load(dir, &mut heap, s.memory[1], playing.game.is_some(), turn)?;
    let mut frame = Frame::new(&mut heap)?;
    let size = if turn != 0.0 { [720, 1280] } else { [1280, 720] };
    // Behind the V3D block the picture goes to the panel's own memory.
    let page = if s.soft { heap.alloc((size[0] * size[1] * 4) as usize, 4096)?.offset } else { 0 };
    let mut t = 0.0;
    // Another HUD, for the picture after it.
    let over = |scene: &mut Scene, change: Option<Change>| {
        if let (Some(at), Some(soft)) = (change.and_then(|change| scene.over(&heap.map, change)), &soft) {
            soft.forget(at);
        }
    };
    script.frame(0.0, s.input(0.0).pad)?;
    for (n, &at) in s.at.iter().enumerate() {
        while t < at - TICK * 0.5 {
            let (hud, _) = playing.step(TICK, s.input(t))?;
            over(&mut scene, hud);
            script.rest();
            t += TICK;
        }
        let target = rig.as_ref().map_or_else(|| Target::new(BUS_ALIAS + page as u32, size), |(_, panel)| panel.target(n % 2));
        // The eye gets used to what it sees before the picture is taken.
        for look in 0..LOOKS {
            let built = scene.build(&heap.map, &mut frame, target, &script.app.borrow(), 0.0, turn, &s.levels, None)?;
            let glance: Vec<[u8; 3]> = if let Some((v3d, panel)) = &mut rig {
                for lists in &built.lists {
                    alone(v3d, *lists)?;
                }
                panel.glance(n % 2, look)
            } else {
                if let Some(soft) = &soft {
                    for lists in &built.lists {
                        soft.run(&heap.map, *lists);
                    }
                }
                let pixels = &heap.map.bytes()[page..];
                Meter::places(size.map(|n| n as usize), look).map(|[x, y]| std::array::from_fn(|k| pixels[(y * size[0] as usize + x) * 4 + k])).collect()
            };
            let number = script.app.borrow().number;
            script.app.borrow_mut().see(number, glance.into_iter());
            script.frame(0.0, s.input(t).pad)?;
        }
        let start = Instant::now();
        // Each picture stands alone: it waits for its own place.
        let built = scene.build(&heap.map, &mut frame, target, &script.app.borrow(), 0.0, turn, &s.levels, None)?;
        let made = start.elapsed().as_secs_f32() * 1e3;
        let path = format!("{}-{}.ppm", s.out.as_deref().unwrap_or("still"), n + 1);
        let each: Vec<_> = built.counts.passes[..built.counts.count].iter().map(|(name, draws, _)| format!("{name} {draws}")).collect();
        let told = format!("{at:6.2} s: {} draws ({}), {} triangles, {} of them mirrored; built in {made:.1} ms", built.counts.draws, each.join(", "), built.counts.triangles, built.counts.mirrored);
        if let Some(soft) = &soft {
            let works: Vec<Work> = built.lists.iter().map(|lists| soft.run(&heap.map, *lists)).collect();
            let (vertices, vertex_cycles, pixel_cycles) = works.iter().fold((0, 0, 0), |(a, b, c), w| (a + w.vertices, b + w.vertex_cycles, c + w.pixel_cycles));
            println!("{told}; {vertices} vertices; QPU ms: vertices {:.1}, pixels {:.1}; {:.1} MB arena", ms(vertex_cycles), ms(pixel_cycles), frame.arena.used() as f32 / 1e6);
            let (size, rgb) = upright(&heap.map.bytes()[page..], size[0] as usize, size, turn);
            write(&path, size, rgb)?;
        } else if let Some((v3d, panel)) = &mut rig {
            let mut text = String::new();
            for lists in &built.lists {
                if s.counters {
                    v3d.start_counters();
                }
                let [bin, all] = alone(v3d, *lists)?;
                text += &format!(" {bin:.2} {all:.2};");
                if s.counters {
                    let counts = COUNTERS.iter().zip(v3d.counters()).map(|((_, name), n)| format!("{name} {:.2}", n as f32 / 1e6));
                    text += &format!(" millions: {}\n      ", counts.collect::<Vec<_>>().join(", "));
                }
            }
            println!("{told}; ms of binning and in all:{text}");
            panel.flip(n % 2)?;
            panel.wait()?;
            let row = panel.pitch as usize / 4;
            let (size, rgb) = upright(&panel.pixels(n % 2)?, row, panel.size, turn);
            write(&path, size, rgb)?;
        }
    }
    let [made, read, _] = scene.report();
    println!("{made} places made, {:.1} MB read", read as f32 / 1e6);
    Ok(())
}

pub fn run(args: &[String]) -> io::Result<()> {
    let (dir, rest) = args.split_first().ok_or_else(|| io::Error::other("still <dir> [at=1,20] [press=right@2-2.5] [touch=0.1:0.7@1-4] [every=60] [stall=600] [soft=1] [turn=1] [memory=96] [seconds=60] [detail=2] [smooth=0] [mirror=0] [counters=1] [pace=2] [stats=1] [hold=1] [log=file] [state=file] [out=still]"))?;
    let (s, mut stack) = (setup(rest)?, 0u64);
    if s.at.is_empty() {
        return live::run(dir, &s, &mut stack);
    }
    stills(dir, &s, &mut stack)
}
