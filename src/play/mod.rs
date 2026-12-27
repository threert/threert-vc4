//! EdinburghRT's walk "After the Rain" on bare V3D.
pub mod camera;
mod cars;
pub mod city;
mod data;
mod game;
mod ground;
mod light;
pub mod paint;
mod people;
mod stage;
mod weather;
mod world;

use crate::{
    bench::upright,
    gpu::Target,
    mem::Heap,
    soft::{Soft, Work},
};
use crate::ui::Down;
use threert_still::Meter;
use game::{button, Game, Input, State};
use ground::Ground;
use std::{io, sync::Arc, time::Instant};
use world::{Frame, Options, World};

const TICK: f32 = 1.0 / 30.0;
/// GPU memory in all, and what of it holds the street's vertices.
const MEMORY: usize = 196 << 20;
const STREET: usize = 84 << 20;

/// What to press when, for pictures without a panel: `name@from-to`, in seconds.
/// `touch:x:y` is a finger on the HUD, in 0..1 of the picture.
struct Script(Vec<(String, f32, f32)>);
impl Script {
    fn new(text: &str) -> Self {
        Self(
            text.split(',')
                .filter(|t| !t.is_empty())
                .map(|t| {
                    let (name, when) = t.split_once('@').unwrap_or((t, "0"));
                    let (from, to) = when.split_once('-').unwrap_or((when, when));
                    let from = from.parse().unwrap_or(0.0);
                    (name.to_string(), from, to.parse().unwrap_or(from))
                })
                .collect(),
        )
    }
    /// What is pressed in the time after `since` up to `t`.
    fn input(&self, since: f32, t: f32) -> (Input, Down) {
        let (mut input, mut down) = (Input::default(), Down::new());
        for (n, (name, from, to)) in self.0.iter().enumerate() {
            if t < *from || since >= *to {
                continue;
            }
            input.buttons |= match name.as_str() {
                "tour" => button::TOUR,
                "night" => button::NIGHT,
                "weather" => button::WEATHER,
                "headlights" => button::WEATHER | button::RUN,
                "lamps" => button::LAMPS,
                "arcade" => button::LAMPS | button::RUN,
                "next" => button::NEXT,
                "run" => button::RUN,
                "view" => button::VIEW,
                "car" => button::VIEW | button::RUN,
                _ => 0,
            };
            match name.as_str() {
                "walk" | "run" => input.sticks[1] = -1.0,
                "back" => input.sticks[1] = 1.0,
                "left" => input.sticks[2] = -1.0,
                "right" => input.sticks[2] = 1.0,
                _ => {}
            }
            if let Some(n) = name.strip_prefix("stop") {
                input.jump = n.parse().unwrap_or(1);
            }
            if let Some((x, y)) = name.strip_prefix("touch:").and_then(|at| at.split_once(':')) {
                // Numbers that no finger on a panel has.
                down.push((1 << 20 | n as u32, [x, y].map(|v| v.parse().unwrap_or(0.5))));
            }
        }
        (input, down)
    }
}

struct Setup {
    script: Script,
    /// Pictures at these seconds, through `soft.rs` or the V3D block.
    at: Vec<f32>,
    soft: bool,
    seconds: f32,
    pace: u32,
    frames: usize,
    controls: bool,
    /// The guided walk again and again.
    again: bool,
    /// Prints what V3D counts while it draws each still's view.
    counters: bool,
    /// From, to, and pictures a second of a film.
    film: Option<[f32; 3]>,
    out: String,
    /// A file that says how a still is set up.
    photo: Option<String>,
    o: Options,
}
fn setup(args: &[String]) -> io::Result<Setup> {
    let mut s = Setup { script: Script::new(""), at: Vec::new(), soft: false, seconds: f32::INFINITY, pace: 2, frames: 2, controls: true, again: false, counters: false, film: None, out: "out/walk".into(), photo: None, o: Options::default() };
    for arg in args {
        let (key, value) = arg.split_once('=').unwrap_or((arg, "1"));
        let all: Vec<f32> = value.split(',').filter_map(|v| v.parse().ok()).collect();
        let n = all.first().copied().unwrap_or(0.0);
        match key {
            "do" => s.script = Script::new(value),
            "at" => s.at = all,
            "film" => s.film = Some([n, all.get(1).copied().unwrap_or(n + 1.0), all.get(2).copied().unwrap_or(30.0)]),
            "out" => s.out = value.to_string(),
            "photo" => s.photo = Some(value.to_string()),
            "mirror" => s.o.mirror = n > 0.0,
            "msaa" => s.o.multisample = n > 0.0,
            "turn" => s.o.turn = n,
            "exposure" => s.o.exposure = n,
            "ripple" => s.o.ripple = n,
            "gain" => s.o.gain = n,
            "detail" => s.o.detail = n,
            "soft" => s.soft = n > 0.0,
            "seconds" => s.seconds = n,
            "pace" => s.pace = n as u32,
            "frames" => s.frames = n as usize,
            "controls" => s.controls = n > 0.0,
            "again" => s.again = n > 0.0,
            "counters" => s.counters = n > 0.0,
            name => s.o.set.push((name.to_string(), n)),
        }
    }
    Ok(s)
}

/// What draws the stills.
enum Machine {
    Soft(Soft),
    Block(crate::v3d::V3d, crate::kms::Panel),
}

/// Pictures of the walk at chosen times.
fn stills(dir: &str, s: &Setup) -> io::Result<()> {
    let (mut heap, mut machine) = if s.soft {
        (Heap::plain(MEMORY + (64 << 20))?, Machine::Soft(Soft::new(crate::mem::BUS_ALIAS)))
    } else {
        let rig = crate::bench::Rig::new(MEMORY)?;
        (rig.heap, Machine::Block(rig.v3d, rig.panel))
    };
    let ground = Arc::new(Ground::load(dir)?);
    let mut game = Game::new(dir, ground.clone(), s.controls)?;
    if let Some(path) = &s.photo {
        game.photo(&std::fs::read_to_string(path)?)?;
    }
    let mut world = World::load(dir, &mut heap, ground, STREET, s.o.turn)?;
    let mut frame = Frame::new(&mut heap)?;
    let size = if s.o.turn != 0.0 { [720, 1280] } else { [1280, 720] };
    // Behind the V3D block the picture goes to the panel's own memory.
    let page = if s.soft { heap.alloc((size[0] * size[1] * 4) as usize, 4096)?.offset } else { 0 };
    let shots: Vec<f32> = match s.film {
        Some([from, to, rate]) => (0..((to - from) * rate).ceil() as usize).map(|n| from + n as f32 / rate).collect(),
        None => s.at.clone(),
    };
    let (mut t, mut shown) = (0.0f32, f32::NEG_INFINITY);
    let mut state = State::default();
    for (n, &at) in shots.iter().enumerate() {
        while t < at + TICK * 0.5 {
            let (input, down) = s.script.input(t - TICK * 0.5, t + TICK * 0.5);
            let step = game.tick(TICK, Input { jump: input.jump.max((t == 0.0) as u32), ..input }, &down)?;
            state = step.state;
            if let Some(change) = step.hud {
                world.hud.update(&heap.map, change);
                if let Machine::Soft(soft) = &machine {
                    soft.forget(world.hud.texture()[0]);
                }
            }
            t += TICK;
        }
        let dt = if at - shown < 0.2 { at - shown } else { 0.0 };
        shown = at;
        let target = match &machine {
            Machine::Soft(_) => Target::new(crate::mem::BUS_ALIAS + page as u32, size),
            Machine::Block(_, panel) => panel.target(n % 2),
        };
        let target = Target { multisample: s.o.multisample, ..target };
        let start = Instant::now();
        // A still that follows on nothing finds its light first.
        let looks = if dt == 0.0 { 3 } else { 0 };
        if looks > 0 {
            world.meter.cut();
        }
        for pass in 0..looks {
            let built = world.build(&heap.map, &mut frame, target, &state, dt, &s.o)?;
            let wide = size[0] as usize;
            let greys: Vec<u8> = match &mut machine {
                Machine::Soft(soft) => {
                    for list in &built.lists {
                        soft.run(&heap.map, *list);
                    }
                    let pixels = &heap.map.bytes()[page..];
                    Meter::places([wide, size[1] as usize], pass).map(|[x, y]| Meter::grey(std::array::from_fn(|k| pixels[(y * wide + x) * 4 + k]))).collect()
                }
                Machine::Block(v3d, panel) => {
                    for lists in &built.lists {
                        crate::bench::alone(v3d, *lists)?;
                    }
                    panel.greys(n % 2, pass)
                }
            };
            world.meter.meter(0.0, greys.into_iter());
        }
        let built = world.build(&heap.map, &mut frame, target, &state, dt, &s.o)?;
        let made = start.elapsed();
        let path = if s.film.is_some() { format!("{}-{n:05}.ppm", s.out) } else { format!("{}-{}.ppm", s.out, n + 1) };
        let write = |[w, h]: [u32; 2], rgb: Vec<u8>| std::fs::write(&path, [format!("P6\n{w} {h}\n255\n").into_bytes(), rgb].concat());
        let soft = match &mut machine {
            Machine::Soft(soft) => soft,
            Machine::Block(v3d, panel) => {
                let mut text = String::new();
                for lists in &built.lists {
                    if s.counters {
                        v3d.start_counters();
                    }
                    let [bin, all] = crate::bench::alone(v3d, *lists)?;
                    text += &format!(" {bin:.2} {all:.2};");
                }
                println!("{at:6.2} s: {} draws, {} triangles {:?}, {} mirrored; built in {:.1} ms; ms of binning and in all:{text}", built.draws, built.triangles, built.parts, built.mirrored, made.as_secs_f32() * 1e3);
                if s.counters {
                    let counts = crate::v3d::COUNTERS.iter().zip(v3d.counters()).map(|((_, name), n)| format!("{name} {:.2}", n as f32 / 1e6));
                    println!("       millions: {}", counts.collect::<Vec<_>>().join(", "));
                }
                panel.flip(n % 2)?;
                panel.wait()?;
                let row = panel.pitch as usize / 4;
                let pixels = panel.pixels(n % 2)?;
                let (size, rgb) = upright(&pixels, row, panel.size, s.o.turn);
                write(size, rgb)?;
                continue;
            }
        };
        let mut work = Work::default();
        let views = built.lists.len();
        let mut split = Vec::new();
        for list in &built.lists {
            let one = soft.run(&heap.map, *list);
            split.push(one);
            work.add(&one);
        }
        // Twelve QPUs at 300 MHz.
        let ms = |cycles: usize| cycles as f32 / 12.0 / 300e3;
        let view = split.last().unwrap();
        println!(
            "{at:6.2} s: {views} passes, {} draws, {} triangles {:?}, {} mirrored, {} vertices; QPU ms: vertices {:.1}, view {:.1}, others {:.1}; {:.1} MB arena; built in {:.1} ms, drawn in {:.0} ms",
            built.draws,
            built.triangles,
            built.parts,
            built.mirrored,
            work.vertices,
            ms(work.vertex_cycles),
            ms(view.pixel_cycles),
            ms(work.pixel_cycles - view.pixel_cycles),
            frame.arena.used() as f32 / 1e6,
            made.as_secs_f32() * 1e3,
            (start.elapsed() - made).as_secs_f32() * 1e3,
        );
        let (size, rgb) = upright(&heap.map.bytes()[page..], size[0] as usize, size, s.o.turn);
        write(size, rgb)?;
    }
    Ok(())
}

/// `name=value` settings: `at=2,9 do=tour@0` writes stills and `film=0,20`
/// frames, with `soft=1` on a computer without the V3D block; without them the
/// walk plays on the panel.
pub fn run(args: &[String]) -> io::Result<()> {
    let dir = std::env::var("EDINBURGH").unwrap_or_else(|_| "edinburgh".into());
    let s = setup(args)?;
    if s.at.is_empty() && s.film.is_none() {
        let show = stage::Show { seconds: s.seconds, pace: s.pace, frames: s.frames, controls: s.controls, script: s.script, again: s.again };
        return stage::run(&dir, &show, &s.o);
    }
    stills(&dir, &s)
}
