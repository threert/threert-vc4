//! The walk on the panel. One thread runs the game a tick ahead, this one
//! writes a frame's lists while the binner works on the frame before it and the
//! renderer on the one before that.
use super::{
    game::{button, Ahead},
    ground::Ground,
    light::meter,
    world::{Frame, Options, World},
    Script, MEMORY, STREET,
};
use crate::{
    bench::Rig,
    gpu::{List, Target},
    touch,
    ui::Down,
};
use std::{
    io,
    sync::{
        mpsc::{channel, RecvTimeoutError},
        Arc,
    },
    time::{Duration, Instant},
};
use threert_still::Place;

/// Seconds that one line of the report covers.
const PART: f32 = 4.0;
const LIMIT: Duration = Duration::from_millis(1500);
/// Without a picture for so long, the program ends.
const STUCK: Duration = Duration::from_secs(10);
/// Milliseconds of binning and of rendering above which people and cars get
/// coarser and rain thinner, and the share of them below which they get finer again.
const BUSY: [f32; 2] = [29.0, 31.0];
const CALM: f32 = 0.85;
/// Seconds without a finger after which a walk that goes on by itself returns.
const AGAIN: f32 = 20.0;

struct Work {
    slot: usize,
    page: usize,
    lists: Vec<[List; 2]>,
    scene: Arc<Place>,
}
/// Milliseconds of one frame at each station.
#[derive(Clone, Copy, Default)]
struct Took {
    game: f32,
    build: f32,
    bin: f32,
    /// The light map and the mirror image, and the view.
    aside: f32,
    view: f32,
    /// Kilobytes left for the view's tile lists.
    room: u32,
}
#[derive(Default)]
struct Part {
    frames: usize,
    sum: Took,
    most: Took,
    triangles: usize,
    late: usize,
    /// Pictures with the street as the next cell sees it.
    lent: usize,
    detail: f32,
    /// Kilobytes left in the block of the view's tile lists, at the fullest.
    room: u32,
}
impl Part {
    fn add(&mut self, t: Took) {
        for (get, put) in FIELDS {
            *put(&mut self.sum) += get(&t);
            *put(&mut self.most) = get(&self.most).max(get(&t));
        }
    }
    fn show(&self, from: f32, seconds: f32) {
        let n = self.frames.max(1) as f32;
        let [game, build, bin, aside, view] = FIELDS.map(|(get, _)| format!("{:.1} ({:.1})", get(&self.sum) / n, get(&self.most)));
        println!(
            "{from:6.1} s: {:.1} fps, {} late; ms mean (most): game {game}, build {build}, bin {bin}, aside {aside}, view {view}; {} triangles, detail {:.2}, {} from the next cell, {} KB of lists free",
            n / seconds,
            self.late,
            self.triangles / self.frames.max(1),
            self.detail,
            self.lent,
            self.room
        );
    }
}
type Field = (fn(&Took) -> f32, fn(&mut Took) -> &mut f32);
const FIELDS: [Field; 5] = [
    (|t| t.game, |t| &mut t.game),
    (|t| t.build, |t| &mut t.build),
    (|t| t.bin, |t| &mut t.bin),
    (|t| t.aside, |t| &mut t.aside),
    (|t| t.view, |t| &mut t.view),
];

pub struct Show {
    pub seconds: f32,
    /// Refreshes of the panel to a frame.
    pub pace: u32,
    pub frames: usize,
    pub controls: bool,
    pub script: Script,
    /// Starts the guided walk by itself, and again whenever none runs and no
    /// finger has touched the panel for a while.
    pub again: bool,
}

pub fn run(dir: &str, show: &Show, o: &Options) -> io::Result<()> {
    touch::catch_signals();
    let mut rig = Rig::new(MEMORY)?;
    let ground = Arc::new(Ground::load(dir)?);
    let game = Ahead::new(dir, ground.clone(), show.controls);
    let mut world = World::load(dir, &mut rig.heap, ground, STREET, o.turn)?;
    // A frame's picture is there when its slot is free again.
    world.meter = meter(show.frames);
    let mut frames: Vec<Frame> = (0..show.frames).map(|_| Frame::new(&mut rig.heap)).collect::<io::Result<_>>()?;
    let mut fingers = touch::Fingers::open(o.turn);
    let mut o = o.clone();
    let Rig { v3d, heap, panel } = &mut rig;
    let (v3d, map) = (&*v3d, &heap.map);
    let targets: Vec<Target> = (0..panel.pages.len()).map(|n| Target { multisample: o.multisample, ..panel.target(n) }).collect();
    let (pace, step) = (show.pace, panel.refresh().as_secs_f32() * show.pace.max(1) as f32);
    let start = Instant::now();

    std::thread::scope(|scope| {
        let (to_bin, bins) = channel::<Vec<List>>();
        let (to_render, renders) = channel::<Work>();
        let (free, freed) = channel::<(usize, Took, Vec<u8>)>();
        let (binned, from_bin) = channel::<(f32, u32)>();
        let (shown, pulse) = channel::<()>();
        for slot in 0..frames.len() {
            let _ = free.send((slot, Took::default(), Vec::new()));
        }
        let binner = scope.spawn(move || -> io::Result<()> {
            for lists in bins {
                v3d.clear_caches();
                let start = Instant::now();
                for list in lists {
                    let next = v3d.flushes().wrapping_add(1);
                    v3d.run(0, list.start, list.end);
                    v3d.wait_flush(next, LIMIT)?;
                }
                let _ = binned.send((start.elapsed().as_secs_f32() * 1e3, v3d.pool_left() >> 10));
            }
            Ok(())
        });
        // No finger ends a walk that hangs: end the program, so that systemd starts
        // Pocket Shell.
        scope.spawn(move || loop {
            match pulse.recv_timeout(STUCK) {
                Ok(()) => {}
                Err(RecvTimeoutError::Disconnected) => return,
                Err(RecvTimeoutError::Timeout) => {
                    eprintln!("no picture for {} s", STUCK.as_secs());
                    std::process::exit(1);
                }
            }
        });
        let renderer = scope.spawn(move || -> io::Result<()> {
            for (frame, work) in renders.iter().enumerate() {
                let mut took = Took::default();
                let last = work.lists.len() - 1;
                for (n, list) in work.lists.iter().enumerate() {
                    let start = Instant::now();
                    // The view reads the pictures that are in memory now.
                    v3d.clear_caches();
                    let next = v3d.frames().wrapping_add(1);
                    v3d.run(1, list[1].start, list[1].end);
                    v3d.wait_frame(next, LIMIT)?;
                    *if n == last { &mut took.view } else { &mut took.aside } += start.elapsed().as_secs_f32() * 1e3;
                }
                (took.bin, took.room) = from_bin.recv().unwrap_or_default();
                drop(work.scene);
                let greys = panel.greys(work.page, frame);
                panel.flip_after(work.page, pace)?;
                let _ = shown.send(());
                if free.send((work.slot, took, greys)).is_err() {
                    break;
                }
            }
            panel.wait()
        });
        let mut make = || -> io::Result<()> {
            let (mut clock, mut count, mut part, mut from) = (0.0f32, 0, Part::default(), 0.0f32);
            let mut leave = false;
            let (mut lag, mut lent) = (0.0f32, 0);
            let (mut untouched, mut touring) = (f32::MAX, false);
            while start.elapsed().as_secs_f32() < show.seconds && !touch::stopped() && !leave {
                let Ok((slot, mut took, greys)) = freed.recv() else { break };
                // Even steps of time for even steps on the panel.
                let now = start.elapsed().as_secs_f32();
                let late = now - clock - step;
                let dt = if pace > 0 && late.abs() < 2.5 * step { step } else { (now - clock).clamp(0.001, 0.1) };
                // Frames shown later than the one before: a lag that stays is none.
                part.late += ((late - lag) > 0.5 * step) as usize;
                lag = late;
                let since = if count == 0 { -1.0 } else { clock };
                clock = if dt == step { clock + step } else { now };
                let mut down = Down::new();
                if let Some(fingers) = fingers.as_mut().filter(|_| show.controls) {
                    fingers.update();
                    down = fingers.down();
                }
                let (mut input, more) = show.script.input(since, clock);
                down.extend(more);
                untouched = if down.is_empty() { untouched + dt } else { 0.0 };
                if show.again && !touring && untouched > AGAIN {
                    input.buttons |= button::TOUR;
                }
                let (step, spent) = game.next(dt, input, down)?;
                leave = step.leave;
                let starts = !touring && step.state.touring();
                touring = step.state.touring();
                if let Some(change) = step.hud {
                    world.hud.update(map, change);
                }
                took.game = spent;
                let page = count % targets.len();
                let building = Instant::now();
                world.meter.meter(dt, greys.into_iter());
                let built = world.build(map, &mut frames[slot], targets[page], &step.state, dt, &o)?;
                took.build = building.elapsed().as_secs_f32() * 1e3;
                if show.again && starts {
                    world.home = Some(world.here);
                }
                part.triangles += built.triangles + built.mirrored;
                count += 1;
                if took.view > 0.0 {
                    part.frames += 1;
                    part.room = if part.frames == 1 { took.room } else { part.room.min(took.room) };
                    part.add(took);
                    let busy = [took.bin / BUSY[0], (took.aside + took.view) / BUSY[1]];
                    if busy[0] > 1.0 {
                        o.detail = (o.detail * 0.94).max(0.4);
                    } else if busy[1] > 1.0 {
                        // Most of a picture's cost is not theirs.
                        o.detail = (o.detail * 0.97).max(0.6_f32.min(o.detail));
                    } else if busy[0].max(busy[1]) < CALM {
                        o.detail = (o.detail * 1.01).min(1.0);
                    }
                }
                if now - from > PART {
                    part.detail = o.detail;
                    part.lent = world.city.report()[2] - lent;
                    lent += part.lent;
                    part.show(from, now - from);
                    (part, from) = (Part::default(), now);
                }
                if to_bin.send(built.lists.iter().map(|l| l[0]).collect()).is_err() || to_render.send(Work { slot, page, lists: built.lists, scene: built.scene }).is_err() {
                    break;
                }
            }
            println!("{count} frames, {:.1} fps, {:?} cells made, bytes read, pictures from the next cell", count as f32 / start.elapsed().as_secs_f32(), world.city.report());
            Ok(())
        };
        let made = make();
        drop((to_bin, to_render));
        binner.join().unwrap()?;
        renderer.join().unwrap()?;
        made
    })
}
