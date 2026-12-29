//! The walk on the panel. One thread runs the game a tick ahead, this one
//! writes a frame's lists while the binner works on the frame before it and the
//! renderer on the one before that. A fourth looks at what they took and says
//! what to change: `stats.rs`.
use super::{
    game::Ahead,
    ground::Ground,
    light::meter,
    stats::{serve, Board, Counts, Device, Note, Reply, Shown, Took, Trial, Watch},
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
/// Seconds without a finger after which a walk that goes on by itself returns.
const AGAIN: f32 = 20.0;
/// So many fingers at once show and hide the statistics.
const FINGERS: usize = 4;

struct Work {
    slot: usize,
    page: usize,
    /// Refreshes of the panel from the picture before it.
    pace: u32,
    lists: Vec<[List; 2]>,
    scene: Arc<Place>,
}
#[derive(Default)]
struct Part {
    frames: usize,
    sum: [f32; 5],
    most: [f32; 5],
    triangles: usize,
    late: usize,
    /// Pictures with the street as the next cell sees it.
    lent: usize,
    detail: f32,
    /// Kilobytes left in the block of the view's tile lists, at the fullest.
    room: u32,
}
impl Part {
    fn add(&mut self, t: Took, c: &Counts) {
        let view = t.each[c.count.max(1) - 1];
        for (n, v) in [t.game, t.build, t.bin, t.render() - view, view].into_iter().enumerate() {
            self.sum[n] += v;
            self.most[n] = self.most[n].max(v);
        }
    }
    fn show(&self, from: f32, seconds: f32) {
        let n = self.frames.max(1) as f32;
        let [game, build, bin, aside, view] = std::array::from_fn(|k| format!("{:.1} ({:.1})", self.sum[k] / n, self.most[k]));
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
pub struct Show {
    pub seconds: f32,
    pub frames: usize,
    pub controls: bool,
    pub script: Script,
    /// Starts the guided walk by itself, and again whenever none runs and no
    /// finger has touched the panel for a while.
    pub again: bool,
    pub trial: Trial,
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
    let picture = if o.turn != 0.0 { [rig.panel.size[1], rig.panel.size[0]] } else { rig.panel.size };
    let refresh = rig.panel.refresh().as_secs_f32();
    let board = Board::new(&mut rig.heap, picture)?;
    let name = Device::name().unwrap_or_else(|| "VideoCore IV".into());
    let device = Device { held: rig.heap.used(), refresh: 1.0 / refresh };
    let (watch, first) = Watch::new(dir, &show.trial, &name, device)?;
    first.into_iter().for_each(|(hand, n)| hand(&mut o, n));
    let Rig { v3d, heap, panel } = &mut rig;
    let (v3d, map) = (&*v3d, &heap.map);
    let targets: Vec<Target> = (0..panel.pages.len()).map(|n| panel.target(n)).collect();
    let start = Instant::now();

    let done = std::thread::scope(|scope| {
        let (to_bin, bins) = channel::<Vec<List>>();
        let (to_render, renders) = channel::<Work>();
        let (free, freed) = channel::<(usize, Took, Vec<u8>)>();
        let (binned, from_bin) = channel::<(f32, u32)>();
        let (alive, pulse) = channel::<()>();
        let (note, notes) = channel::<Note>();
        let (reply, replies) = channel::<Reply>();
        let watcher = scope.spawn(move || serve(watch, board, map, picture, notes, reply));
        for slot in 0..frames.len() {
            let _ = free.send((slot, Took::default(), Vec::new()));
        }
        let binner = scope.spawn(move || -> io::Result<()> {
            for lists in bins {
                v3d.clear_caches();
                let start = Instant::now();
                for list in lists {
                    v3d.wait_room(LIMIT)?;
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
                for (n, list) in work.lists.iter().enumerate() {
                    let start = Instant::now();
                    // The view reads the pictures that are in memory now.
                    v3d.clear_pictures();
                    let next = v3d.frames().wrapping_add(1);
                    v3d.run(1, list[1].start, list[1].end);
                    v3d.wait_frame(next, LIMIT)?;
                    took.each[n] = start.elapsed().as_secs_f32() * 1e3;
                }
                (took.bin, took.room) = from_bin.recv().unwrap_or_default();
                drop(work.scene);
                let greys = panel.greys(work.page, frame);
                panel.flip_after(work.page, work.pace)?;
                took.shown = panel.shown();
                let _ = alive.send(());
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
            // What the frame in each slot was built with, and the panel to show.
            let mut built_with = vec![(Counts::default(), 0.0f32, 0.0f32, 0.0f32); show.frames];
            let mut shown: Option<Shown> = None;
            let mut touches = 0;
            while start.elapsed().as_secs_f32() < show.seconds && !touch::stopped() && !leave {
                let waiting = Instant::now();
                let Ok((slot, mut took, greys)) = freed.recv() else { break };
                let waited = waiting.elapsed().as_secs_f32() * 1e3;
                for Reply { orders, shown: new } in replies.try_iter() {
                    orders.into_iter().for_each(|(hand, n)| hand(&mut o, n));
                    shown = new.unwrap_or(shown);
                }
                // Even steps of time for even steps on the panel.
                let now = start.elapsed().as_secs_f32();
                let pace = (1.0 / (refresh * o.rate.max(1) as f32)).round().max(1.0);
                let step = refresh * pace;
                if let Some(at) = show.trial.load.iter().rev().find(|l| now >= l[0]) {
                    o.load = [at[1], at[2]];
                }
                let late = now - clock - step;
                let dt = if late.abs() < 2.5 * step { step } else { (now - clock).clamp(0.001, 0.1) };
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
                    input.ask("tour");
                    // The state that says so is a tick behind, and a second one would end it.
                    untouched = AGAIN - 5.0;
                }
                if down.len() >= FINGERS && touches < FINGERS {
                    let _ = note.send(Note::Toggle);
                }
                touches = down.len();
                let (step, spent) = game.next(dt, input, down, o.load[1])?;
                leave = step.leave;
                let starts = !touring && step.state.touring();
                touring = step.state.touring();
                if let Some(change) = step.hud {
                    world.hud.update(map, change);
                }
                let page = count % targets.len();
                let building = Instant::now();
                world.meter.meter(dt, greys.into_iter());
                let target = Target { multisample: o.multisample, ..targets[page] };
                let built = world.build(map, &mut frames[slot], target, &step.state, dt, shown.as_ref(), &o)?;
                // The frame that left this slot is the one that was timed.
                let with = (built.counts, spent, building.elapsed().as_secs_f32() * 1e3, waited);
                let (counts, game_took, build_took, wait_took) = std::mem::replace(&mut built_with[slot], with);
                (took.game, took.build, took.wait) = (game_took, build_took, wait_took);
                if show.again && starts {
                    world.home = Some(world.here);
                }
                part.triangles += counts.triangles;
                count += 1;
                if counts.count > 0 {
                    part.frames += 1;
                    part.room = if part.frames == 1 { took.room } else { part.room.min(took.room) };
                    part.add(took, &counts);
                    let _ = note.send(Note::Frame(start.elapsed().as_micros() as u64, took, counts));
                }
                if now - from > PART {
                    part.detail = o.detail;
                    part.lent = world.city.report()[2] - lent;
                    lent += part.lent;
                    part.show(from, now - from);
                    (part, from) = (Part::default(), now);
                }
                if to_bin.send(built.lists.iter().map(|l| l[0]).collect()).is_err() || to_render.send(Work { slot, page, pace: pace as u32, lists: built.lists, scene: built.scene }).is_err() {
                    break;
                }
            }
            println!("{count} frames, {:.1} fps, {:?} cells made, bytes read, pictures from the next cell", count as f32 / start.elapsed().as_secs_f32(), world.city.report());
            Ok(())
        };
        let made = make();
        drop((to_bin, to_render, note));
        binner.join().unwrap()?;
        watcher.join().unwrap()?;
        renderer.join().unwrap()?;
        made
    });
    rig.kept(done)
}
