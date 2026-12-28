//! EdinburghRT's own game, `out/edinburgh/walk.js`, and its HUD, `hud.js`, in
//! QuickJS on a thread of their own: the traveller, the cars, the crowd, the
//! camera and the weather, and the controls (`walk/hud.tsx` of EdinburghRT).
use super::ground::Ground;
use crate::{
    three::js::floats,
    ui::{Change, Down, Ui, SCREEN},
};
use rquickjs::{CatchResultExt, Function, Object, TypedArray};
use std::{
    cell::{Cell, RefCell},
    io,
    rc::Rc,
    sync::{Arc, Condvar, Mutex},
};

/// Buttons of a pad, as `vita/aot/game.ts` reads them, for what a script presses;
/// the second meaning is the one with `RUN`.
pub mod button {
    pub const NEXT: u32 = 32;
    pub const LAMPS: u32 = 256;
    pub const RUN: u32 = 512;
    pub const NIGHT: u32 = 4096;
    /// Behind the traveller, or a red car.
    pub const VIEW: u32 = 8192;
    pub const TOUR: u32 = 16384;
    /// The weather, or the cars' headlights.
    pub const WEATHER: u32 = 32768;
}
pub const PEOPLE: usize = 16;
const PACKET: usize = 146;
const LIGHT: usize = 19;

#[derive(Clone, Copy)]
pub struct Car {
    pub at: [f32; 3],
    /// Yaw, pitch and roll.
    pub turn: [f32; 3],
    pub wheel: f32,
    pub braking: bool,
    pub steer: f32,
}
#[derive(Clone, Copy)]
pub struct Walker {
    pub at: [f32; 3],
    pub yaw: f32,
    pub cycle: f32,
    /// How far the umbrella is up.
    pub canopy: f32,
}
/// What the game hands to a renderer: `vita/aot/game.ts` and `game.ts`.
#[derive(Clone)]
pub struct State {
    pub s: [f32; PACKET],
    pub light: [f32; LIGHT],
}
impl Default for State {
    fn default() -> Self {
        Self { s: [0.0; PACKET], light: [0.0; LIGHT] }
    }
}
impl State {
    fn three(&self, at: usize) -> [f32; 3] {
        [self.s[at], self.s[at + 1], self.s[at + 2]]
    }
    pub fn eye(&self) -> [f32; 3] {
        self.three(0)
    }
    pub fn yaw(&self) -> f32 {
        self.s[3]
    }
    pub fn pitch(&self) -> f32 {
        self.s[4]
    }
    /// Degrees from the bottom of the picture to its top.
    pub fn lens(&self) -> f32 {
        self.s[5]
    }
    pub fn hero(&self) -> Hero {
        let s = &self.s;
        Hero { at: self.three(6), yaw: s[9], speed: s[10], cycle: s[11], seconds: s[12], turn: s[13], facing: s[14] }
    }
    pub fn hour(&self) -> f32 {
        self.s[16]
    }
    pub fn rain(&self) -> f32 {
        self.s[17]
    }
    pub fn wet(&self) -> f32 {
        self.s[18]
    }
    /// Power of the street's lamps and of the arcade's.
    pub fn lamps(&self) -> [f32; 2] {
        [self.s[20], self.s[21]]
    }
    pub fn seconds(&self) -> f32 {
        self.s[22]
    }
    pub fn touring(&self) -> bool {
        self.s[23] >= 0.0
    }
    pub fn beams(&self) -> bool {
        self.s[25] > 0.5
    }
    /// To the sun.
    pub fn sun(&self) -> [f32; 3] {
        self.three(27)
    }
    pub fn car(&self, n: usize) -> Car {
        let k = 32 + n * 8;
        Car { at: self.three(k), turn: self.three(k + 3), wheel: self.s[k + 6], braking: self.s[k + 7] > 0.0, steer: self.s[144 + n] }
    }
    pub fn walker(&self, n: usize) -> Walker {
        let k = 48 + n * 6;
        Walker { at: self.three(k), yaw: self.s[k + 3], cycle: self.s[k + 4], canopy: self.s[k + 5] }
    }
}
#[derive(Clone, Copy)]
pub struct Hero {
    pub at: [f32; 3],
    pub yaw: f32,
    pub speed: f32,
    pub cycle: f32,
    pub seconds: f32,
    pub turn: f32,
    pub facing: f32,
}

/// What a script presses, beside the fingers on the panel.
#[derive(Clone, Copy, Default, Debug)]
pub struct Input {
    pub buttons: u32,
    /// Walk right and back, look right and down, each -1 to 1.
    pub sticks: [f32; 4],
    /// Starts over at this stop, counted from 1.
    pub jump: u32,
}

/// What a tick leaves.
pub struct Step {
    pub state: State,
    /// The HUD, if it looks different.
    pub hud: Option<Change>,
    /// Somebody pressed Exit.
    pub leave: bool,
}
pub struct Game {
    ui: Ui,
    state: Rc<RefCell<State>>,
    leave: Rc<Cell<bool>>,
}
fn fault(what: &str, error: impl std::fmt::Display) -> io::Error {
    io::Error::other(format!("{what}: {error}"))
}
impl Game {
    /// Without `controls` nothing lies over the picture.
    pub fn new(dir: &str, ground: Arc<Ground>, controls: bool) -> io::Result<Self> {
        let [walk, hud] = ["walk.js", "hud.js"].map(|name| std::fs::read_to_string(format!("{dir}/{name}")));
        // Without the HUD's script nothing else would be there to call each frame.
        let source = walk? + "\n" + &if controls { hud? } else { "globalThis.frame = () => {};".into() };
        let pak = std::fs::read(format!("{dir}/hud.pak"))?;
        let mut ui = Ui::new(SCREEN)?;
        let (state, leave) = (Rc::new(RefCell::new(State::default())), Rc::new(Cell::new(false)));
        ui.guest().with(|ctx| {
            let run = || -> rquickjs::Result<()> {
                let host = Object::new(ctx.clone())?;
                let floor = ground.clone();
                host.set("elevation", Function::new(ctx.clone(), move |x: f64, y: f64| floor.elevation(x as f32, y as f32) as f64)?)?;
                host.set("inside", Function::new(ctx.clone(), move |x: f64, y: f64, r: f64| ground.inside(x as f32, y as f32, r as f32))?)?;
                let to = state.clone();
                host.set(
                    "emit",
                    Function::new(ctx.clone(), move |s: TypedArray<f32>, light: TypedArray<f32>| {
                        let to = &mut *to.borrow_mut();
                        to.s.copy_from_slice(floats(&s));
                        to.light.copy_from_slice(floats(&light));
                    })?,
                )?;
                let to = leave.clone();
                host.set("leave", Function::new(ctx.clone(), move || to.set(true))?)?;
                ctx.globals().set("host", host)
            };
            run().catch(&ctx).map_err(|e| fault("the walk's host", e))
        })?;
        ui.boot("walk", &source, &pak)?;
        Ok(Self { ui, state, leave })
    }
    /// Sets a picture up: `photo` of `scenes/edinburgh/game.ts` reads the text.
    pub fn photo(&self, text: &str) -> io::Result<()> {
        self.ui.guest().with(|ctx| {
            let run = || -> rquickjs::Result<()> { ctx.globals().get::<_, Function>("photo")?.call((text,)) };
            run().catch(&ctx).map_err(|e| fault("the photo", e))
        })
    }
    pub fn tick(&mut self, dt: f32, input: Input, down: &Down) -> io::Result<Step> {
        // The thumbs first. The walk has no use for the fingers beside the HUD.
        let (hud, _) = self.ui.frame(down)?;
        let [lx, ly, rx, ry] = input.sticks;
        self.ui.guest().with(|ctx| {
            let run = || -> rquickjs::Result<()> { ctx.globals().get::<_, Function>("tick")?.call((dt, input.buttons, lx, ly, rx, ry, input.jump)) };
            run().catch(&ctx).map_err(|e| fault("the walk", e))
        })?;
        Ok(Step { state: self.state.borrow().clone(), hud, leave: self.leave.get() })
    }
}

/// The game on its thread, a tick ahead of the picture: `next` takes the state
/// that is ready and starts the one after it.
pub struct Ahead {
    shared: Arc<(Mutex<Shared>, Condvar)>,
    worker: Option<std::thread::JoinHandle<()>>,
}
#[derive(Default)]
struct Shared {
    /// The step, what is pressed and touched, and milliseconds of nothing after it.
    ask: Option<(f32, Input, Down, f32)>,
    done: Option<io::Result<Step>>,
    over: bool,
    /// Milliseconds the last tick took.
    took: f32,
}
impl Ahead {
    pub fn new(dir: &str, ground: Arc<Ground>, controls: bool) -> Self {
        let first = (1.0 / 30.0, Input { jump: 1, ..Default::default() }, Down::new(), 0.0);
        let shared = Arc::new((Mutex::new(Shared { ask: Some(first), ..Default::default() }), Condvar::new()));
        let (theirs, dir) = (shared.clone(), dir.to_string());
        // QuickJS wants more stack than a thread gets by default.
        let worker = std::thread::Builder::new()
            .name("game".into())
            .stack_size(4 << 20)
            .spawn(move || {
                let (lock, bell) = &*theirs;
                let mut game = Game::new(&dir, ground, controls);
                loop {
                    let mut shared = lock.lock().unwrap();
                    while shared.ask.is_none() && !shared.over {
                        shared = bell.wait(shared).unwrap();
                    }
                    if shared.over {
                        return;
                    }
                    let (dt, input, down, idle) = shared.ask.take().unwrap();
                    drop(shared);
                    let start = std::time::Instant::now();
                    let made = match &mut game {
                        Ok(game) => game.tick(dt, input, &down),
                        Err(error) => Err(io::Error::other(error.to_string())),
                    };
                    let busy = std::time::Instant::now();
                    while busy.elapsed().as_secs_f32() * 1e3 < idle {
                        std::hint::spin_loop();
                    }
                    let mut shared = lock.lock().unwrap();
                    shared.took = start.elapsed().as_secs_f32() * 1e3;
                    shared.done = Some(made);
                    bell.notify_all();
                }
            })
            .expect("a thread");
        Self { shared, worker: Some(worker) }
    }
    /// What the last input made of the game, and milliseconds it took to make.
    /// `idle` milliseconds of nothing are done with the next.
    pub fn next(&self, dt: f32, input: Input, down: Down, idle: f32) -> io::Result<(Step, f32)> {
        let (lock, bell) = &*self.shared;
        let mut shared = lock.lock().unwrap();
        while shared.done.is_none() {
            shared = bell.wait(shared).unwrap();
        }
        let step = shared.done.take().unwrap()?;
        shared.ask = Some((dt, input, down, idle));
        bell.notify_all();
        Ok((step, shared.took))
    }
}
impl Drop for Ahead {
    fn drop(&mut self) {
        let (lock, bell) = &*self.shared;
        lock.lock().unwrap().over = true;
        bell.notify_all();
        let _ = self.worker.take().map(|w| w.join());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// Needs the files the cooks write into `out/edinburgh`.
    fn game(controls: bool) -> Option<Game> {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/out/edinburgh");
        let Ok(ground) = Ground::load(dir) else {
            println!("no cooked files: skipped");
            return None;
        };
        let mut game = Game::new(dir, Arc::new(ground), controls).unwrap();
        game.tick(DT, Input { jump: 1, ..Default::default() }, &Down::new()).unwrap();
        Some(game)
    }
    const DT: f32 = 1.0 / 30.0;
    #[test]
    fn the_guided_walk_moves_through_the_street() {
        let Some(mut game) = game(false) else { return };
        let mut tick = |buttons| {
            let step = game.tick(DT, Input { buttons, ..Default::default() }, &Down::new()).unwrap();
            assert!(step.hud.is_none_or(|h| h.corners.is_empty()));
            step.state
        };
        let start = tick(0);
        tick(button::TOUR);
        let clock = std::time::Instant::now();
        let (mut wettest, mut far) = (0.0f32, 0.0f32);
        for _ in 0..56 * 30 {
            let now = tick(0);
            wettest = wettest.max(now.wet());
            far = far.max((now.eye()[0] - start.eye()[0]).hypot(now.eye()[1] - start.eye()[1]));
            assert!((70.0..110.0).contains(&now.eye()[2]) && (30.0..80.0).contains(&now.lens()));
        }
        println!("{:.3} ms a tick", clock.elapsed().as_secs_f32() * 1e3 / (56.0 * 30.0));
        assert!(wettest > 0.99 && far > 25.0, "{wettest} {far}");
    }
    #[test]
    fn fingers_on_the_hud_walk_look_and_press() {
        let Some(mut game) = game(true) else { return };
        let mut hud = 0;
        let mut frames = |n: usize, down: &[(u32, [f32; 2])]| {
            let mut last = None;
            for _ in 0..n {
                let step = game.tick(DT, Input::default(), &down.to_vec()).unwrap();
                hud += step.hud.is_some() as usize;
                last = Some(step);
            }
            last.unwrap()
        };
        let still = frames(20, &[]).state;
        // The middles of the sticks: walk/hud.tsx.
        let (left, right) = ([75.0 / 640.0, 270.0 / 360.0], [1.0 - 75.0 / 640.0, 270.0 / 360.0]);
        let up = [left[0], left[1] - 0.1];
        let walked = frames(30, &[(7, up)]).state;
        assert!((walked.hero().at[0] - still.hero().at[0]).hypot(walked.hero().at[1] - still.hero().at[1]) > 0.5);
        let turned = frames(30, &[(7, left), (8, [right[0] + 0.06, right[1]])]).state;
        assert!((turned.yaw() - walked.yaw()).abs() > 0.3, "{} {}", walked.yaw(), turned.yaw());
        // A finger that comes down beside the sticks moves nothing.
        let rest = frames(60, &[]).state;
        let beside = frames(30, &[(9, [0.45, 0.45])]).state;
        assert!((beside.yaw() - rest.yaw()).abs() < 0.02 && !frames(1, &[]).leave);
        // Exit is in the corner, and acts when the finger lifts.
        assert!(!frames(2, &[(10, [0.05, 0.09])]).leave);
        assert!(frames(2, &[]).leave);
        assert!(hud < 100, "a HUD at rest is drawn again {hud} times");
    }
}
