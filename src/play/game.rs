//! EdinburghRT's own game, `out/edinburgh/game.js`, in QuickJS on a thread of
//! its own: the traveller, the cars, the crowd, the camera and the weather.
use super::ground::Ground;
use crate::three::js::floats;
use rquickjs::{CatchResultExt, Context, Function, Object, Runtime, TypedArray, Value};
use std::{
    cell::RefCell,
    io,
    rc::Rc,
    sync::{Arc, Condvar, Mutex},
};

/// Buttons of a pad, as `vita/aot/game.ts` reads them; the second meaning is
/// the one with `RUN`. Not all of them have a place on the panel.
#[allow(dead_code)]
pub mod button {
    pub const PAUSE: u32 = 8;
    pub const NEARER: u32 = 16;
    pub const NEXT: u32 = 32;
    pub const FARTHER: u32 = 64;
    pub const PREVIOUS: u32 = 128;
    pub const LAMPS: u32 = 256;
    pub const RUN: u32 = 512;
    pub const NIGHT: u32 = 4096;
    /// Behind the traveller, or a red car.
    pub const VIEW: u32 = 8192;
    pub const TOUR: u32 = 16384;
    /// The weather, or the cars' headlights.
    pub const WEATHER: u32 = 32768;
    pub const START: u32 = 65536;
    /// How far the camera stands.
    pub const DISTANCE: u32 = 131072;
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
    /// The stop the walk last started from.
    pub fn stop(&self) -> usize {
        self.s[24] as usize
    }
    pub fn night(&self) -> bool {
        self.sun()[2] < 0.0
    }
    pub fn touring(&self) -> bool {
        self.s[23] > 0.0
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

#[derive(Clone, Copy, Default, Debug)]
pub struct Input {
    pub buttons: u32,
    /// Walk right and back, look right and down, each -1 to 1.
    pub sticks: [f32; 4],
    /// Starts over at this stop, counted from 1.
    pub jump: u32,
}

pub struct Game {
    context: Context,
    _runtime: Runtime,
    state: Rc<RefCell<State>>,
}
fn fault(what: &str, error: impl std::fmt::Display) -> io::Error {
    io::Error::other(format!("{what}: {error}"))
}
impl Game {
    pub fn new(dir: &str, ground: Arc<Ground>) -> io::Result<Self> {
        let runtime = Runtime::new().map_err(|e| fault("QuickJS", e))?;
        runtime.set_max_stack_size(1 << 20);
        runtime.set_gc_threshold(4 << 20);
        let context = Context::full(&runtime).map_err(|e| fault("QuickJS", e))?;
        let state = Rc::new(RefCell::new(State::default()));
        let source = std::fs::read(format!("{dir}/game.js"))?;
        context.with(|ctx| {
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
                ctx.globals().set("host", host)?;
                ctx.eval::<Value, _>(source)?;
                Ok(())
            };
            run().catch(&ctx).map_err(|e| fault("game.js", e))
        })?;
        Ok(Self { context, _runtime: runtime, state })
    }
    pub fn tick(&self, dt: f32, input: Input) -> io::Result<State> {
        self.context.with(|ctx| {
            let run = || -> rquickjs::Result<()> {
                let f: Function = ctx.globals().get("tick")?;
                let [lx, ly, rx, ry] = input.sticks;
                f.call((dt, input.buttons, lx, ly, rx, ry, input.jump))
            };
            run().catch(&ctx).map_err(|e| fault("tick", e))
        })?;
        Ok(self.state.borrow().clone())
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
    ask: Option<(f32, Input)>,
    done: Option<io::Result<State>>,
    over: bool,
    /// Milliseconds the last tick took.
    took: f32,
}
impl Ahead {
    pub fn new(dir: &str, ground: Arc<Ground>) -> Self {
        let shared = Arc::new((Mutex::new(Shared { ask: Some((1.0 / 30.0, Input { jump: 1, ..Default::default() })), ..Default::default() }), Condvar::new()));
        let (theirs, dir) = (shared.clone(), dir.to_string());
        // QuickJS wants more stack than a thread gets by default.
        let worker = std::thread::Builder::new()
            .name("game".into())
            .stack_size(4 << 20)
            .spawn(move || {
                let (lock, bell) = &*theirs;
                let game = Game::new(&dir, ground);
                loop {
                    let mut shared = lock.lock().unwrap();
                    while shared.ask.is_none() && !shared.over {
                        shared = bell.wait(shared).unwrap();
                    }
                    if shared.over {
                        return;
                    }
                    let (dt, input) = shared.ask.take().unwrap();
                    drop(shared);
                    let start = std::time::Instant::now();
                    let made = match &game {
                        Ok(game) => game.tick(dt, input),
                        Err(error) => Err(io::Error::other(error.to_string())),
                    };
                    let mut shared = lock.lock().unwrap();
                    shared.took = start.elapsed().as_secs_f32() * 1e3;
                    shared.done = Some(made);
                    bell.notify_all();
                }
            })
            .expect("a thread");
        Self { shared, worker: Some(worker) }
    }
    /// The state after the last input, and milliseconds it took to make.
    pub fn next(&self, dt: f32, input: Input) -> io::Result<(State, f32)> {
        let (lock, bell) = &*self.shared;
        let mut shared = lock.lock().unwrap();
        while shared.done.is_none() {
            shared = bell.wait(shared).unwrap();
        }
        let state = shared.done.take().unwrap()?;
        shared.ask = Some((dt, input));
        bell.notify_all();
        Ok((state, shared.took))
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
    #[test]
    fn the_guided_walk_moves_through_the_street() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/out/edinburgh");
        let Ok(ground) = Ground::load(dir) else { return println!("no cooked files: skipped") };
        let game = Game::new(dir, Arc::new(ground)).unwrap();
        let start = game.tick(1.0 / 30.0, Input { jump: 1, ..Default::default() }).unwrap();
        game.tick(1.0 / 30.0, Input { buttons: button::TOUR, ..Default::default() }).unwrap();
        let clock = std::time::Instant::now();
        let (mut wettest, mut far) = (0.0f32, 0.0f32);
        for _ in 0..56 * 30 {
            let now = game.tick(1.0 / 30.0, Input::default()).unwrap();
            wettest = wettest.max(now.wet());
            far = far.max((now.eye()[0] - start.eye()[0]).hypot(now.eye()[1] - start.eye()[1]));
            assert!((70.0..110.0).contains(&now.eye()[2]) && (30.0..80.0).contains(&now.lens()));
        }
        println!("{:.3} ms a tick", clock.elapsed().as_secs_f32() * 1e3 / (56.0 * 30.0));
        assert!(wettest > 0.99 && far > 25.0, "{wettest} {far}");
    }
}
