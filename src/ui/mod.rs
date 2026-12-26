//! A HUD of components over a scene: `ui.components` of ThreeRT. A script makes
//! the tree with PocketJS, which lays it out, gives it the fingers on the panel
//! and leaves a draw list; `sheet` makes triangles of that list, and `Overlay`
//! draws them last in the scene's own frame.
mod sheet;

use crate::{
    bundle::Material,
    gpu::{self, Arena, Env, Mesh, Pass},
    mem::{Heap, Mapping},
    texture::{self, Format, Sampler},
};
use pocket_drivers::{Contact, DeviceTarget, DisplayDescriptor, DisplayError, DisplayOutput, DisplayRole, InputFrameBuilder, PixelFormat, Rect, Target, TargetOwnership, VsyncSource};
use pocket_mod::Guest;
use pocket_ui_surface::{embedded_profile, ProgramConfig, UiProgram};
pub use sheet::Change;
use sheet::{Corner, Shared, Sheet, SIZE};
use std::{cell::RefCell, io, rc::Rc, sync::Once};

/// The picture a HUD is laid out on.
#[derive(Clone, Copy, Debug)]
pub struct Screen {
    pub logical: [u32; 2],
    /// Pixels to a logical one: letters and icons have as many.
    pub density: u32,
    pub hz: u32,
}
/// `hosts/videocore` of ThreeRT.
pub const SCREEN: Screen = Screen { logical: [640, 360], density: 2, hz: 30 };
/// The id a bundle for this host is compiled for.
const HOST: &str = "videocore";
const HEAP: usize = 64 << 20;

fn fault(what: &str, error: impl std::fmt::Display) -> io::Error {
    io::Error::other(format!("{what}: {error}"))
}

/// What PocketJS and the script write to a console.
struct Console;
impl log::Log for Console {
    fn enabled(&self, m: &log::Metadata) -> bool {
        m.level() <= log::Level::Info
    }
    fn log(&self, r: &log::Record) {
        if self.enabled(r.metadata()) {
            println!("{}", r.args());
        }
    }
    fn flush(&self) {}
}
fn console() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let _ = log::set_logger(&Console);
        log::set_max_level(log::LevelFilter::Info);
    });
}

/// The frame a HUD is drawn into is not PocketJS's: it only learns its size.
struct Frame([u32; 2]);
impl DisplayOutput for Frame {
    type Token = ();
    fn descriptor(&self) -> DisplayDescriptor {
        let [w, h] = self.0;
        DisplayDescriptor::new(DisplayRole::Primary, w, h, PixelFormat::Rgba8888, w as usize * 4, TargetOwnership::DeviceOwned)
    }
    fn acquire(&mut self, region: Rect) -> Result<Target<'_>, DisplayError> {
        Ok(Target::DeviceOwned(DeviceTarget::new(1, region, PixelFormat::Rgba8888)))
    }
    fn flush(&mut self, _: &[Rect]) -> Result<(), DisplayError> {
        Ok(())
    }
    fn wait(&mut self, _: ()) -> Result<(), DisplayError> {
        Ok(())
    }
    fn vsync(&mut self) -> VsyncSource {
        VsyncSource::None
    }
}

/// A script with a HUD, on the thread that made it.
pub struct Ui {
    program: UiProgram,
    guest: Rc<Guest>,
    sheet: Rc<RefCell<Sheet>>,
    screen: Screen,
}
impl Ui {
    pub fn new(screen: Screen) -> io::Result<Self> {
        console();
        let (profile, profile_hash) = embedded_profile(HOST, screen.logical, screen.density, screen.hz);
        let make = || -> anyhow::Result<Self> {
            let mut program = UiProgram::new(ProgramConfig { profile, profile_hash, tick_hz: screen.hz, host_abi: pocket_spec::BINDING_GENERATION, logical: screen.logical, heap_limit: HEAP, frame_buffer_budget: 16 << 20 })?;
            let sheet = Rc::new(RefCell::new(Sheet::new()));
            let renderer = program.add_renderer(Shared(sheet.clone()))?;
            program.add_display(Frame(screen.logical.map(|n| n * screen.density)), renderer)?;
            Ok(Self { program, guest: Rc::new(Guest::new()?), sheet, screen })
        };
        make().map_err(|e| fault("PocketJS", e))
    }
    /// The script's realm. What it finds in it goes there before `boot`.
    pub fn guest(&self) -> &Guest {
        &self.guest
    }
    /// Runs a compiled app: its script, and its fonts and styles.
    pub fn boot(&mut self, name: &str, source: &str, pak: &[u8]) -> io::Result<()> {
        self.program.boot(self.guest.clone(), name, source, pak).map_err(|e| fault(name, e))
    }
    /// One frame of the script with the fingers that are down, in 0..1 of the
    /// picture. Returns the HUD if it is another one than before.
    pub fn frame(&mut self, fingers: &[(u32, [f32; 2])]) -> io::Result<Option<Change>> {
        let mut input = InputFrameBuilder::new();
        let [w, h] = self.screen.logical.map(|n| n as f32);
        input.contacts = fingers.iter().map(|&(id, [x, y])| Contact { surface: 0, id, x: x * w, y: y * h, cancelled: false }).collect();
        self.program.set_input(input);
        self.program.advance().and_then(|()| self.program.present()).map_err(|e| fault("a frame of the script", e))?;
        Ok(self.sheet.borrow_mut().change())
    }
}

/// The HUD on the thread that writes the frames.
pub struct Overlay {
    picture: crate::mem::Block,
    screen: Screen,
    turn: f32,
    change: Change,
}
impl Overlay {
    /// `turn` as in `Camera`: the panel stands, and the picture lies on it.
    pub fn new(heap: &mut Heap, screen: Screen, turn: f32) -> io::Result<Self> {
        Ok(Self { picture: heap.alloc(SIZE[0] * SIZE[1] * 4, 4096)?, screen, turn, change: Change::default() })
    }
    /// For the sampler of the program that draws it: `HUD` in ThreeRT's
    /// console/vc4/materials.ts.
    pub fn texture(&self) -> [u32; 3] {
        texture::config(Format::Rgba8888, SIZE.map(|n| n as u32), 1, self.picture.bus, Sampler { wrap: [1, 1], bilinear: true, ..Default::default() })
    }
    /// Takes over what `Ui::frame` returned.
    pub fn update(&mut self, map: &Mapping, mut change: Change) {
        for (tile, bytes) in change.patches.drain(..) {
            map.copy(self.picture.offset + tile * 4096, &bytes[..]);
        }
        let [w, h] = self.screen.logical.map(|n| n as f32);
        for c in &mut change.corners {
            let [x, y] = [c.at[0] / w * 2.0 - 1.0, c.at[1] / h * 2.0 - 1.0];
            c.at = if self.turn != 0.0 { [-y * self.turn, -x * self.turn, 0.0] } else { [x, -y, 0.0] };
        }
        self.change = change;
    }
    /// The pixels of the panel that a rectangle in logical ones covers.
    fn window(&self, [x, y]: [[i32; 2]; 2], size: [u32; 2]) -> [[u32; 2]; 2] {
        let scale = |[a, b]: [i32; 2], most: u32| [a, b].map(|n| (n * self.screen.density as i32).clamp(0, most as i32) as u32);
        let back = |[a, b]: [u32; 2], most: u32| [most - b, most - a];
        match self.turn {
            // The panel's right edge is the picture's top.
            t if t > 0.0 => [back(scale(y, size[0]), size[0]), scale(x, size[1])],
            t if t < 0.0 => [scale(y, size[0]), back(scale(x, size[1]), size[1])],
            _ => [scale(x, size[0]), scale(y, size[1])],
        }
    }
    pub fn draw(&self, pass: &mut Pass, arena: &mut Arena, material: &Material, env: &Env) -> io::Result<()> {
        let Change { corners, parts, .. } = &self.change;
        if corners.is_empty() {
            return Ok(());
        }
        const STRIDE: usize = size_of::<Corner>();
        let bytes = unsafe { std::slice::from_raw_parts(corners.as_ptr().cast::<u8>(), corners.len() * STRIDE) };
        let vertices = arena.write(bytes, 16)?;
        pass.config(gpu::ALWAYS | gpu::FRONT | gpu::BACK);
        for part in parts {
            let [x, y] = self.window(part.clip, pass.target.size);
            if x[0] >= x[1] || y[0] >= y[1] {
                continue;
            }
            pass.clip([x, y]);
            pass.draw(arena, material, env, &Mesh { vertices: vertices + (part.first * STRIDE) as u32, stride: STRIDE as u32, count: part.count as u32, last: part.count as u32 - 1, ..Default::default() })?;
        }
        pass.clip(pass.target.window);
        Ok(())
    }
}
