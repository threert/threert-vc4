//! A HUD of components over a scene: `ui.components` of ThreeRT. A script makes
//! the tree with PocketJS, which lays it out and leaves a draw list; `sheet` makes
//! triangles of that list, and `Overlay` draws them last in the scene's own frame.
//! The fingers are divided: **what the HUD painted takes a finger, for as long as
//! it is down, and the scene gets all the others.**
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
use rquickjs::{CatchResultExt, Function, Object};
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

/// Fingers that are down: the number each has until it lifts, and where, in 0..1
/// of the picture.
pub type Down = Vec<(u32, [f32; 2])>;

/// A script with a HUD, on the thread that made it.
pub struct Ui {
    program: UiProgram,
    guest: Rc<Guest>,
    sheet: Rc<RefCell<Sheet>>,
    screen: Screen,
    /// The fingers that were down in the last frame, and whether they are the HUD's.
    fingers: Vec<(u32, bool)>,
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
            Ok(Self { program, guest: Rc::new(Guest::new()?), sheet, screen, fingers: Vec::new() })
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
    /// Whether the HUD has painted something at this place.
    fn paints(&self, [x, y]: [f32; 2]) -> io::Result<bool> {
        self.guest.with(|ctx| {
            let run = || -> rquickjs::Result<i32> { ctx.globals().get::<_, Object>("ui")?.get::<_, Function>("hitTest")?.call((x, y)) };
            run().catch(&ctx).map(|node| node != 0).map_err(|e| fault("ui.hitTest", e))
        })
    }
    /// One frame of the HUD. Returns its picture if that is another one than
    /// before, and the fingers that are not the HUD's.
    pub fn frame(&mut self, down: &[(u32, [f32; 2])]) -> io::Result<(Option<Change>, Down)> {
        let [w, h] = self.screen.logical.map(|n| n as f32);
        let (mut input, mut rest, mut fingers) = (InputFrameBuilder::new(), Down::new(), Vec::new());
        for &(id, [x, y]) in down {
            let at = [x * w, y * h];
            let ours = match self.fingers.iter().find(|f| f.0 == id) {
                Some(&(_, ours)) => ours,
                None => self.paints(at)?,
            };
            fingers.push((id, ours));
            if ours {
                input.contacts.push(Contact { surface: 0, id, x: at[0], y: at[1], cancelled: false });
            } else {
                rest.push((id, [x, y]));
            }
        }
        self.fingers = fingers;
        self.program.set_input(input);
        self.program.advance().and_then(|()| self.program.present()).map_err(|e| fault("a frame of the HUD", e))?;
        Ok((self.sheet.borrow_mut().change(), rest))
    }
}

const STRIDE: usize = size_of::<Corner>();
fn write(arena: &mut Arena, corners: &[Corner]) -> io::Result<u32> {
    arena.write(unsafe { std::slice::from_raw_parts(corners.as_ptr().cast::<u8>(), size_of_val(corners)) }, 16)
}
/// A whole picture over the others, with the program and the texture of a HUD: where in the view that is, in shares of it from
/// its top left corner, and how large. `turn` as in `Overlay`.
pub fn plate(pass: &mut Pass, arena: &mut Arena, material: &Material, env: &Env, at: [f32; 2], size: [f32; 2], turn: f32) -> io::Result<()> {
    let corners = [[0, 0], [1, 0], [0, 1], [0, 1], [1, 0], [1, 1]].map(|corner: [i16; 2]| {
        let [x, y] = std::array::from_fn(|k| (at[k] + corner[k] as f32 * size[k]) * 2.0 - 1.0);
        Corner { at: if turn != 0.0 { [-y * turn, -x * turn, 0.0] } else { [x, -y, 0.0] }, uv: corner.map(|c| c * i16::MAX), tint: [255; 4] }
    });
    pass.config(gpu::ALWAYS | gpu::FRONT | gpu::BACK);
    let vertices = write(arena, &corners)?;
    pass.draw(arena, material, env, &Mesh { vertices, stride: STRIDE as u32, count: 6, last: 5, ..Default::default() })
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
        let vertices = write(arena, corners)?;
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
