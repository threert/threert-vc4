//! What goes over the picture beside the HUD: the panel of statistics, and a
//! load of nothing to try the controller with.
use super::{
    paint::{Corner, Paint},
    stats::Shown,
};
use crate::gpu::{self, Arena, Pass};
use std::io;

/// The picture's size that places are in.
const SIZE: [f32; 2] = [1280.0, 720.0];

/// A texture from edge to edge on `size` pixels from `at`.
fn quad([x, y]: [f32; 2], [w, h]: [f32; 2], turn: f32, tint: [u8; 4]) -> [Corner; 4] {
    [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0f32]].map(|corner| {
        let (x, y) = ((x + corner[0] * w) / SIZE[0] * 2.0 - 1.0, (y + corner[1] * h) / SIZE[1] * 2.0 - 1.0);
        Corner { at: if turn != 0.0 { [-y * turn, -x * turn, 0.0] } else { [x, -y, 0.0] }, corner, tint }
    })
}
pub fn panel(pass: &mut Pass, arena: &mut Arena, paint: &mut Paint, shown: &Shown, turn: f32) -> io::Result<()> {
    paint.show(shown.config);
    pass.config(gpu::ALWAYS | gpu::FRONT | gpu::BACK);
    let material = paint.bundle.material("panel");
    paint.sprites(pass, arena, material, &quad(shown.at.map(|n| n as f32), shown.size.map(|n| n as f32), turn, [255; 4]))
}
/// So many layers over the whole picture that change nothing.
pub fn nothing(pass: &mut Pass, arena: &mut Arena, paint: &mut Paint, layers: usize) -> io::Result<()> {
    pass.config(gpu::ALWAYS | gpu::FRONT | gpu::BACK);
    let material = paint.bundle.material("hud");
    paint.sprites(pass, arena, material, &quad([0.0; 2], SIZE, 0.0, [0; 4]).repeat(layers))
}
