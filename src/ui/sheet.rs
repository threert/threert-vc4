//! A HUD as triangles over one picture: PocketJS hands its draw list here, and
//! what the list shows of fonts and images gets a place in that picture, so a
//! whole HUD is one draw, or one for each rectangle it is cut to.
use pocket_drivers::{DamageRect, FrameInput, PixelFormat, RenderError, RenderResources, Renderer, RendererDescriptor, Synchronization, TargetOwnership};
use pocket_render::{build, Backend, Batch, Fill, GlyphCell, Source, Vertex};
use std::collections::HashMap;

/// Of the picture, in texels.
pub const SIZE: [usize; 2] = [1024, 512];
/// One tile of T-format: 32 x 32 texels are 4 KB in one run.
const TILE: usize = 32;
/// Texels between two things in the picture, which repeat their edges.
const GUTTER: usize = 1;

/// A corner as `sprites` in models.ts reads it. Until `turned` puts it on the
/// panel its place is in logical pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct Corner {
    pub at: [f32; 3],
    pub uv: [i16; 2],
    pub tint: [u8; 4],
}
impl Vertex for Corner {
    fn from_components([x, y]: [f32; 2], uv: [f32; 2], colour: u32) -> Self {
        Self { at: [x, y, 0.0], uv: code(uv), tint: colour.to_le_bytes() }
    }
}
fn code(uv: [f32; 2]) -> [i16; 2] {
    uv.map(|v| (v * 32767.0).round() as i16)
}
/// Corners in one rectangle of the screen, in logical pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Part {
    pub first: usize,
    pub count: usize,
    pub clip: [[i32; 2]; 2],
}
/// A tile of the picture: which one, and its bytes as the texture units read them.
pub type Patch = (usize, Box<[u8; 4096]>);
/// What the HUD looks like from now on.
#[derive(Clone, Default)]
pub struct Change {
    pub corners: Vec<Corner>,
    pub parts: Vec<Part>,
    pub patches: Vec<Patch>,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum What {
    Glyph(u8, u16),
    Image(i32),
}
#[derive(Clone, Copy)]
struct Place {
    at: [usize; 2],
    size: [usize; 2],
    revision: u64,
}
impl Place {
    /// The place of `uv`, which is in 0..1 of the thing.
    fn uv(&self, uv: [f32; 2]) -> [f32; 2] {
        [0, 1].map(|n| (self.at[n] as f32 + uv[n] * self.size[n] as f32) / SIZE[n] as f32)
    }
}
struct Atlas {
    texels: Vec<[u8; 4]>,
    places: HashMap<What, Place>,
    /// Rows of things: from which texel down, how high, and how far they are full.
    rows: Vec<[usize; 3]>,
    stale: Vec<bool>,
}
impl Atlas {
    fn new() -> Self {
        let mut atlas = Self { texels: vec![[0; 4]; SIZE[0] * SIZE[1]], places: HashMap::new(), rows: Vec::new(), stale: vec![true; SIZE[0] * SIZE[1] / (TILE * TILE)] };
        atlas.clear();
        atlas
    }
    fn clear(&mut self) {
        self.places.clear();
        // Solid fills sample the corner at (0, 0).
        self.rows = vec![[0, 4, 4]];
        self.write([0, 0], [4, 4], |_, _| [255; 4]);
    }
    fn write(&mut self, at: [usize; 2], size: [usize; 2], texel: impl Fn(usize, usize) -> [u8; 4]) {
        for y in 0..size[1] {
            for x in 0..size[0] {
                self.texels[(at[1] + y) * SIZE[0] + at[0] + x] = texel(x, y);
            }
        }
        for y in at[1] / TILE..=(at[1] + size[1] - 1) / TILE {
            for x in at[0] / TILE..=(at[0] + size[0] - 1) / TILE {
                self.stale[y * (SIZE[0] / TILE) + x] = true;
            }
        }
    }
    /// Room for a thing in a row of about its height, in a new row, or in any
    /// row that is high enough.
    fn room(&mut self, size: [usize; 2]) -> Option<[usize; 2]> {
        let [w, h] = size.map(|n| n + 2 * GUTTER);
        let from = self.rows.last().map_or(0, |row| row[0] + row[1]);
        for highest in [h + h / 2, SIZE[1]] {
            let fits = |row: &&mut [usize; 3]| (h..=highest).contains(&row[1]) && row[2] + w <= SIZE[0];
            if let Some(row) = self.rows.iter_mut().filter(fits).min_by_key(|row| row[1]) {
                row[2] += w;
                return Some([row[2] - w + GUTTER, row[0] + GUTTER]);
            }
            if from + h <= SIZE[1] && w <= SIZE[0] {
                self.rows.push([from, h, w]);
                return Some([GUTTER, from + GUTTER]);
            }
        }
        None
    }
    /// The place of a thing, which is written there if it is new or changed.
    fn place(&mut self, what: What, size: [usize; 2], revision: u64, texel: impl Fn(usize, usize) -> [u8; 4]) -> Option<Place> {
        let known = self.places.get(&what).copied().filter(|p| p.size == size);
        if let Some(place) = known.filter(|p| p.revision == revision) {
            return Some(place);
        }
        let at = match known {
            Some(place) => place.at,
            None => self.room(size)?,
        };
        let edge = |n: usize, most: usize| n.saturating_sub(GUTTER).min(most - 1);
        self.write(at.map(|n| n - GUTTER), size.map(|n| n + 2 * GUTTER), |x, y| texel(edge(x, size[0]), edge(y, size[1])));
        let place = Place { at, size, revision };
        self.places.insert(what, place);
        Some(place)
    }
    /// The tiles that changed since the last call.
    fn patches(&mut self) -> Vec<Patch> {
        use crate::texture::{place, Format::Rgba8888};
        let mut out = Vec::new();
        for (n, stale) in self.stale.iter_mut().enumerate() {
            if !std::mem::take(stale) {
                continue;
            }
            let from = [n % (SIZE[0] / TILE) * TILE, n / (SIZE[0] / TILE) * TILE];
            let tile = place(Rgba8888, SIZE, from[0], from[1]) / 4096;
            let mut bytes = Box::new([0; 4096]);
            for y in from[1]..from[1] + TILE {
                for x in from[0]..from[0] + TILE {
                    let at = place(Rgba8888, SIZE, x, y) - tile * 4096;
                    bytes[at..at + 4].copy_from_slice(&self.texels[y * SIZE[0] + x]);
                }
            }
            out.push((tile, bytes));
        }
        out
    }
}

struct Walk<'a> {
    atlas: &'a mut Atlas,
    resources: &'a dyn RenderResources,
    image: Option<Place>,
    /// Something did not fit.
    full: bool,
}
impl Backend for Walk<'_> {
    type Vertex = Corner;
    type Texture = ();
    type Clip = DamageRect;
    type GlyphData = ();
    fn start(&self) -> Fill<()> {
        Fill::point((), [2.0 / SIZE[0] as f32, 2.0 / SIZE[1] as f32])
    }
    fn clip(&self, clip: DamageRect) -> DamageRect {
        clip
    }
    fn fill(&mut self, _: ()) -> Fill<()> {
        self.start()
    }
    fn image(&mut self, handle: i32) -> Result<Option<()>, RenderError> {
        let Some(view) = self.resources.texture(handle) else { return Ok(None) };
        let (w, revision) = (view.w as usize, self.resources.texture_revision(handle).unwrap_or(0));
        let word = |at: usize| u16::from_le_bytes([view.pixels[at * 2], view.pixels[at * 2 + 1]]);
        let wide = |v: u16, bits: u32| (v as u32 * 255 / ((1 << bits) - 1)) as u8;
        let place = self.atlas.place(What::Image(handle), [w, view.h as usize], revision, |x, y| {
            let at = y * w + x;
            use pocket_spec::tex_format::*;
            match view.format {
                RGBA8 => view.pixels[at * 4..at * 4 + 4].try_into().unwrap(),
                INDEXED8 => view.palette.map_or([0; 4], |p| p[view.pixels[at] as usize * 4..][..4].try_into().unwrap()),
                ABGR4444 => [0, 4, 8, 12].map(|n| wide(word(at) >> n & 15, 4)),
                BGR565 => [wide(word(at) & 31, 5), wide(word(at) >> 5 & 63, 6), wide(word(at) >> 11, 5), 255],
                _ => [wide(word(at) >> 11, 5), wide(word(at) >> 5 & 63, 6), wide(word(at) & 31, 5), 255],
            }
        });
        self.full |= place.is_none();
        self.image = place;
        Ok(place.map(|_| ()))
    }
    fn glyph(&mut self, slot: u8, gid: u16) -> Result<Option<GlyphCell<(), ()>>, RenderError> {
        let Some(font) = self.resources.font_atlas(slot).filter(|f| gid < f.glyph_count) else { return Ok(None) };
        let (row, high) = (font.bytes_per_row(), font.coverage_height() as usize);
        let wide = self.resources.font_texture_width(slot).map_or(row, |w| w as usize);
        let rows = font.glyph_rows(gid);
        let place = self.atlas.place(What::Glyph(slot, gid), [wide, high], self.resources.font_revision(slot).unwrap_or(0), |x, y| [255, 255, 255, rows[y * row + x]]);
        self.full |= place.is_none();
        Ok(place.map(|p| {
            let (from, to) = (p.uv([0.0; 2]), p.uv([1.0; 2]));
            GlyphCell { texture: (), uv: [from[0], from[1], to[0], to[1]], width: wide as f32 / font.raster_density as f32, height: font.cell_h as f32, data: () }
        }))
    }
    fn emitted(&mut self, corners: &mut [Corner], source: Source<()>) {
        if let (Source::Image, Some(place)) = (source, self.image) {
            for c in corners {
                c.uv = code(place.uv(c.uv.map(|v| v as f32 / 32767.0)));
            }
        }
    }
}

/// The renderer PocketJS draws with. It keeps the last HUD and says what changed.
pub struct Sheet {
    atlas: Atlas,
    words: Vec<u32>,
    revision: u64,
    corners: Vec<Corner>,
    batches: Vec<Batch<(), DamageRect>>,
    changed: bool,
}
impl Sheet {
    pub fn new() -> Self {
        Self { atlas: Atlas::new(), words: Vec::new(), revision: u64::MAX, corners: Vec::new(), batches: Vec::new(), changed: false }
    }
    pub fn descriptor() -> RendererDescriptor {
        RendererDescriptor::new(&[PixelFormat::Rgba8888], TargetOwnership::DeviceOwned, Synchronization::Immediate, pocket_spec::DRAW_LIST_VERSION, false).expect("one format")
    }
    pub fn render(&mut self, frame: &FrameInput) -> Result<(), RenderError> {
        let revision = frame.resources.raster_revision();
        if self.revision == revision && self.words == frame.list.words {
            return Ok(());
        }
        let (w, h) = frame.resources.viewport();
        for clean in [false, true] {
            if clean {
                // What earlier screens had is in the way.
                self.atlas.clear();
            }
            let mut walk = Walk { atlas: &mut self.atlas, resources: frame.resources, image: None, full: false };
            build(&mut walk, &frame.list.words, DamageRect::new(0, 0, w as i32, h as i32), &mut self.corners, &mut self.batches)?;
            if !walk.full {
                break;
            }
            if clean {
                eprintln!("the HUD's images and letters do not fit in {} x {} texels", SIZE[0], SIZE[1]);
            }
        }
        self.words.clone_from(&frame.list.words);
        self.revision = revision;
        self.changed = true;
        Ok(())
    }
    /// The HUD, if it is another one than at the last call.
    pub fn change(&mut self) -> Option<Change> {
        std::mem::take(&mut self.changed).then(|| Change {
            corners: self.corners.clone(),
            parts: self.batches.iter().map(|b| Part { first: b.first, count: b.count, clip: [[b.clip.x0, b.clip.x1], [b.clip.y0, b.clip.y1]] }).collect(),
            patches: self.atlas.patches(),
        })
    }
}

/// `Sheet` as the runtime owns it.
pub struct Shared(pub std::rc::Rc<std::cell::RefCell<Sheet>>);
impl Renderer for Shared {
    type Submission = ();
    fn descriptor(&self) -> RendererDescriptor {
        Sheet::descriptor()
    }
    fn render(&mut self, frame: &mut FrameInput<'_>) -> Result<(), RenderError> {
        self.0.borrow_mut().render(frame)
    }
    fn wait(&mut self, _: &()) -> Result<(), RenderError> {
        Ok(())
    }
    fn retire(&mut self, _: ()) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn things_have_places_of_their_own_and_only_new_ones_are_sent() {
        let mut atlas = Atlas::new();
        assert_eq!(atlas.patches().len(), SIZE[0] * SIZE[1] / 1024);
        let mut taken = vec![false; SIZE[0] * SIZE[1]];
        for n in 0..120 {
            let size = [10 + n as usize % 7 * 3, 20 + n as usize % 5];
            let p = atlas.place(What::Glyph(0, n), size, 1, |x, y| [n as u8, x as u8, y as u8, 255]).unwrap();
            for y in p.at[1] - 1..p.at[1] + size[1] + 1 {
                for x in p.at[0] - 1..p.at[0] + size[0] + 1 {
                    assert!(!std::mem::replace(&mut taken[y * SIZE[0] + x], true), "{n} lies over another one");
                }
            }
            assert_eq!(atlas.texels[p.at[1] * SIZE[0] + p.at[0] - 1], atlas.texels[p.at[1] * SIZE[0] + p.at[0]]);
        }
        // Three rows of them, which lie in as many rows of tiles.
        assert!(atlas.patches().len() <= 3 * SIZE[0] / TILE);
        // Known and the same: nothing to send.
        atlas.place(What::Glyph(0, 3), [19, 23], 1, |_, _| [0; 4]).unwrap();
        assert!(atlas.patches().is_empty());
        // A new revision goes to the same place.
        let before = atlas.places[&What::Glyph(0, 3)].at;
        assert_eq!(atlas.place(What::Glyph(0, 3), [19, 23], 2, |_, _| [9; 4]).unwrap().at, before);
        let patches = atlas.patches();
        assert!((1..=4).contains(&patches.len()));
        // The bytes are where the texture units look for them.
        let whole: Vec<u8> = atlas.texels.iter().flatten().copied().collect();
        let tiled = crate::texture::Texture::new(crate::texture::Format::Rgba8888, SIZE.map(|n| n as u32), &[whole]);
        for (tile, bytes) in patches {
            assert_eq!(&tiled.data[tile * 4096..][..4096], &bytes[..]);
        }
    }
}
