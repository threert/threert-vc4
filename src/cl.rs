//! Control list records: VideoCoreIV-AG100-R, table 38.
#[derive(Default)]
pub struct Cl(pub Vec<u8>);

impl Cl {
    pub fn u8(&mut self, v: u8) -> &mut Self {
        self.0.push(v);
        self
    }
    pub fn u16(&mut self, v: u16) -> &mut Self {
        self.0.extend(v.to_le_bytes());
        self
    }
    pub fn u32(&mut self, v: u32) -> &mut Self {
        self.0.extend(v.to_le_bytes());
        self
    }
    pub fn f32(&mut self, v: f32) -> &mut Self {
        self.u32(v.to_bits())
    }
    pub fn len(&self) -> usize {
        self.0.len()
    }
}

pub const FLUSH: u8 = 4;
pub const START_TILE_BINNING: u8 = 6;
pub const NOP: u8 = 1;
pub const INCREMENT_SEMAPHORE: u8 = 7;
pub const WAIT_ON_SEMAPHORE: u8 = 8;
pub const BRANCH_TO_SUB_LIST: u8 = 17;
pub const STORE_MS_TILE_BUFFER: u8 = 24;
pub const STORE_MS_TILE_BUFFER_AND_EOF: u8 = 25;
pub const STORE_TILE_BUFFER_GENERAL: u8 = 28;
pub const INDEXED_PRIMITIVES: u8 = 32;
pub const ARRAY_PRIMITIVES: u8 = 33;
pub const PRIMITIVE_LIST_FORMAT: u8 = 56;
pub const GL_SHADER_STATE: u8 = 64;
pub const NV_SHADER_STATE: u8 = 65;
pub const CONFIGURATION_BITS: u8 = 96;
pub const LINE_WIDTH: u8 = 99;
pub const DEPTH_OFFSET: u8 = 101;
pub const CLIP_WINDOW: u8 = 102;
pub const VIEWPORT_OFFSET: u8 = 103;
pub const Z_CLIPPING: u8 = 104;
pub const CLIPPER_XY_SCALING: u8 = 105;
pub const CLIPPER_Z_SCALING: u8 = 106;
pub const TILE_BINNING_MODE: u8 = 112;
pub const TILE_RENDERING_MODE: u8 = 113;
pub const CLEAR_COLORS: u8 = 114;
pub const TILE_COORDINATES: u8 = 115;
