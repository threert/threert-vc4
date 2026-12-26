//! One frame's memory and lists: binning, shader records, uniform streams and
//! the render list that plays the tile lists back.
use crate::{
    bundle::{Bundle, Material, Program, CONST, VALUE},
    cl::{self, Cl},
    mem::{Block, Firmware, Mapping},
};
use std::io;

pub const FRONT: u32 = 1;
pub const BACK: u32 = 1 << 1;
/// Triangles whose screen order is clockwise face the viewer.
pub const CLOCKWISE: u32 = 1 << 2;
pub const DEPTH_OFFSET: u32 = 1 << 3;
/// Depth passes when nearer or equal.
pub const LESS_EQUAL: u32 = 3 << 12;
pub const ALWAYS: u32 = 7 << 12;
pub const EQUAL: u32 = 2 << 12;
pub const Z_WRITE: u32 = 1 << 15;
pub const EARLY_Z: u32 = 1 << 16;
pub const EARLY_Z_WRITE: u32 = 1 << 17;
/// Opaque geometry: tested early and late, written in both.
pub const OPAQUE: u32 = LESS_EQUAL | Z_WRITE | EARLY_Z | EARLY_Z_WRITE;

/// The values programs read by name, and the samplers' configuration words.
pub struct Env {
    pub values: Vec<u32>,
    pub textures: Vec<[u32; 3]>,
}
impl Env {
    pub fn new(bundle: &Bundle) -> Self {
        Self { values: vec![0; bundle.names.len()], textures: vec![[0; 3]; bundle.names.len()] }
    }
    pub fn set(&mut self, bundle: &Bundle, name: &str, value: f32) {
        if let Some(n) = bundle.name(name) {
            self.values[n] = value.to_bits();
        }
    }
    pub fn texture(&mut self, bundle: &Bundle, name: &str, config: [u32; 3]) {
        if let Some(n) = bundle.name(name) {
            self.textures[n] = config;
        }
    }
}

/// Memory carved front to back once per frame.
pub struct Arena {
    block: Block,
    used: usize,
}
impl Arena {
    pub fn new(heap: &mut Firmware, size: usize) -> io::Result<Self> {
        Ok(Self { block: heap.alloc(size, 4096)?, used: 0 })
    }
    pub fn reset(&mut self) {
        self.used = 0;
    }
    pub fn used(&self) -> usize {
        self.used
    }
    pub fn take(&mut self, size: usize, align: usize) -> io::Result<Block> {
        let offset = self.used.next_multiple_of(align);
        if offset + size > self.block.size {
            return Err(io::Error::other(format!("frame arena: {size} bytes do not fit in {}", self.block.size)));
        }
        self.used = offset + size;
        Ok(Block { offset: self.block.offset + offset, bus: self.block.bus + offset as u32, size })
    }
    pub fn upload(&mut self, map: &Mapping, bytes: &[u8]) -> io::Result<Block> {
        let block = self.take(bytes.len().next_multiple_of(16), 16)?;
        map.copy(block.offset, bytes);
        Ok(block)
    }
    /// Writes a program's uniform stream and returns its address.
    fn stream(&mut self, map: &Mapping, program: &Program, env: &Env) -> io::Result<u32> {
        let block = self.take(program.uniforms.len() * 4, 4)?;
        for (n, &(kind, value)) in program.uniforms.iter().enumerate() {
            let word = match kind {
                CONST => value,
                VALUE => env.values[value as usize],
                texture => env.textures[value as usize][texture as usize - 2],
            };
            map.write(block.offset + n * 4, word);
        }
        Ok(block.bus)
    }
}

/// The binner's memory: a tile state array and room for the tile lists.
pub struct Tiles {
    state: Block,
    lists: Block,
}
impl Tiles {
    pub fn new(heap: &mut Firmware, size: usize) -> io::Result<Self> {
        Ok(Self { state: heap.alloc(48 * 64 * 64, 4096)?, lists: heap.alloc(size, 4096)? })
    }
}

#[derive(Clone, Copy)]
pub struct Target {
    pub bus: u32,
    pub size: [u32; 2],
    pub multisample: bool,
}
impl Target {
    fn tile(&self) -> u32 {
        if self.multisample { 32 } else { 64 }
    }
    fn tiles(&self) -> [u32; 2] {
        self.size.map(|n| n.div_ceil(self.tile()))
    }
}

/// Geometry in GPU memory: interleaved vertices and 16-bit triangle indices.
#[derive(Clone, Copy, Debug, Default)]
pub struct Mesh {
    pub vertices: u32,
    pub indices: u32,
    pub count: u32,
    pub last: u32,
}

pub struct Pass {
    target: Target,
    list: Cl,
    config: u32,
    pub draws: usize,
    pub triangles: usize,
}

/// A stage's list in memory: first byte and the byte after the last.
#[derive(Clone, Copy, Debug)]
pub struct List {
    pub start: u32,
    pub end: u32,
}

impl Pass {
    pub fn new(target: Target, tiles: &Tiles) -> Self {
        let [w, h] = target.size;
        let [tx, ty] = target.tiles();
        let mut list = Cl::default();
        // 32-byte initial blocks (the render list computes their addresses),
        // 256-byte blocks after them, tile states set by the hardware.
        let flags = target.multisample as u8 | (1 << 2) | (0 << 3) | (3 << 5);
        list.u8(cl::TILE_BINNING_MODE).u32(tiles.lists.bus).u32(tiles.lists.size as u32).u32(tiles.state.bus).u8(tx as u8).u8(ty as u8).u8(flags);
        list.u8(cl::START_TILE_BINNING);
        list.u8(cl::PRIMITIVE_LIST_FORMAT).u8(0x12);
        list.u8(cl::CLIP_WINDOW).u16(0).u16(0).u16(w as u16).u16(h as u16);
        list.u8(cl::VIEWPORT_OFFSET).u16((w * 8) as u16).u16((h * 8) as u16);
        list.u8(cl::CLIPPER_XY_SCALING).f32(w as f32 * 8.0).f32(-(h as f32) * 8.0);
        list.u8(cl::CLIPPER_Z_SCALING).f32(0.5).f32(0.5);
        Self { target, list, config: u32::MAX, draws: 0, triangles: 0 }
    }
    /// The uniforms every vertex program reads. Clip space has y up and z in
    /// -w..w, as three's WebGL projection matrices give.
    pub fn view(&self, bundle: &Bundle, env: &mut Env) {
        let [w, h] = self.target.size.map(|n| n as f32);
        env.set(bundle, "viewX", w * 8.0);
        env.set(bundle, "viewY", -h * 8.0);
        env.set(bundle, "viewZ", 0.5);
        env.set(bundle, "viewZ0", 0.5);
    }
    pub fn config(&mut self, config: u32) {
        let config = config | if self.target.multisample { 1 << 6 } else { 0 };
        if config != self.config {
            self.config = config;
            self.list.u8(cl::CONFIGURATION_BITS).u8(config as u8).u8((config >> 8) as u8).u8((config >> 16) as u8);
        }
    }
    pub fn draw(&mut self, map: &Mapping, arena: &mut Arena, material: &Material, env: &Env, mesh: &Mesh) -> io::Result<()> {
        let streams = [&material.fs, &material.vs, &material.cs].map(|p| arena.stream(map, p, env));
        let [fs, vs, cs] = streams;
        self.bind(map, arena, material, [fs?, vs?, cs?], mesh.vertices)?;
        self.triangles(mesh);
        Ok(())
    }
    fn bind(&mut self, map: &Mapping, arena: &mut Arena, m: &Material, [fs, vs, cs]: [u32; 3], vertices: u32) -> io::Result<()> {
        let (all, clip) = (m.words * 4, m.clip_words * 4);
        let arrays = if all > clip { 2 } else { 1 };
        let mut record = Cl::default();
        // Clipping on; bit 0 marks a program that runs alone on its QPU.
        record.u16((1 << 2) | !m.fs.threaded as u16).u8(0).u8(m.fs.varyings).u32(m.fs.code).u32(fs);
        record.u16(0).u8((1 << arrays) - 1).u8(all as u8).u32(m.vs.code).u32(vs);
        record.u16(0).u8(1).u8(clip as u8).u32(m.cs.code).u32(cs);
        record.u32(vertices).u8(clip as u8 - 1).u8(all as u8).u8(0).u8(0);
        if arrays == 2 {
            record.u32(vertices + clip).u8((all - clip) as u8 - 1).u8(all as u8).u8(clip as u8).u8(0);
        }
        let record = arena.upload(map, &record.0)?;
        self.list.u8(cl::GL_SHADER_STATE).u32(record.bus | arrays);
        Ok(())
    }
    pub fn triangles(&mut self, mesh: &Mesh) {
        self.list.u8(cl::INDEXED_PRIMITIVES).u8(4 | (1 << 4)).u32(mesh.count).u32(mesh.indices).u32(mesh.last);
        self.draws += 1;
        self.triangles += mesh.count as usize / 3;
    }
    /// Ends the lists. The renderer waits for the binner by the hardware's
    /// semaphore, so both can start at once.
    pub fn finish(mut self, map: &Mapping, arena: &mut Arena, tiles: &Tiles, clear: u32) -> io::Result<[List; 2]> {
        self.list.u8(cl::INCREMENT_SEMAPHORE).u8(cl::FLUSH);
        let t = self.target;
        let [tx, ty] = t.tiles();
        let mut r = Cl::default();
        r.u8(cl::CLEAR_COLORS).u32(clear).u32(clear).u32(0x00ff_ffff).u8(0);
        r.u8(cl::TILE_RENDERING_MODE).u32(t.bus).u16(t.size[0] as u16).u16(t.size[1] as u16).u16(t.multisample as u16 | (1 << 2));
        r.u8(cl::TILE_COORDINATES).u8(0).u8(0).u8(cl::STORE_TILE_BUFFER_GENERAL).u16(0).u32(0);
        r.u8(cl::WAIT_ON_SEMAPHORE);
        for y in 0..ty {
            for x in 0..tx {
                r.u8(cl::TILE_COORDINATES).u8(x as u8).u8(y as u8);
                r.u8(cl::BRANCH_TO_SUB_LIST).u32(tiles.lists.bus + (y * tx + x) * 32);
                r.u8(if x + 1 == tx && y + 1 == ty { cl::STORE_MS_TILE_BUFFER_AND_EOF } else { cl::STORE_MS_TILE_BUFFER });
            }
        }
        let lists = [&self.list, &r].map(|list| arena.upload(map, &list.0).map(|b| List { start: b.bus, end: b.bus + list.len() as u32 }));
        let [bin, render] = lists;
        Ok([bin?, render?])
    }
}
