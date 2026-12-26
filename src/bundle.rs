//! The compiler's output (`compiler/src/material.ts`, `bundle`).
use crate::mem::Firmware;
use std::io;

pub const CONST: u32 = 0;
pub const VALUE: u32 = 1;
pub const TEXTURE: u32 = 2;

pub struct Program {
    pub code: u32,
    /// (kind, constant or name index) for each word of the stream.
    pub uniforms: Vec<(u32, u32)>,
    pub varyings: u8,
    pub threaded: bool,
    pub length: usize,
}
pub struct Material {
    pub name: String,
    /// 32-bit words of a vertex, and how many of them the coordinate program reads.
    pub words: u32,
    pub clip_words: u32,
    pub fs: Program,
    pub vs: Program,
    pub cs: Program,
}
pub struct Bundle {
    pub materials: Vec<Material>,
    pub names: Vec<String>,
}

struct Reader<'a>(&'a [u8]);
impl Reader<'_> {
    fn word(&mut self) -> io::Result<u32> {
        let (word, rest) = self.0.split_first_chunk::<4>().ok_or_else(|| io::Error::other("the bundle ends early"))?;
        self.0 = rest;
        Ok(u32::from_le_bytes(*word))
    }
    fn text(&mut self) -> io::Result<String> {
        let len = self.word()? as usize;
        let mut bytes = Vec::new();
        for _ in 0..len.div_ceil(4) {
            bytes.extend(self.word()?.to_le_bytes());
        }
        bytes.truncate(len);
        String::from_utf8(bytes).map_err(io::Error::other)
    }
    fn program(&mut self, heap: &mut Firmware) -> io::Result<Program> {
        let (threaded, varyings, uniforms, length) = (self.word()? == 1, self.word()? as u8, self.word()?, self.word()? as usize);
        let uniforms = (0..uniforms).map(|_| Ok((self.word()?, self.word()?))).collect::<io::Result<Vec<_>>>()?;
        let mut code = Vec::with_capacity(length * 8);
        for _ in 0..length * 2 {
            code.extend(self.word()?.to_le_bytes());
        }
        Ok(Program { code: heap.upload(&code, 64)?.bus, uniforms, varyings, threaded, length })
    }
}

impl Bundle {
    pub fn load(bytes: &[u8], heap: &mut Firmware) -> io::Result<Self> {
        let mut r = Reader(bytes);
        if (r.word()?, r.word()?) != (0x4234_4356, 1) {
            return Err(io::Error::other("not a program bundle"));
        }
        let count = r.word()?;
        let materials = (0..count)
            .map(|_| Ok(Material { name: r.text()?, words: r.word()?, clip_words: r.word()?, fs: r.program(heap)?, vs: r.program(heap)?, cs: r.program(heap)? }))
            .collect::<io::Result<_>>()?;
        let count = r.word()?;
        let names = (0..count).map(|_| r.text()).collect::<io::Result<_>>()?;
        Ok(Self { materials, names })
    }
    pub fn material(&self, name: &str) -> usize {
        self.materials.iter().position(|m| m.name == name).unwrap_or_else(|| panic!("no material {name}"))
    }
    /// The slot of a uniform or a sampler, if a program uses it.
    pub fn name(&self, name: &str) -> Option<usize> {
        self.names.iter().position(|n| n == name)
    }
}
