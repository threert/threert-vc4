//! Little-endian data as the cooks wrote it.
use std::io;

pub struct Reader<'a>(pub &'a [u8]);
impl<'a> Reader<'a> {
    pub fn new(bytes: &'a [u8], magic: &[u8; 4]) -> io::Result<Self> {
        let mut r = Self(bytes);
        let found = r.take(4)?;
        if found != magic {
            return Err(io::Error::other(format!("{} instead of {}", String::from_utf8_lossy(found), String::from_utf8_lossy(magic))));
        }
        Ok(r)
    }
    pub fn take(&mut self, n: usize) -> io::Result<&'a [u8]> {
        let (bytes, rest) = self.0.split_at_checked(n).ok_or_else(|| io::Error::other("the file ends early"))?;
        self.0 = rest;
        Ok(bytes)
    }
    pub fn half(&mut self) -> io::Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    pub fn word(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    pub fn float(&mut self) -> io::Result<f32> {
        Ok(f32::from_bits(self.word()?))
    }
    pub fn floats<const N: usize>(&mut self) -> io::Result<[f32; N]> {
        let mut out = [0.0; N];
        for v in &mut out {
            *v = self.float()?;
        }
        Ok(out)
    }
}
pub fn halves(bytes: &[u8]) -> Vec<u16> {
    bytes.as_chunks::<2>().0.iter().map(|b| u16::from_le_bytes(*b)).collect()
}
