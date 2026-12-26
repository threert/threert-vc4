//! Memory the V3D block reads and writes.
//!
//! The V3D block has no MMU: control lists hold bus addresses. Two kinds of
//! memory are used, both contiguous:
//! - `Firmware`: the VideoCore firmware's own heap, allocated over the mailbox
//!   (`/dev/vcio`). On this board it has 235 MiB that nothing uses. Linux does
//!   not manage it, and `/dev/mem` maps it uncached.
//! - KMS dumb buffers (`kms.rs`), which come from Linux's 64 MiB CMA region.
use std::{
    fs::{self, File, OpenOptions},
    io,
    os::{fd::AsRawFd, unix::fs::OpenOptionsExt},
};

/// The bus alias that bypasses the VPU's L2 cache. The kernel's vc4 driver
/// gives V3D addresses in the same alias.
pub const BUS_ALIAS: u32 = 0xc000_0000;
/// Handles of a run that died, for the next one to free.
const HANDLES: &str = "/run/threert-vc4.handles";

pub struct DevMem(File);

impl DevMem {
    pub fn open() -> io::Result<Self> {
        Ok(Self(OpenOptions::new().read(true).write(true).custom_flags(libc::O_SYNC).open("/dev/mem")?))
    }
    pub fn map(&self, phys: u32, len: usize) -> io::Result<Mapping> {
        let at = unsafe {
            libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, self.0.as_raw_fd(), phys as libc::off_t)
        };
        if at == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        Ok(Mapping { at: at.cast(), len })
    }
}

/// Device memory: accesses are volatile and naturally aligned.
pub struct Mapping {
    at: *mut u8,
    len: usize,
}

// Accesses are single volatile loads and stores; who writes where is up to the
// frame's hand-over between threads.
unsafe impl Send for Mapping {}
unsafe impl Sync for Mapping {}

impl Mapping {
    pub fn read(&self, offset: usize) -> u32 {
        assert!(offset % 4 == 0 && offset + 4 <= self.len);
        unsafe { self.at.add(offset).cast::<u32>().read_volatile() }
    }
    pub fn write(&self, offset: usize, value: u32) {
        assert!(offset % 4 == 0 && offset + 4 <= self.len);
        unsafe { self.at.add(offset).cast::<u32>().write_volatile(value) }
    }
    /// Copies in 16-byte stores; `offset` is 16-aligned and the tail is padded
    /// with zeros to 16 bytes.
    pub fn copy(&self, offset: usize, bytes: &[u8]) {
        assert!(offset % 16 == 0 && offset + bytes.len().next_multiple_of(16) <= self.len);
        let mut to = unsafe { self.at.add(offset).cast::<u128>() };
        let mut chunks = bytes.chunks_exact(16);
        for chunk in &mut chunks {
            unsafe {
                to.write_volatile(u128::from_ne_bytes(chunk.try_into().unwrap()));
                to = to.add(1);
            }
        }
        if !chunks.remainder().is_empty() {
            let mut last = [0; 16];
            last[..chunks.remainder().len()].copy_from_slice(chunks.remainder());
            unsafe { to.write_volatile(u128::from_ne_bytes(last)) };
        }
    }
}
impl Drop for Mapping {
    fn drop(&mut self) {
        unsafe { libc::munmap(self.at.cast(), self.len) };
    }
}

struct Mailbox(File);
impl Mailbox {
    fn open() -> io::Result<Self> {
        Ok(Self(OpenOptions::new().read(true).write(true).open("/dev/vcio")?))
    }
    /// One property tag: https://github.com/raspberrypi/firmware/wiki/Mailbox-property-interface
    fn property(&self, tag: u32, values: &[u32]) -> io::Result<u32> {
        #[repr(align(16))]
        struct Message([u32; 32]);
        let mut m = Message([0; 32]);
        m.0[0] = 128;
        m.0[2] = tag;
        m.0[3] = (values.len() * 4) as u32;
        m.0[4] = m.0[3];
        m.0[5..5 + values.len()].copy_from_slice(values);
        // _IOWR(100, 0, char *)
        let request = (3u64 << 30) | (8 << 16) | (100 << 8);
        if unsafe { libc::ioctl(self.0.as_raw_fd(), request as _, m.0.as_mut_ptr()) } < 0 {
            return Err(io::Error::last_os_error());
        }
        if m.0[1] != 0x8000_0000 {
            return Err(io::Error::other(format!("mailbox tag {tag:#x}: status {:#x}", m.0[1])));
        }
        Ok(m.0[5])
    }
    fn free(&self, handle: u32) {
        let _ = self.property(0x3000e, &[handle]);
        let _ = self.property(0x3000f, &[handle]);
    }
}

/// One block of the firmware's heap, carved up front to back.
pub struct Firmware {
    mailbox: Mailbox,
    handle: u32,
    pub map: Mapping,
    phys: u32,
    size: usize,
    used: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct Block {
    pub offset: usize,
    pub bus: u32,
    pub size: usize,
}

impl Firmware {
    pub fn new(mem: &DevMem, size: usize) -> io::Result<Self> {
        let mailbox = Mailbox::open()?;
        for handle in fs::read_to_string(HANDLES).unwrap_or_default().split_whitespace().filter_map(|h| h.parse().ok()) {
            mailbox.free(handle);
        }
        // Flags: DIRECT (uncached alias) | NO_INIT.
        let handle = mailbox.property(0x3000c, &[size as u32, 4096, (1 << 2) | (1 << 5)])?;
        if handle == 0 {
            return Err(io::Error::other(format!("the firmware has no {size} contiguous bytes")));
        }
        fs::write(HANDLES, handle.to_string())?;
        let bus = mailbox.property(0x3000d, &[handle])?;
        let phys = bus & !BUS_ALIAS;
        if bus == 0 {
            mailbox.free(handle);
            return Err(io::Error::other("the firmware did not lock the block"));
        }
        let map = mem.map(phys, size)?;
        Ok(Self { mailbox, handle, map, phys, size, used: 0 })
    }
    pub fn alloc(&mut self, size: usize, align: usize) -> io::Result<Block> {
        let offset = self.used.next_multiple_of(align.max(16));
        let end = offset + size.next_multiple_of(16);
        if end > self.size {
            return Err(io::Error::other(format!("GPU memory: {size} bytes do not fit, {} of {} used", self.used, self.size)));
        }
        self.used = end;
        Ok(Block { offset, bus: (self.phys + offset as u32) | BUS_ALIAS, size })
    }
    pub fn upload(&mut self, bytes: &[u8], align: usize) -> io::Result<Block> {
        let block = self.alloc(bytes.len(), align)?;
        self.map.copy(block.offset, bytes);
        Ok(block)
    }
    pub fn used(&self) -> usize {
        self.used
    }
    pub fn phys(&self) -> u32 {
        self.phys
    }
}
impl Drop for Firmware {
    fn drop(&mut self) {
        self.mailbox.free(self.handle);
        let _ = fs::remove_file(HANDLES);
    }
}

/// A file's bytes, read as they are used. The kernel can drop them under memory
/// pressure and read them again; writes stay in this process.
pub struct Mapped {
    at: *mut u8,
    len: usize,
}
unsafe impl Send for Mapped {}
impl Mapped {
    pub fn open(path: &str) -> io::Result<Self> {
        let file = std::fs::File::open(path)?;
        let len = file.metadata()?.len() as usize;
        let at = unsafe { libc::mmap(std::ptr::null_mut(), len.max(1), libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE, file.as_raw_fd(), 0) };
        if at == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        Ok(Self { at: at.cast(), len })
    }
    pub fn parts(&self) -> (*mut u8, usize) {
        (self.at, self.len)
    }
}
impl std::ops::Deref for Mapped {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.at, self.len) }
    }
}
impl Drop for Mapped {
    fn drop(&mut self) {
        unsafe { libc::munmap(self.at.cast(), self.len.max(1)) };
    }
}
