//! Memory the V3D block reads and writes.
//!
//! The V3D block has no MMU: control lists hold bus addresses. The memory comes
//! from the firmware's heap when that has room: M5Stack's system leaves it
//! 256 MB, of which 235 are free, and Linux does not see them. A system with
//! `gpu_mem=64` has them in Linux's CMA region instead, and this program takes
//! pieces of that through the display driver's dumb buffers.
use std::{
    fs::{self, File, OpenOptions},
    io,
    os::{fd::AsRawFd, unix::fs::OpenOptionsExt},
    sync::Arc,
};

/// The bus alias that bypasses the VPU's L2 cache. The kernel's vc4 driver
/// gives V3D addresses in the same alias.
pub const BUS_ALIAS: u32 = 0xc000_0000;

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

/// Device or write-combined memory: accesses are volatile and naturally aligned.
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
    /// All of it, for a computer whose GPU memory is ordinary memory.
    pub fn bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.at, self.len) }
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

/// A buffer of the display driver: contiguous memory from Linux's CMA region,
/// mapped write-combined. The kernel frees it when the process ends.
pub struct Dumb {
    pub handle: u32,
    pub size: usize,
}
/// `_IOWR('d', code, [u8; size])`
fn drm(card: &File, code: u8, words: &mut [u32]) -> io::Result<()> {
    let request = (3u64 << 30) | ((words.len() as u64 * 4) << 16) | (0x64 << 8) | code as u64;
    if unsafe { libc::ioctl(card.as_raw_fd(), request as _, words.as_mut_ptr()) } < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}
impl Dumb {
    pub fn new(card: &File, [width, height]: [u32; 2]) -> io::Result<Self> {
        let mut m = [height, width, 32, 0, 0, 0, 0, 0];
        drm(card, 0xb2, &mut m)?;
        Ok(Self { handle: m[4], size: m[6] as usize })
    }
    /// Maps it, at `at` if that is not null.
    fn map(&self, card: &File, at: *mut u8) -> io::Result<*mut u8> {
        // The kernel's struct has 64-bit fields: keep the words aligned to them.
        #[repr(align(8))]
        struct Message([u32; 4]);
        let mut m = Message([self.handle, 0, 0, 0]);
        drm(card, 0xb3, &mut m.0)?;
        let offset = m.0[2] as u64 | (m.0[3] as u64) << 32;
        let flags = libc::MAP_SHARED | if at.is_null() { 0 } else { libc::MAP_FIXED };
        let to = unsafe { libc::mmap(at.cast(), self.size, libc::PROT_READ | libc::PROT_WRITE, flags, card.as_raw_fd(), offset as libc::off_t) };
        if to == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        Ok(to.cast())
    }
    pub fn free(&self, card: &File) {
        let _ = drm(card, 0xb4, &mut [self.handle]);
    }
}
/// The physical address of a buffer of the display driver, mapped at `at`. The
/// kernel does not tell it, not even in `/proc/self/pagemap`: this writes a mark
/// into the buffer's first bytes and looks for it at the start of every page.
pub fn physical(at: *mut u8) -> io::Result<u32> {
    use std::sync::atomic::{fence, AtomicU32, Ordering};
    static COUNT: AtomicU32 = AtomicU32::new(0);
    let time = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
    let mark = [0x7ec0_0000 | COUNT.fetch_add(1, Ordering::Relaxed), std::process::id(), time.subsec_nanos(), time.as_secs() as u32];
    let words = at.cast::<u32>();
    (0..4).for_each(|n| unsafe { words.add(n).write_volatile(mark[n]) });
    fence(Ordering::SeqCst);
    #[cfg(target_arch = "aarch64")]
    unsafe {
        std::arch::asm!("dsb sy")
    };
    let memory = DevMem::open()?;
    for line in fs::read_to_string("/proc/iomem")?.lines().filter(|l| !l.starts_with(' ') && l.ends_with("System RAM")) {
        let range = line.split(' ').next().and_then(|r| r.split_once('-'));
        let Some((Ok(from), Ok(to))) = range.map(|(a, b)| (usize::from_str_radix(a, 16), usize::from_str_radix(b, 16))) else { continue };
        // V3D reaches the first gigabyte.
        let end = (to + 1).min(1 << 30);
        if from >= end {
            continue;
        }
        let map = memory.map(from as u32, end - from)?;
        if let Some(page) = (0..end - from).step_by(4096).find(|&page| (0..4).all(|n| map.read(page + n * 4) == mark[n])) {
            (0..4).for_each(|n| unsafe { words.add(n).write_volatile(0) });
            return Ok((from + page) as u32);
        }
    }
    Err(io::Error::other("a buffer of the display driver is not in the memory that V3D reaches"))
}

/// The firmware's heap, by property tags:
/// https://github.com/raspberrypi/firmware/wiki/Mailbox-property-interface
struct Mailbox(File);
/// Handles of a process that did not get to free them.
const HANDLES: &str = "/run/threert-vc4.handles";
impl Mailbox {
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
    /// A block's handle and bus address.
    fn alloc(&self, size: usize) -> io::Result<(u32, u32)> {
        for handle in fs::read_to_string(HANDLES).unwrap_or_default().split_whitespace().filter_map(|h| h.parse().ok()) {
            self.free(handle);
        }
        // Flags: DIRECT (uncached alias) | NO_INIT.
        let handle = self.property(0x3000c, &[size as u32, 4096, (1 << 2) | (1 << 5)])?;
        if handle == 0 {
            return Err(io::Error::other(format!("the firmware has no {size} contiguous bytes")));
        }
        fs::write(HANDLES, handle.to_string())?;
        match self.property(0x3000d, &[handle])? {
            0 => {
                self.free(handle);
                Err(io::Error::other("the firmware did not lock the block"))
            }
            bus => Ok((handle, bus | BUS_ALIAS)),
        }
    }
    fn free(&self, handle: u32) {
        let _ = self.property(0x3000e, &[handle]);
        let _ = self.property(0x3000f, &[handle]);
        let _ = fs::remove_file(HANDLES);
    }
}

/// Whose memory a heap is.
enum Owner {
    Process,
    Firmware(Mailbox, u32),
    Card(File, Vec<Dumb>),
}

/// Memory for the GPU, carved up front to back: one stretch of addresses for
/// the CPU, and contiguous pieces behind it.
pub struct Heap {
    owner: Owner,
    pub map: Arc<Mapping>,
    /// First byte, size and bus address of each piece.
    pieces: Vec<(usize, usize, u32)>,
    size: usize,
    used: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct Block {
    pub offset: usize,
    pub bus: u32,
    pub size: usize,
}

/// A row of a dumb buffer, the step of its size.
const ROW: usize = 4096 * 4;
impl Heap {
    pub fn new(size: usize) -> io::Result<Self> {
        let size = size.next_multiple_of(ROW);
        Self::firmware(size).or_else(|firmware| Self::card(size).map_err(|e| io::Error::other(format!("{e}; {firmware}"))))
    }
    fn firmware(size: usize) -> io::Result<Self> {
        let mailbox = Mailbox(OpenOptions::new().read(true).write(true).open("/dev/vcio")?);
        let (handle, bus) = mailbox.alloc(size)?;
        let owner = Owner::Firmware(mailbox, handle);
        match DevMem::open().and_then(|m| m.map(bus & !BUS_ALIAS, size)) {
            Ok(map) => Ok(Self { owner, map: Arc::new(map), pieces: vec![(0, size, bus)], size, used: 0 }),
            Err(e) => {
                release(&owner);
                Err(e)
            }
        }
    }
    /// Pieces are as large as the CMA region allows; a block lies in one.
    fn card(size: usize) -> io::Result<Self> {
        let card = OpenOptions::new().read(true).write(true).open("/dev/dri/card0")?;
        // The first to open the card may set modes: leave that to `kms.rs`.
        unsafe { libc::ioctl(card.as_raw_fd(), (0x64 << 8 | 0x1f) as _) };
        let at = unsafe { libc::mmap(std::ptr::null_mut(), size, libc::PROT_NONE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0) };
        if at == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        let map = Arc::new(Mapping { at: at.cast(), len: size });
        let (mut pieces, mut dumbs) = (Vec::new(), Vec::new());
        let (mut made, mut next) = (0, size);
        while made < size {
            next = next.min(size - made).next_multiple_of(ROW);
            match Dumb::new(&card, [4096, (next / ROW) as u32]) {
                Ok(piece) => {
                    let at = piece.map(&card, unsafe { map.at.add(made) })?;
                    pieces.push((made, piece.size, physical(at)? | BUS_ALIAS));
                    dumbs.push(piece);
                    made += next;
                }
                Err(error) if next <= 4 << 20 => return Err(io::Error::other(format!("{} MB of memory for the GPU, of {}: {error}", made >> 20, size >> 20))),
                Err(_) => next /= 2,
            }
        }
        Ok(Self { owner: Owner::Card(card, dumbs), map, pieces, size, used: 0 })
    }
    /// Ordinary memory in one piece, for `soft.rs`.
    pub fn plain(size: usize) -> io::Result<Self> {
        let size = size.next_multiple_of(4096);
        let at = unsafe { libc::mmap(std::ptr::null_mut(), size, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0) };
        if at == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        Ok(Self { owner: Owner::Process, map: Arc::new(Mapping { at: at.cast(), len: size }), pieces: vec![(0, size, BUS_ALIAS)], size, used: 0 })
    }
    pub fn alloc(&mut self, size: usize, align: usize) -> io::Result<Block> {
        let full = size.next_multiple_of(16);
        for (first, length, bus) in &self.pieces {
            let offset = self.used.max(*first).next_multiple_of(align.max(16));
            if offset + full <= first + length {
                self.used = offset + full;
                return Ok(Block { offset, bus: bus + (offset - first) as u32, size });
            }
        }
        Err(io::Error::other(format!("GPU memory: {size} bytes do not fit, {} of {} used", self.used, self.size)))
    }
    /// All of it in a file, and where its pieces are for the GPU.
    pub fn keep(&self, path: &str) -> io::Result<String> {
        fs::write(path, self.map.bytes())?;
        Ok(self.pieces.iter().map(|(first, size, bus)| format!(" {first:#x}+{size:#x} is at {bus:#x}")).collect())
    }
    pub fn upload(&mut self, bytes: &[u8], align: usize) -> io::Result<Block> {
        let block = self.alloc(bytes.len(), align)?;
        self.map.copy(block.offset, bytes);
        Ok(block)
    }
    pub fn used(&self) -> usize {
        self.used
    }
    pub fn pieces(&self) -> Vec<(usize, u32)> {
        self.pieces.iter().map(|&(_, size, bus)| (size, bus)).collect()
    }
}
fn release(owner: &Owner) {
    match owner {
        Owner::Process => {}
        Owner::Firmware(mailbox, handle) => mailbox.free(*handle),
        Owner::Card(card, pieces) => pieces.iter().for_each(|p| p.free(card)),
    }
}
impl Drop for Heap {
    fn drop(&mut self) {
        release(&self.owner);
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
