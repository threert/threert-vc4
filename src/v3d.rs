//! The V3D block's registers. Register names and bits: VideoCoreIV-AG100-R,
//! section 10.
//!
//! The kernel's vc4 driver stays bound. Its interrupt handler and its reset
//! timer act on jobs in its own queue, which stays empty while no GLES program
//! runs, so this program has the block to itself once it holds the power
//! domain on and masks the interrupts. Dropping `V3d` lets the domain suspend;
//! the driver sets every register again when it resumes.
use crate::mem::{DevMem, Mapping};
use std::{
    fs, io,
    time::{Duration, Instant},
};

const PHYS: u32 = 0x3fc0_0000;
const POWER: &str = "/sys/devices/platform/soc/3fc00000.v3d/power";

const IDENT0: usize = 0x000;
const L2CACTL: usize = 0x020;
const SLCACTL: usize = 0x024;
const INTCTL: usize = 0x030;
const INTDIS: usize = 0x038;
const CT0CS: usize = 0x100;
const CT0EA: usize = 0x108;
const CT0CA: usize = 0x110;
const PCS: usize = 0x130;
const BFC: usize = 0x134;
const RFC: usize = 0x138;
const BPCS: usize = 0x304;
const VPMBASE: usize = 0x504;
const PCTRC: usize = 0x670;
const PCTRE: usize = 0x674;
const PCTR0: usize = 0x680;
const ERRSTAT: usize = 0xf20;
/// What the block says of its inside: the scoreboard, the front end's four, both lists' return addresses and what is left of
/// their primitives, the vertex memory's allocator and the queue of user programs.
const INSIDE: [(usize, &str); 16] = [
    (0x118, "ra0"),
    (0x11c, "ra1"),
    (0x120, "lc0"),
    (0x124, "lc1"),
    (0x128, "pc0"),
    (0x12c, "pc1"),
    (0x310, "bxcf"),
    (0x43c, "srqcs"),
    (0x500, "vpacntl"),
    (0xe0c, "dbssr"),
    (0xf00, "dbge"),
    (0xf04, "fdbgo"),
    (0xf08, "fdbgb"),
    (0xf0c, "fdbgr"),
    (0xf10, "fdbgs"),
    (0x024, "slcactl"),
];
/// The semaphore between the two lists counts so many pictures that are binned and not begun.
const AHEAD: u8 = 7;

/// Performance counter sources, table 82.
pub const COUNTERS: [(u32, &str); 16] = [
    (3, "quads"),
    (2, "early-z rejected quads"),
    (6, "quads passing z"),
    (13, "qpu idle"),
    (14, "qpu vertex"),
    (15, "qpu fragment"),
    (16, "qpu valid instr"),
    (17, "qpu tmu stall"),
    (18, "qpu scoreboard stall"),
    (19, "qpu varying stall"),
    (21, "icache miss"),
    (23, "uniform miss"),
    (24, "tex quads"),
    (25, "tex cache miss"),
    (28, "l2 hit"),
    (29, "l2 miss"),
];

pub struct V3d {
    regs: Mapping,
}

impl V3d {
    pub fn open(mem: &DevMem) -> io::Result<Self> {
        let is = |state: &str| Ok::<_, io::Error>(fs::read_to_string(format!("{POWER}/runtime_status"))?.trim() == state);
        // Only without power does a block that hung forget all of it. Somebody else may be using it, and then it stays on.
        fs::write(format!("{POWER}/control"), "auto")?;
        let start = Instant::now();
        while !is("suspended")? && start.elapsed() < Duration::from_millis(500) {
            std::thread::sleep(Duration::from_millis(5));
        }
        fs::write(format!("{POWER}/control"), "on")?;
        let start = Instant::now();
        while !is("active")? {
            if start.elapsed() > Duration::from_secs(1) {
                let _ = fs::write(format!("{POWER}/control"), "auto");
                return Err(io::Error::other("the V3D power domain did not come up"));
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        let v3d = Self { regs: mem.map(PHYS, 4096)? };
        let ident = v3d.regs.read(IDENT0);
        if ident != 0x0244_3356 {
            return Err(io::Error::other(format!("V3D ident {ident:#x}")));
        }
        v3d.reset();
        Ok(v3d)
    }
    pub fn ident(&self) -> [u32; 3] {
        [0, 4, 8].map(|o| self.regs.read(IDENT0 + o))
    }
    fn reset(&self) {
        self.regs.write(INTDIS, 0xf);
        for thread in 0..2 {
            self.regs.write(CT0CS + 4 * thread, 1 << 15);
        }
        self.regs.write(INTCTL, 0xf);
        self.regs.write(VPMBASE, 0);
        self.regs.write(BFC, 1);
        self.regs.write(RFC, 1);
        self.clear_caches();
    }
    /// After the CPU changed code, uniforms, textures or vertices.
    pub fn clear_caches(&self) {
        self.regs.write(L2CACTL, 1 << 2);
        self.regs.write(SLCACTL, 0x0f0f_0f0f);
    }
    /// After the GPU made a picture that the next list reads. The binner may be at work on another: what it reads by itself,
    /// code and uniforms, stays, as the kernel's driver has it too.
    pub fn clear_pictures(&self) {
        self.regs.write(L2CACTL, 1 << 2);
        self.regs.write(SLCACTL, 0x0f0f_0000);
    }
    /// Waits until the semaphore has room for one more picture: past its end it would start at none, and the renderer would wait for ever.
    pub fn wait_room(&self, timeout: Duration) -> io::Result<()> {
        let start = Instant::now();
        while self.flushes().wrapping_sub(self.frames()) >= AHEAD {
            if start.elapsed() > timeout {
                return Err(io::Error::new(io::ErrorKind::TimedOut, format!("no picture begun\n{}", self.state())));
            }
            std::thread::sleep(Duration::from_micros(50));
        }
        Ok(())
    }
    /// Starts control list executor `thread` (0 bins, 1 renders).
    pub fn run(&self, thread: usize, start: u32, end: u32) {
        // Every store before this one reaches memory first.
        #[cfg(target_arch = "aarch64")]
        unsafe {
            std::arch::asm!("dsb sy")
        };
        self.regs.write(CT0CA + 4 * thread, start);
        self.regs.write(CT0EA + 4 * thread, end);
    }
    pub fn frames(&self) -> u8 {
        self.regs.read(RFC) as u8
    }
    pub fn flushes(&self) -> u8 {
        self.regs.read(BFC) as u8
    }
    /// Bytes left of the binner's current block.
    pub fn pool_left(&self) -> u32 {
        self.regs.read(BPCS)
    }
    /// Waits until the flush counter reaches `flushes`: the end of a tile list. `TimedOut` is a block that hangs.
    pub fn wait_flush(&self, flushes: u8, timeout: Duration) -> io::Result<()> {
        let start = Instant::now();
        while self.flushes() != flushes {
            if start.elapsed() > timeout {
                return Err(io::Error::new(io::ErrorKind::TimedOut, format!("no end of binning\n{}", self.state())));
            }
            std::thread::sleep(Duration::from_micros(50));
        }
        Ok(())
    }
    /// Waits until the frame counter reaches `frames`; the state of the block on
    /// a timeout. A frame is milliseconds, so the wait sleeps.
    pub fn wait_frame(&self, frames: u8, timeout: Duration) -> io::Result<()> {
        let start = Instant::now();
        while self.frames() != frames {
            for thread in 0..2 {
                if self.regs.read(CT0CS + 4 * thread) & (1 << 3) != 0 {
                    return Err(io::Error::other(format!("control list error\n{}", self.state())));
                }
            }
            if start.elapsed() > timeout {
                return Err(io::Error::new(io::ErrorKind::TimedOut, format!("no end of frame\n{}", self.state())));
            }
            std::thread::sleep(Duration::from_micros(50));
        }
        Ok(())
    }
    pub fn state(&self) -> String {
        let r = |o| self.regs.read(o);
        let inside: String = INSIDE.iter().map(|(at, name)| format!(" {name} {:#x}", r(*at))).collect();
        format!(
            "bin cs {:#x} ca {:#x} ea {:#x} | render cs {:#x} ca {:#x} ea {:#x} | pcs {:#x} int {:#x} bfc {} rfc {} pool left {:#x} err {:#x} |{inside}",
            r(CT0CS), r(CT0CA), r(CT0EA), r(CT0CS + 4), r(CT0CA + 4), r(CT0EA + 4), r(PCS), r(INTCTL), r(BFC), r(RFC), r(BPCS), r(ERRSTAT)
        )
    }
    pub fn start_counters(&self) {
        self.regs.write(PCTRE, 0);
        for (n, (source, _)) in COUNTERS.iter().enumerate() {
            self.regs.write(PCTR0 + 8 * n + 4, *source);
        }
        self.regs.write(PCTRC, 0xffff);
        self.regs.write(PCTRE, 0x8000_ffff);
    }
    pub fn counters(&self) -> [u32; 16] {
        std::array::from_fn(|n| self.regs.read(PCTR0 + 8 * n))
    }
}
impl Drop for V3d {
    fn drop(&mut self) {
        self.reset();
        self.regs.write(PCTRE, 0);
        let _ = fs::write(format!("{POWER}/control"), "auto");
    }
}
