//! The panel: dumb buffers the V3D block renders into, flipped at vblank.
use crate::{
    gpu::Target,
    mem::{DevMem, BUS_ALIAS},
};
use drm::{
    buffer::{Buffer, DrmFourcc},
    control::{connector, crtc, dumbbuffer::DumbBuffer, framebuffer, Device as ControlDevice, Event, FbCmd2Flags, Mode, PageFlipFlags},
    Device,
};
use std::{
    time::Duration,
    fs::{File, OpenOptions},
    io,
    os::fd::{AsFd, BorrowedFd},
};

struct Card(File);
impl AsFd for Card {
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.0.as_fd()
    }
}
impl Device for Card {}
impl ControlDevice for Card {}

/// The format whose first byte is red, the order the tile buffer writes.
struct Xbgr<'a>(&'a DumbBuffer, [u32; 2]);
impl drm::buffer::PlanarBuffer for Xbgr<'_> {
    fn size(&self) -> (u32, u32) {
        (self.1[0], self.1[1])
    }
    fn format(&self) -> DrmFourcc {
        DrmFourcc::Xbgr8888
    }
    fn modifier(&self) -> Option<drm::buffer::DrmModifier> {
        None
    }
    fn pitches(&self) -> [u32; 4] {
        [self.0.pitch(), 0, 0, 0]
    }
    fn handles(&self) -> [Option<drm::buffer::Handle>; 4] {
        [Some(self.0.handle()), None, None, None]
    }
    fn offsets(&self) -> [u32; 4] {
        [0; 4]
    }
}

pub struct Page {
    buffer: DumbBuffer,
    fb: framebuffer::Handle,
    /// The V3D block's address of the first pixel.
    pub bus: u32,
}

pub struct Panel {
    card: Card,
    crtc: crtc::Handle,
    connector: connector::Handle,
    mode: Mode,
    old: crtc::Info,
    pub size: [u32; 2],
    pub pitch: u32,
    pub pages: Vec<Page>,
    lit: bool,
    pending: bool,
    /// When the last flip happened, on the monotonic clock.
    shown: Duration,
}

/// The CMA region, from the kernel's log line at boot.
const CMA: (u32, usize) = (0x0a40_0000, 64 << 20);

impl Panel {
    pub fn open(mem: &DevMem, pages: usize) -> io::Result<Self> {
        let card = Card(OpenOptions::new().read(true).write(true).open("/dev/dri/card0")?);
        let resources = card.resource_handles()?;
        let output = resources
            .connectors()
            .iter()
            .filter_map(|&c| card.get_connector(c, false).ok())
            .find(|c| c.state() == connector::State::Connected && !c.modes().is_empty())
            .ok_or_else(|| io::Error::other("no connected display"))?;
        let mode = output.modes()[0];
        let encoder = card.get_encoder(output.current_encoder().or(output.encoders().first().copied()).ok_or_else(|| io::Error::other("no encoder"))?)?;
        let crtc = encoder.crtc().or_else(|| resources.filter_crtcs(encoder.possible_crtcs()).first().copied()).ok_or_else(|| io::Error::other("no CRTC"))?;
        let old = card.get_crtc(crtc)?;
        let size = [mode.size().0 as u32, mode.size().1 as u32];
        let mut panel = Self { card, crtc, connector: output.handle(), mode, old, size, pitch: 0, pages: Vec::new(), lit: false, pending: false, shown: Duration::ZERO };
        let cma = mem.map(CMA.0, CMA.1)?;
        for n in 0..pages {
            // Texture units read plain rows when a power of two apart (HW-2898).
            let mut buffer = panel.card.create_dumb_buffer((size[0].next_power_of_two(), size[1]), DrmFourcc::Xrgb8888, 32)?;
            panel.pitch = buffer.pitch();
            // KMS does not tell a buffer's address: write a mark and look for it.
            let mark = [0x7ec0_0000 ^ n as u32, std::process::id(), 0x5eed_c0de, 0x1234_0000 + n as u32];
            {
                let mut map = panel.card.map_dumb_buffer(&mut buffer)?;
                map.fill(0);
                for (bytes, word) in map.chunks_exact_mut(4).zip(mark) {
                    bytes.copy_from_slice(&word.to_le_bytes());
                }
            }
            #[cfg(target_arch = "aarch64")]
            unsafe {
                std::arch::asm!("dsb sy")
            };
            let at = (0..CMA.1).step_by(4096).find(|&at| (0..4).all(|w| cma.read(at + w * 4) == mark[w]));
            let at = at.ok_or_else(|| io::Error::other("a dumb buffer is not in the CMA region"))?;
            let fb = panel.card.add_planar_framebuffer(&Xbgr(&buffer, size), FbCmd2Flags::empty())?;
            panel.pages.push(Page { buffer, fb, bus: (CMA.0 + at as u32) | BUS_ALIAS });
        }
        Ok(panel)
    }
    pub fn target(&self, page: usize) -> Target {
        Target { row: self.pitch / 4, ..Target::new(self.pages[page].bus, self.size) }
    }
    /// Shows `page` at the next vblank. Waits for the flip before it, if that
    /// one is still to come.
    pub fn flip(&mut self, page: usize) -> io::Result<()> {
        self.wait()?;
        let fb = self.pages[page].fb;
        if self.lit {
            self.card.page_flip(self.crtc, fb, PageFlipFlags::EVENT, None)?;
            self.pending = true;
        } else {
            self.card.set_crtc(self.crtc, Some(fb), (0, 0), &[self.connector], Some(self.mode))?;
            self.lit = true;
        }
        Ok(())
    }
    pub fn wait(&mut self) -> io::Result<()> {
        while self.pending {
            for event in self.card.receive_events()? {
                if let Event::PageFlip(flip) = event {
                    self.pending = false;
                    self.shown = flip.duration;
                }
            }
        }
        Ok(())
    }
    /// As `flip`, `refreshes` or more after the flip before it.
    pub fn flip_after(&mut self, page: usize, refreshes: u32) -> io::Result<()> {
        self.wait()?;
        if refreshes > 1 {
            let mut now = libc::timespec { tv_sec: 0, tv_nsec: 0 };
            unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut now) };
            let now = Duration::new(now.tv_sec as u64, now.tv_nsec as u32);
            // Into the refresh before the one to show at.
            let at = self.shown + self.refresh().mul_f32(refreshes as f32 - 0.8);
            std::thread::sleep(at.saturating_sub(now));
        }
        self.flip(page)
    }
    pub fn refresh(&self) -> Duration {
        Duration::from_secs_f32(1.0 / self.mode.vrefresh().max(1) as f32)
    }
    pub fn pixels(&mut self, page: usize) -> io::Result<Vec<u8>> {
        let map = self.card.map_dumb_buffer(&mut self.pages[page].buffer)?;
        Ok(map.to_vec())
    }
}
impl Drop for Panel {
    fn drop(&mut self) {
        let _ = self.wait();
        if self.card.set_crtc(self.crtc, self.old.framebuffer(), self.old.position(), &[self.connector], self.old.mode()).is_err() {
            let _ = self.card.set_crtc(self.crtc, None, (0, 0), &[], None);
        }
        for page in self.pages.drain(..) {
            let _ = self.card.destroy_framebuffer(page.fb);
            let _ = self.card.destroy_dumb_buffer(page.buffer);
        }
    }
}
