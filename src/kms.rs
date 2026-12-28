//! The panel: dumb buffers the V3D block renders into, flipped at vblank.
use threert_still::Meter;
use crate::{
    gpu::Target,
    mem::{physical, BUS_ALIAS},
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
    /// The program's, for as long as it runs.
    at: usize,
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
    /// When the last flip happened, on the monotonic clock, and when it was due.
    shown: Duration,
    due: Duration,
}

impl Panel {
    pub fn open(pages: usize) -> io::Result<Self> {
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
        let mut panel = Self { card, crtc, connector: output.handle(), mode, old, size, pitch: 0, pages: Vec::new(), lit: false, pending: false, shown: Duration::ZERO, due: Duration::ZERO };
        for _ in 0..pages {
            // Texture units read plain rows when a power of two apart (HW-2898).
            let mut buffer = panel.card.create_dumb_buffer((size[0].next_power_of_two(), size[1]), DrmFourcc::Xrgb8888, 32)?;
            panel.pitch = buffer.pitch();
            let (bus, at) = {
                let mut map = panel.card.map_dumb_buffer(&mut buffer)?;
                map.fill(0);
                let at = map.as_mut_ptr();
                let bus = physical(at)? | BUS_ALIAS;
                std::mem::forget(map);
                (bus, at as usize)
            };
            let fb = panel.card.add_planar_framebuffer(&Xbgr(&buffer, size), FbCmd2Flags::empty())?;
            panel.pages.push(Page { buffer, fb, bus, at });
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
    /// As `flip`, `refreshes` after the time the flip before it was due at. So a
    /// frame that came a refresh late is followed by one that comes earlier.
    pub fn flip_after(&mut self, page: usize, refreshes: u32) -> io::Result<()> {
        self.wait()?;
        if refreshes > 1 {
            let mut now = libc::timespec { tv_sec: 0, tv_nsec: 0 };
            unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut now) };
            let now = Duration::new(now.tv_sec as u64, now.tv_nsec as u32);
            let refresh = self.refresh();
            let behind = (self.shown.saturating_sub(self.due).as_secs_f32() / refresh.as_secs_f32()).round();
            // More is not made up for.
            let behind = if behind > refreshes as f32 { 0.0 } else { behind };
            self.due = self.shown + refresh.mul_f32(refreshes as f32 - behind);
            // Into the refresh before the one to show at.
            std::thread::sleep(self.due.saturating_sub(refresh.mul_f32(0.8)).saturating_sub(now));
        }
        self.flip(page)
    }
    /// When the last flip happened, in µs on the monotonic clock.
    pub fn shown(&self) -> u64 {
        self.shown.as_micros() as u64
    }
    pub fn refresh(&self) -> Duration {
        Duration::from_secs_f32(1.0 / self.mode.vrefresh().max(1) as f32)
    }
    /// A few pixels of a picture that is done, for the meter: other ones in each frame.
    pub fn glance(&self, page: usize, frame: usize) -> Vec<[u8; 3]> {
        let at = self.pages[page].at as *const u8;
        let look = |[x, y]: [usize; 2]| {
            // The pages are as wide as `pitch` and as high as `size` says.
            let [r, g, b, _] = unsafe { at.add(y * self.pitch as usize + x * 4).cast::<u32>().read_volatile() }.to_le_bytes();
            [r, g, b]
        };
        Meter::places(self.size.map(|n| n as usize), frame).map(look).collect()
    }
    pub fn greys(&self, page: usize, frame: usize) -> Vec<u8> {
        self.glance(page, frame).into_iter().map(Meter::grey).collect()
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
