//! The compiled script (ThreeRT's console/ps3/aot/aot.h), which build.rs links.
use std::{
    ffi::{c_char, c_int, CStr},
    io,
};
pub use threert_still::script::{Pad, Script};
use threert_still::script::{Calls, Config};

#[cfg(app)]
unsafe extern "C" {
    fn aot_boot(config: *const Config) -> *const c_char;
    fn aot_frame(args: *const f64, count: c_int) -> *const c_char;
    fn aot_idle();
}
#[cfg(not(app))]
mod none {
    use super::*;
    pub unsafe extern "C" fn aot_boot(_: *const Config) -> *const c_char {
        c"this program has no script in it: build it with AOT_APP".as_ptr()
    }
    pub unsafe extern "C" fn aot_frame(_: *const f64, _: c_int) -> *const c_char {
        std::ptr::null()
    }
    pub unsafe extern "C" fn aot_idle() {}
}
#[cfg(not(app))]
use none::*;

#[unsafe(no_mangle)]
extern "C" fn aot_log(line: *const c_char) {
    println!("{}", unsafe { CStr::from_ptr(line) }.to_string_lossy());
}

/// The one script of the process, with its files in `dir`. `stack` is a variable of a function that every call to it comes
/// from. `far` is the first picture of a game that runs apart from it.
pub fn start(dir: &str, stack: &mut u64, far: Vec<u8>) -> io::Result<Script> {
    unsafe { Script::start(Calls { boot: aot_boot, frame: aot_frame, idle: aot_idle }, &format!("{dir}/"), std::ptr::from_mut(stack).cast(), far) }
}
