//! Thread-local CUDA storage. Each transfer fences only our nonblocking stream.
use std::{
    ffi::{c_char, c_int, c_void, CStr},
    io, ptr, slice,
};

type Handle = *mut c_void;
#[cfg_attr(windows, link(name = "nvcuda", kind = "raw-dylib"))]
#[cfg_attr(target_os = "linux", link(name = "cuda"))]
unsafe extern "system" {
    fn cuInit(flags: u32) -> c_int;
    fn cuDeviceGet(device: *mut i32, index: i32) -> c_int;
    fn cuDeviceGetName(name: *mut c_char, len: i32, device: i32) -> c_int;
    fn cuDevicePrimaryCtxRetain(ctx: *mut Handle, device: i32) -> c_int;
    fn cuDevicePrimaryCtxRelease_v2(device: i32) -> c_int;
    fn cuCtxPushCurrent_v2(ctx: Handle) -> c_int;
    fn cuCtxPopCurrent_v2(ctx: *mut Handle) -> c_int;
    fn cuStreamCreate(stream: *mut Handle, flags: u32) -> c_int;
    fn cuStreamSynchronize(stream: Handle) -> c_int;
    fn cuStreamDestroy_v2(stream: Handle) -> c_int;
    fn cuMemAlloc_v2(dst: *mut u64, size: usize) -> c_int;
    fn cuMemFree_v2(dst: u64) -> c_int;
    fn cuMemAllocHost_v2(dst: *mut Handle, size: usize) -> c_int;
    fn cuMemFreeHost(dst: Handle) -> c_int;
    fn cuMemcpyDtoHAsync_v2(dst: Handle, src: u64, size: usize, stream: Handle) -> c_int;
    fn cuMemcpyHtoDAsync_v2(dst: u64, src: *const c_void, size: usize, stream: Handle) -> c_int;
    fn cuGetErrorName(code: i32, name: *mut *const c_char) -> c_int;
}

fn check(code: i32, op: &str) -> io::Result<()> {
    if code == 0 {
        return Ok(());
    }
    let mut p = ptr::null();
    // CUDA owns the returned static string.
    unsafe {
        cuGetErrorName(code, &mut p);
    }
    let name = if p.is_null() {
        "unknown"
    } else {
        unsafe { CStr::from_ptr(p) }.to_str().unwrap_or("invalid")
    };
    Err(io::Error::other(format!("{op}: {name} ({code})")))
}

pub struct Buffers {
    device: i32,
    pushed: bool,
    stream: Handle,
    gpu: u64,
    host: Handle,
    len: usize,
    failed: bool,
}

impl Buffers {
    pub fn new(index: i32, len: usize) -> io::Result<Self> {
        if len == 0 || len > isize::MAX as usize {
            return Err(io::Error::other("bad allocation size"));
        }
        // Raw pointer fields keep this owner on the thread that pushed the context.
        unsafe {
            check(cuInit(0), "init")?;
            let mut device = 0;
            check(cuDeviceGet(&mut device, index), "device")?;
            let mut name = [0 as c_char; 256];
            check(cuDeviceGetName(name.as_mut_ptr(), 255, device), "name")?;
            eprintln!(
                "GPU {index}: {}",
                CStr::from_ptr(name.as_ptr()).to_string_lossy()
            );
            let mut ctx = ptr::null_mut();
            check(cuDevicePrimaryCtxRetain(&mut ctx, device), "retain context")?;
            let mut b = Self {
                device,
                pushed: false,
                stream: ptr::null_mut(),
                gpu: 0,
                host: ptr::null_mut(),
                len,
                failed: false,
            };
            check(cuCtxPushCurrent_v2(ctx), "push context")?;
            b.pushed = true;
            check(cuStreamCreate(&mut b.stream, 1), "create stream")?;
            check(cuMemAlloc_v2(&mut b.gpu, len), "allocate device")?;
            check(cuMemAllocHost_v2(&mut b.host, len), "allocate pinned")?;
            ptr::write_bytes(b.host.cast::<u8>(), 0, len);
            b.upload(0, len)?;
            Ok(b)
        }
    }

    /// CUDA device address for binding a producer or consumer to this allocation.
    /// Keep this owner alive, fence producers before sending, and drain consumers
    /// before overwriting the range or dropping the owner. Never free this pointer.
    pub fn device_ptr(&self) -> u64 {
        self.gpu
    }

    pub fn host(&mut self) -> &mut [u8] {
        assert!(!self.failed);
        // The allocation is initialized. No DMA can be outstanding on success.
        unsafe { slice::from_raw_parts_mut(self.host.cast(), self.len) }
    }

    pub fn upload(&mut self, offset: usize, len: usize) -> io::Result<()> {
        self.transfer(offset, len, true)
    }
    pub fn download(&mut self, offset: usize, len: usize) -> io::Result<()> {
        self.transfer(offset, len, false)
    }
    fn transfer(&mut self, offset: usize, len: usize, upload: bool) -> io::Result<()> {
        if self.failed || offset > self.len || len > self.len - offset || len == 0 {
            return Err(io::Error::other("invalid copy range or failed stream"));
        }
        // Both spans are in bounds and exclusively borrowed until the fence.
        self.failed = true;
        unsafe {
            let host = self.host.cast::<u8>().add(offset).cast();
            let gpu = self.gpu + offset as u64;
            if upload {
                check(cuMemcpyHtoDAsync_v2(gpu, host, len, self.stream), "H2D")?;
            } else {
                check(cuMemcpyDtoHAsync_v2(host, gpu, len, self.stream), "D2H")?;
            }
            check(cuStreamSynchronize(self.stream), "copy completion")?;
        }
        self.failed = false;
        Ok(())
    }
}

impl Drop for Buffers {
    fn drop(&mut self) {
        unsafe {
            if !self.stream.is_null() {
                // On an unconfirmed drain the process must retain all storage until exit.
                if cuStreamSynchronize(self.stream) != 0 {
                    return;
                }
                cuStreamDestroy_v2(self.stream);
            }
            if self.gpu != 0 {
                cuMemFree_v2(self.gpu);
            }
            if !self.host.is_null() {
                cuMemFreeHost(self.host);
            }
            if self.pushed {
                let mut ctx = ptr::null_mut();
                cuCtxPopCurrent_v2(&mut ctx);
            }
            cuDevicePrimaryCtxRelease_v2(self.device);
        }
    }
}
