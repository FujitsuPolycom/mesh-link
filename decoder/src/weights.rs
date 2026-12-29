//! Load the local stage directly from bounded file ranges into one resident allocation.
use mesh_link::Buffers;
use std::{
    ffi::c_void,
    fs::File,
    io::{self, Read, Seek, SeekFrom},
    path::PathBuf,
};

#[cfg_attr(windows, link(name = "nvcuda", kind = "raw-dylib"))]
#[cfg_attr(target_os = "linux", link(name = "cuda"))]
unsafe extern "system" {
    fn cuMemGetInfo_v2(free: *mut usize, total: *mut usize) -> i32;
    fn cuMemAlloc_v2(dst: *mut u64, size: usize) -> i32;
    fn cuMemFree_v2(dst: u64) -> i32;
    fn cuMemcpyHtoD_v2(dst: u64, src: *const c_void, size: usize) -> i32;
}

fn checked(rc: i32) -> io::Result<()> {
    if rc == 0 {
        Ok(())
    } else {
        Err(io::Error::other(format!("CUDA weight load failed ({rc})")))
    }
}

struct Span {
    path: PathBuf,
    offset: u64,
    size: usize,
}

fn spans(model: &str, role: &str) -> io::Result<Vec<Span>> {
    if model.starts_with("mistral") {
        let root = if role == "first" {
            PathBuf::from(".")
        } else {
            PathBuf::from("../../models/Mistral-Small-24B-Instruct-2501")
        };
        let manifest = std::fs::read_to_string(format!("{model}.{role}.map"))?;
        let mut ranges = vec![];
        for line in manifest.lines() {
            let bad = || io::Error::other("invalid tensor span");
            let mut fields = line.split_whitespace();
            let name = fields.next().ok_or_else(bad)?;
            if !name.ends_with(".safetensors")
                || !name
                    .bytes()
                    .all(|x| x.is_ascii_alphanumeric() || x == b'-' || x == b'.')
            {
                return Err(bad());
            }
            let offset = fields.next().ok_or_else(bad)?.parse().map_err(|_| bad())?;
            let size = fields.next().ok_or_else(bad)?.parse().map_err(|_| bad())?;
            if size == 0 || fields.next().is_some() {
                return Err(bad());
            }
            ranges.push(Span {
                path: root.join(name),
                offset,
                size,
            });
        }
        Ok(ranges)
    } else {
        let mut ranges = vec![];
        for side in ["first", "last"] {
            if role != "full" && role != side {
                continue;
            }
            let path = PathBuf::from(format!("{model}.{side}"));
            let size = path.metadata()?.len() as usize;
            ranges.push(Span {
                path,
                offset: 0,
                size,
            });
        }
        Ok(ranges)
    }
}

pub struct Weights(u64);
impl Weights {
    pub fn address(&self) -> u64 {
        self.0
    }
    pub fn load(name: &str, role: &str, bytes: usize, state: &mut Buffers) -> io::Result<Self> {
        let ranges = spans(name, role)?;
        if ranges
            .iter()
            .try_fold(0usize, |total, r| total.checked_add(r.size))
            != Some(bytes)
        {
            return Err(io::Error::other("incorrect total stage size"));
        }
        let (mut free, mut total, mut address) = (0, 0, 0);
        // The state buffer owns the current primary context for the lifetime of this stage.
        unsafe { checked(cuMemGetInfo_v2(&mut free, &mut total))? };
        if bytes + (256 << 20) > free {
            return Err(io::Error::other(format!(
                "stage needs {bytes} bytes plus headroom, {free} free"
            )));
        }
        unsafe { checked(cuMemAlloc_v2(&mut address, bytes))? };
        let weights = Self(address);
        let mut loaded = 0;
        // Reuse pinned activation staging before any graph can reference it.
        let buf = state.host();
        for span in ranges {
            let mut f = File::open(&span.path)?;
            let length = f.metadata()?.len();
            if span
                .offset
                .checked_add(span.size as u64)
                .is_none_or(|end| end > length)
            {
                return Err(io::Error::other("tensor extends outside shard"));
            }
            f.seek(SeekFrom::Start(span.offset))?;
            let mut left = span.size;
            while left > 0 {
                let size = left.min(buf.len()).min(16 << 20);
                f.read_exact(&mut buf[..size])?;
                // This synchronous copy from pinned memory completes before reuse.
                unsafe {
                    checked(cuMemcpyHtoD_v2(
                        address + loaded as u64,
                        buf.as_ptr().cast(),
                        size,
                    ))?
                };
                loaded += size;
                left -= size;
            }
        }
        buf.fill(0);
        let mut after = 0;
        unsafe { checked(cuMemGetInfo_v2(&mut after, &mut total))? };
        println!("VRAM {loaded} {free} {after} {total}");
        Ok(weights)
    }
}
impl Drop for Weights {
    fn drop(&mut self) {
        // The caller drops the synchronized graph before the weights and context.
        unsafe {
            cuMemFree_v2(self.0);
        }
    }
}
