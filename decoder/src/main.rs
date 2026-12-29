use mesh_link::Buffers;
mod weights;
use std::{
    env,
    ffi::{c_void, CString},
    io::{Read, Write},
    net::{TcpListener, TcpStream},
    ptr::null_mut,
    time::{Duration, Instant},
};
type P = *mut c_void;
#[cfg_attr(windows, link(name = "nvcuda", kind = "raw-dylib"))]
#[cfg_attr(target_os = "linux", link(name = "cuda"))]
unsafe extern "system" {
    fn cuModuleLoad(m: *mut P, name: *const i8) -> i32;
    fn cuModuleGetFunction(f: *mut P, m: P, name: *const i8) -> i32;
    fn cuLaunchKernel(
        f: P,
        x: u32,
        y: u32,
        z: u32,
        bx: u32,
        by: u32,
        bz: u32,
        shared: u32,
        s: P,
        args: *mut P,
        extra: *mut P,
    ) -> i32;
    fn cuStreamCreate(s: *mut P, flags: u32) -> i32;
    fn cuStreamBeginCapture_v2(s: P, mode: u32) -> i32;
    fn cuStreamEndCapture(s: P, g: *mut P) -> i32;
    fn cuGraphInstantiateWithFlags(e: *mut P, g: P, flags: u64) -> i32;
    fn cuGraphLaunch(e: P, s: P) -> i32;
    fn cuStreamSynchronize(s: P) -> i32;
    fn cuGraphExecDestroy(e: P) -> i32;
    fn cuGraphDestroy(g: P) -> i32;
    fn cuStreamDestroy_v2(s: P) -> i32;
    fn cuModuleUnload(m: P) -> i32;
}
#[track_caller]
fn check(code: i32) {
    assert_eq!(code, 0, "CUDA error {code}")
}
struct Graph {
    module: P,
    stream: P,
    graph: P,
    exec: P,
}
impl Graph {
    fn capture(path: &str, state: u64, plan: &[(&str, usize, u64, i32)]) -> Self {
        let mut g = Graph {
            module: null_mut(),
            stream: null_mut(),
            graph: null_mut(),
            exec: null_mut(),
        };
        // All arguments are copied into the graph by the CUDA driver during capture.
        unsafe {
            check(cuModuleLoad(
                &mut g.module,
                CString::new(path).unwrap().as_ptr(),
            ));
            check(cuStreamCreate(&mut g.stream, 1));
            let mut kernels = std::collections::HashMap::new();
            for &(name, _, _, _) in plan {
                let mut f = null_mut();
                check(cuModuleGetFunction(
                    &mut f,
                    g.module,
                    CString::new(name).unwrap().as_ptr(),
                ));
                kernels.insert(name, f);
            }
            check(cuStreamBeginCapture_v2(g.stream, 1));
            for &(name, blocks, weight, index) in plan {
                let mut args = [
                    (&state as *const u64) as P,
                    (&weight as *const u64) as P,
                    (&index as *const i32) as P,
                ];
                check(cuLaunchKernel(
                    kernels[name],
                    blocks as u32,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    g.stream,
                    args.as_mut_ptr(),
                    null_mut(),
                ));
            }
            check(cuStreamEndCapture(g.stream, &mut g.graph));
            check(cuGraphInstantiateWithFlags(&mut g.exec, g.graph, 0));
        }
        g
    }
    fn run(&self) {
        unsafe {
            check(cuGraphLaunch(self.exec, self.stream));
            check(cuStreamSynchronize(self.stream))
        }
    }
}
impl Drop for Graph {
    fn drop(&mut self) {
        unsafe {
            if !self.stream.is_null() && cuStreamSynchronize(self.stream) != 0 {
                return;
            }
            if !self.exec.is_null() {
                cuGraphExecDestroy(self.exec);
            }
            if !self.graph.is_null() {
                cuGraphDestroy(self.graph);
            }
            if !self.stream.is_null() {
                cuStreamDestroy_v2(self.stream);
            }
            if !self.module.is_null() {
                cuModuleUnload(self.module);
            }
        }
    }
}
fn link(role: &str, addr: &str, peer: &str) -> std::io::Result<Option<TcpStream>> {
    let mut s = match role {
        "full" => return Ok(None),
        "first" => {
            let l = TcpListener::bind((addr, 0))?;
            l.set_nonblocking(true)?;
            println!("PORT {}", l.local_addr()?.port());
            std::io::stdout().flush()?;
            let start = Instant::now();
            loop {
                match l.accept() {
                    Ok((s, a)) => {
                        assert_eq!(a.ip().to_string(), peer);
                        s.set_nonblocking(false)?;
                        break s;
                    }
                    Err(e)
                        if e.kind() == std::io::ErrorKind::WouldBlock
                            && start.elapsed() < Duration::from_secs(60) =>
                    {
                        std::thread::sleep(Duration::from_millis(5))
                    }
                    Err(e) => return Err(e),
                }
            }
        }
        "last" => {
            let s = TcpStream::connect_timeout(&addr.parse().unwrap(), Duration::from_secs(10))?;
            assert_eq!(s.local_addr()?.ip().to_string(), peer);
            s
        }
        _ => panic!("invalid role"),
    };
    s.set_nodelay(true)?;
    s.set_read_timeout(Some(Duration::from_secs(120)))?;
    s.set_write_timeout(Some(Duration::from_secs(30)))?;
    s.flush()?;
    Ok(Some(s))
}
fn main() -> std::io::Result<()> {
    let a: Vec<_> = env::args().collect();
    assert_eq!(
        a.len(),
        8,
        "role model addr peer prompt_ids count repetitions"
    );
    let (role, name) = (&a[1][..], &a[2][..]);
    let model = if name == "mistral21" { "mistral" } else { name };
    let (d, h, n, k, f, v, l, qk): (usize, usize, usize, usize, usize, usize, usize, usize) =
        match model {
            "smol" => (576, 64, 9, 3, 1536, 49152, 30, 0),
            "qwen" => (1024, 128, 16, 8, 3072, 151936, 28, 256),
            "mistral" => (5120, 128, 32, 8, 32768, 131072, 40, 0),
            _ => panic!("unsupported model"),
        };
    let ids: Vec<u32> = a[5].split(',').map(|x| x.parse().unwrap()).collect();
    let count: usize = a[6].parse().unwrap();
    let reps: usize = a[7].parse().unwrap();
    let capacity = if model == "mistral" { 4096 } else { 512 };
    assert!(
        !ids.is_empty()
            && ids.iter().all(|x| (*x as usize) < v)
            && (1..=capacity).contains(&count)
            && ids.len() + count <= capacity
            && (1..=20).contains(&reps)
    );
    let first = role != "last";
    let last = role != "first";
    let cut = if name == "mistral21" { 21 } else { l / 2 };
    let depth = match role {
        "first" => cut,
        "last" => l - cut,
        "full" if model != "mistral" => l,
        _ => return Err(std::io::Error::other("unsupported placement")),
    };
    let q = n * h;
    let kv = k * h;
    let stride = 2 * (d + (q + 2 * kv) * d + qk + d * q + d + 3 * d * f);
    // Open the connection before loading so both hosts can read their own shards concurrently.
    let mut sock = link(role, &a[3], &a[4])?;
    let mut state = Buffers::new(0, (2 << 20) + 30 * capacity * kv * 4)?;
    let bytes =
        depth * stride + if first { 2 * d * v } else { 0 } + if last { 2 * d * (v + 1) } else { 0 };
    let weights = weights::Weights::load(name, role, bytes, &mut state)?;
    let mut w = weights.address();
    let mut plan = vec![];
    if first {
        plan.push(("embed", d.div_ceil(256), w, 0));
        w += (2 * d * v) as u64
    }
    for i in 0..depth {
        plan.extend([
            ("normalize", 1, w, 0),
            ("project", (q + 2 * kv) / 8, w, 0),
            ("rotate", n + k, w, i as i32),
            ("attention", n, w, i as i32),
            ("output_proj", d / 8, w, 0),
            ("normalize", 1, w, 1),
            ("gate", 2 * f / 8, w, 0),
            ("silu", f.div_ceil(256), w, 0),
            ("down", d / 8, w, 0),
        ]);
        w += stride as u64;
    }
    if last {
        plan.extend([
            ("normalize", 1, w, 2),
            ("head", v / 8, w, 0),
            ("pick", 1, w, 0),
        ]);
    }
    let graph = Graph::capture(&format!("{model}.cubin"), state.device_ptr(), &plan);
    let row = 2 * d;
    let eos = if name == "qwen" { 151645 } else { 2 };
    // Mirrors State up to logits in decoder.cu. Compare the untimed pass
    // against a full decoder, including the logits of every prompt position.
    let logits_offset = 8 + 2 * (2 * d + 2 * q + 2 * kv + 3 * f);
    if let Some(s) = sock.as_mut() {
        let cfg = format!("mesh-v1 {name} {count} {reps} {}\n", a[5]);
        s.write_all(cfg.as_bytes())?;
        let mut other = vec![0; cfg.len()];
        s.read_exact(&mut other)?;
        assert_eq!(cfg.as_bytes(), other);
    }
    for rep in 0..=reps {
        let mut result = Vec::with_capacity(count);
        let mut decode_ns = Vec::with_capacity(count);
        let mut prompt_ns = Vec::with_capacity(ids.len() / 128);
        let mut hash = 0xcbf29ce484222325u64;
        let mut token = ids[0];
        let mut t = Instant::now();
        let mut prefill = 0;
        // Every new pass overwrites the active prefix. Attention reads only [0, pos].
        for pos in 0..ids.len() + count - 1 {
            if pos < ids.len() {
                token = ids[pos];
            }
            assert!((token as usize) < v);
            if !first {
                sock.as_mut()
                    .unwrap()
                    .read_exact(&mut state.host()[..row])?;
            }
            state.host()[row..row + 4].copy_from_slice(&token.to_le_bytes());
            state.host()[row + 4..row + 8].copy_from_slice(&(pos as u32).to_le_bytes());
            let offset = if first { row } else { 0 };
            state.upload(offset, row + 8 - offset)?;
            graph.run();
            if last {
                if rep == 0 {
                    state.download(logits_offset, v * 2)?;
                    for byte in &state.host()[logits_offset..logits_offset + v * 2] {
                        hash = (hash ^ u64::from(*byte)).wrapping_mul(0x100000001b3);
                    }
                }
                if pos + 1 >= ids.len() {
                    state.download(row, 4)?;
                    token = u32::from_le_bytes(state.host()[row..row + 4].try_into().unwrap());
                    assert!((token as usize) < v);
                    if let Some(s) = sock.as_mut() {
                        s.write_all(&token.to_be_bytes())?;
                    }
                }
            } else {
                let s = sock.as_mut().unwrap();
                state.download(0, row)?;
                s.write_all(&state.host()[..row])?;
                if pos + 1 >= ids.len() {
                    let mut reply = [0; 4];
                    s.read_exact(&mut reply)?;
                    token = u32::from_be_bytes(reply);
                }
            }
            if rep > 0 && last && pos + 1 < ids.len() && (pos + 1) % 128 == 0 {
                prompt_ns.push(t.elapsed().as_nanos());
            }
            if pos + 1 == ids.len() {
                prefill = t.elapsed().as_nanos();
                t = Instant::now();
            } else if rep > 0 && pos >= ids.len() {
                decode_ns.push(t.elapsed().as_nanos());
            }
            if pos + 1 >= ids.len() {
                result.push(token);
                if token == eos {
                    break;
                }
            }
        }
        let decode = t.elapsed().as_nanos();
        if rep == 0 && last {
            println!("LOGITS {hash:016x}");
        }
        if rep > 0 {
            println!("PROMPT_NS {prompt_ns:?}");
            println!("DECODE_NS {decode_ns:?}");
        }
        println!("RESULT {rep} {prefill} {decode} {result:?}");
    }
    Ok(())
}
