//! GPU peer for the two-example replay test. No target model runs here.
use mesh_link::Buffers;
use std::{
    env, fs,
    io::{self, Read, Write},
    net::{Ipv4Addr, TcpStream},
    time::{Duration, Instant},
};

const REQUEST: usize = 3 * 1536 * 2 + 16;
const RESPONSE: usize = 7 * 8;
const STRIDE: usize = REQUEST + RESPONSE;
const PEER: Ipv4Addr = Ipv4Addr::new(192, 168, 0, 215);

fn main() -> io::Result<()> {
    let port = env::args()
        .nth(1)
        .unwrap()
        .parse::<u16>()
        .map_err(io::Error::other)?;
    let timeout = Duration::from_secs(20);
    let mut b = Buffers::new(0, 2 * STRIDE)?;
    let mut s = TcpStream::connect_timeout(&(PEER, port).into(), timeout)?;
    s.set_nodelay(true)?;
    s.set_read_timeout(Some(timeout))?;
    s.set_write_timeout(Some(timeout))?;
    trial(&mut s, &mut b, REQUEST, RESPONSE, &[0, 1, 1, 0])?;
    if env::args().nth(2).as_deref() == Some("lookup") {
        trial(&mut s, &mut b, 84, 80, &[2, 2])?;
    }
    for line in fs::read_to_string("/proc/self/status")?.lines() {
        if line.starts_with("VmRSS:") || line.starts_with("VmSwap:") {
            eprintln!("{line}");
        }
    }
    Ok(())
}

fn trial(
    s: &mut TcpStream,
    b: &mut Buffers,
    request: usize,
    response: usize,
    modes: &[u8],
) -> io::Result<()> {
    let stride = request + response;
    let mut expected = vec![0u8; 2 * stride];
    s.read_exact(&mut expected)?;
    if expected[request..stride] == expected[stride + request..] {
        return Err(io::Error::other("identical examples"));
    }
    b.host()[..2 * stride].copy_from_slice(&expected);
    b.upload(0, 2 * stride)?;
    b.host().fill(0);
    for &mode in modes {
        let mut ns = Vec::new();
        s.write_all(&[mode])?;
        for i in 0..330 {
            let start = (i % 2) * stride;
            let boundary = start + request;
            let end = start + stride;
            let t = Instant::now();
            b.download(start, request)?;
            s.write_all(&b.host()[start..boundary])?;
            s.read_exact(&mut b.host()[boundary..end])?;
            b.upload(boundary, response)?;
            let elapsed = t.elapsed().as_nanos();
            if i >= 30 {
                ns.push(elapsed);
            }
            b.host()[boundary..end].fill(0);
            b.download(boundary, response)?;
            if b.host()[boundary..end] != expected[boundary..end] {
                return Err(io::Error::other("reply differs from local draft"));
            }
        }
        println!("{mode} {ns:?}");
    }
    Ok(())
}
