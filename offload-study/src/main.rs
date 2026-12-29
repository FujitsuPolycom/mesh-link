//! One outstanding round, CUDA on both ends, TCP over the LAN. No model work.
use mesh_link::Buffers;
use std::{
    env,
    io::{self, Read, Write},
    net::{Ipv4Addr, TcpListener, TcpStream},
    time::{Duration, Instant},
};
const TIMEOUT: Duration = Duration::from_secs(15);
const TARGET: Ipv4Addr = Ipv4Addr::new(192, 168, 0, 215);
const DRAFT: Ipv4Addr = Ipv4Addr::new(192, 168, 0, 240);
const ROW: usize = 16384;
const CAP: usize = 24 << 20;
fn open(role: &str) -> io::Result<TcpStream> {
    if role == "draft" {
        let l = TcpListener::bind((DRAFT, 0))?;
        l.set_nonblocking(true)?;
        println!("PORT {}", l.local_addr()?.port());
        io::stdout().flush()?;
        let t = Instant::now();
        loop {
            match l.accept() {
                Ok((s, addr)) if addr.ip() == TARGET => {
                    s.set_nonblocking(false)?;
                    return Ok(s);
                }
                Ok(_) => return Err(io::Error::other("unexpected source")),
                Err(e) if e.kind() == io::ErrorKind::WouldBlock && t.elapsed() < TIMEOUT => {
                    std::thread::sleep(Duration::from_millis(2))
                }
                Err(e) => return Err(e),
            }
        }
    }
    let p = role.parse::<u16>().map_err(io::Error::other)?;
    let s = TcpStream::connect_timeout(&(DRAFT, p).into(), TIMEOUT)?;
    if s.local_addr()?.ip() != TARGET {
        return Err(io::Error::other("wrong interface"));
    }
    Ok(s)
}

fn pattern(size: usize, seed: u64) -> Vec<u8> {
    let mut x = seed + 1;
    let mut out = Vec::with_capacity(size);
    while out.len() < size {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        out.extend_from_slice(&x.to_le_bytes());
    }
    out.truncate(size);
    out
}
fn main() -> io::Result<()> {
    let role = env::args().nth(1).expect("draft or port");
    let target = role != "draft";
    let mut b = Buffers::new(0, CAP)?;
    let mut s = open(&role)?;
    s.set_nodelay(true)?;
    s.set_read_timeout(Some(TIMEOUT))?;
    s.set_write_timeout(Some(TIMEOUT))?;
    let mut cases = [
        (16, 20),
        (ROW + 16, 20),
        (2 * ROW + 16, 20),
        (3 * ROW + 16, 20),
        (4 * ROW + 16, 20),
        (6 * ROW + 16, 20),
        (ROW + 16, 248320 * 4),
    ];
    for rep in 0..4 {
        if rep % 2 == 1 {
            cases.reverse()
        }
        for &(req, reply) in &cases {
            let stride = (req + reply + 255) & !255;
            let n = (CAP / stride).min(660);
            let warm = n / 10;
            let len = n * stride;
            let expected = pattern(len, (rep * CAP + stride) as u64);
            b.host()[..len].copy_from_slice(&expected);
            let (start, size) = if target { (req, reply) } else { (0, req) };
            for i in 0..n {
                for byte in &mut b.host()[i * stride + start..i * stride + start + size] {
                    *byte = !*byte
                }
            }
            b.upload(0, len)?;
            b.host()[..len].fill(0);
            let mut samples = Vec::with_capacity(n);
            s.write_all(b"R")?;
            let mut flag = [0; 1];
            s.read_exact(&mut flag)?;
            if flag != *b"R" {
                return Err(io::Error::other("sync failed"));
            }
            for i in 0..n {
                let off = i * stride;
                if target {
                    let t = Instant::now();
                    b.download(off, req)?;
                    s.write_all(&b.host()[off..off + req])?;
                    s.read_exact(&mut b.host()[off + req..off + req + reply])?;
                    b.upload(off + req, reply)?;
                    if i >= warm {
                        samples.push(t.elapsed().as_nanos());
                    }
                } else {
                    s.read_exact(&mut b.host()[off..off + req])?;
                    b.upload(off, req)?;
                    b.download(off + req, reply)?;
                    s.write_all(&b.host()[off + req..off + req + reply])?;
                }
            }
            b.host()[..len].fill(0);
            b.download(0, len)?;
            if b.host()[..len] != expected {
                return Err(io::Error::other("GPU byte mismatch"));
            }
            s.write_all(b"V")?;
            s.read_exact(&mut flag)?;
            if flag != *b"V" {
                return Err(io::Error::other("peer validation failed"));
            }
            if target {
                println!("{rep} {req} {reply} {warm} {samples:?}");
            }
        }
    }
    Ok(())
}
