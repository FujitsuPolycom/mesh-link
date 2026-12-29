//! Replay materialized Qwen4 mixer outputs through the same GPU/TCP path as mesh-link.
use mesh_link::{receive_frame, send_frame, Buffers};
use std::{
    env, fs,
    io::{self, Read, Write},
    net::{Ipv4Addr, TcpListener, TcpStream},
    time::{Duration, Instant},
};

const SHAPES: [(usize, usize); 5] = [(1, 600), (4, 150), (32, 24), (64, 9), (512, 3)];
const CATALOG: [usize; 3] = [41, 92, 165];
const CAP: usize = 64 << 20;
const WAIT: Duration = Duration::from_secs(20);

fn size(n: usize, compact: bool) -> usize {
    n * if compact {
        16384
    } else if n <= 32 {
        20488
    } else {
        32768
    }
}
fn open(endpoint: &str, local: Ipv4Addr, remote: Ipv4Addr) -> io::Result<TcpStream> {
    if endpoint != "listen" {
        let port: u16 = endpoint.parse().map_err(io::Error::other)?;
        let s = TcpStream::connect_timeout(&(remote, port).into(), WAIT)?;
        if s.local_addr()?.ip() != local {
            return Err(io::Error::other("unexpected interface"));
        }
        return Ok(s);
    }
    let l = TcpListener::bind((local, 0))?;
    l.set_nonblocking(true)?;
    println!("PORT {}", l.local_addr()?.port());
    io::stdout().flush()?;
    let start = Instant::now();
    loop {
        match l.accept() {
            Ok((s, a)) if a.ip() == remote => {
                s.set_nonblocking(false)?;
                return Ok(s);
            }
            Ok(_) => return Err(io::Error::other("wrong peer")),
            Err(e) if e.kind() == io::ErrorKind::WouldBlock && start.elapsed() < WAIT => {
                std::thread::sleep(Duration::from_millis(3))
            }
            Err(e) => return Err(e),
        }
    }
}

fn main() -> io::Result<()> {
    let a: Vec<_> = env::args().collect();
    if a.len() != 4 {
        return Err(io::Error::other("expected listen|port local_ip peer_ip"));
    }
    let sender = a[1] == "listen" || a[1].starts_with("send:");
    let mut b = Buffers::new(0, CAP)?;
    let mut s = open(
        a[1].strip_prefix("send:").unwrap_or(&a[1]),
        a[2].parse().map_err(io::Error::other)?,
        a[3].parse().map_err(io::Error::other)?,
    )?;
    s.set_nodelay(true)?;
    s.set_read_timeout(Some(WAIT))?;
    s.set_write_timeout(Some(WAIT))?;
    let mut sequence = 0u32;
    for (rows, count) in SHAPES {
        let mut frames = vec![];
        for seed in CATALOG {
            let bytes = fs::read(format!("{rows}-{seed}.bf16"))?;
            if bytes.len() != size(rows, false) {
                return Err(io::Error::other("invalid fixture"));
            }
            frames.push(bytes);
        }
        for rep in 0..4 {
            for compact in [rep % 2 == 1, rep % 2 == 0] {
                let len = size(rows, compact);
                let warm = (count / 10).max(1);
                let total = (count + warm) * len;
                let get = |i: usize| &frames[(i + rep) % frames.len()][..len];
                for i in 0..count + warm {
                    let dst = &mut b.host()[i * len..(i + 1) * len];
                    dst.copy_from_slice(get(i));
                    if !sender {
                        for v in dst {
                            *v = !*v
                        }
                    }
                }
                b.upload(0, total)?;
                b.host()[..total].fill(0);
                let mut times = Vec::with_capacity(count);
                s.write_all(b"R")?;
                let mut flag = [0; 1];
                s.read_exact(&mut flag)?;
                if flag != *b"R" {
                    return Err(io::Error::other("missing ready"));
                }
                for i in 0..count + warm {
                    sequence += 1;
                    if sender {
                        let start = Instant::now();
                        send_frame(&mut s, &mut b, len * i, len, sequence)?;
                        let ns = start.elapsed().as_nanos();
                        if i >= warm {
                            times.push(ns)
                        }
                    } else {
                        receive_frame(&mut s, &mut b, len * i, len, sequence)?;
                    }
                }
                if sender {
                    s.read_exact(&mut flag)?;
                    if flag != *b"V" {
                        return Err(io::Error::other("invalid device readback"));
                    }
                    println!("{rows} {rep} {len} {warm} {times:?}");
                } else {
                    b.host()[..total].fill(0);
                    b.download(0, total)?;
                    for i in 0..count + warm {
                        if &b.host()[i * len..(i + 1) * len] != get(i) {
                            return Err(io::Error::other("wrong frame"));
                        }
                    }
                    s.write_all(b"V")?;
                }
            }
        }
    }
    Ok(())
}

#[test]
fn matrix_fits() {
    for (rows, count) in SHAPES {
        assert!(size(rows, true) < size(rows, false));
        assert!((count + (count / 10).max(1)) * size(rows, false) <= CAP);
    }
}
