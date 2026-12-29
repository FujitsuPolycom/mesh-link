use mesh_link::{receive_frame, send_frame, send_host, Buffers};
use std::{
    env,
    io::{self, Read, Write},
    net::{IpAddr, SocketAddr, TcpListener, TcpStream},
    time::{Duration, Instant},
};

const CAP: usize = 32 << 20;
const TIMEOUT: Duration = Duration::from_secs(20);
fn require(ok: bool, why: &str) -> io::Result<()> {
    if ok {
        Ok(())
    } else {
        Err(io::Error::other(why.to_owned()))
    }
}
fn connect(args: &[String]) -> io::Result<(TcpStream, bool)> {
    match args[1].as_str() {
        "listen" => {
            let ip: IpAddr = args[2].parse().map_err(io::Error::other)?;
            let peer: IpAddr = args[3].parse().map_err(io::Error::other)?;
            require(!ip.is_unspecified(), "explicit bind IP required")?;
            let l = TcpListener::bind((ip, 0))?;
            l.set_nonblocking(true)?;
            println!("PORT {}", l.local_addr()?.port());
            io::stdout().flush()?;
            let start = Instant::now();
            loop {
                match l.accept() {
                    Ok((socket, addr)) => {
                        require(addr.ip() == peer, "unexpected peer")?;
                        socket.set_nonblocking(false)?;
                        return Ok((socket, true));
                    }
                    Err(e)
                        if e.kind() == io::ErrorKind::WouldBlock && start.elapsed() < TIMEOUT =>
                    {
                        std::thread::sleep(Duration::from_millis(5))
                    }
                    Err(e) => return Err(e),
                }
            }
        }
        "connect" => {
            let dest: SocketAddr = args[2].parse().map_err(io::Error::other)?;
            let source: IpAddr = args[3].parse().map_err(io::Error::other)?;
            let s = TcpStream::connect_timeout(&dest, TIMEOUT)?;
            require(s.local_addr()?.ip() == source, "wrong outgoing interface")?;
            Ok((s, false))
        }
        _ => Err(io::Error::other("expected listen or connect")),
    }
}

fn fill(bytes: &mut [u8], seed: u64) {
    // SplitMix64 gives deterministic byte-distinct frames with no floating point conversions.
    let mut x = seed;
    for chunk in bytes.chunks_mut(8) {
        x = x.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = x;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        chunk.copy_from_slice(&(z ^ (z >> 31)).to_le_bytes()[..chunk.len()]);
    }
}
fn sync(link: &mut TcpStream, tag: &[u8]) -> io::Result<()> {
    link.write_all(tag)?;
    let mut got = vec![0; tag.len()];
    link.read_exact(&mut got)?;
    require(got == tag, "peer disagrees on protocol or batch")
}
#[derive(Clone, Copy)]
struct Case {
    trial: u32,
    size: usize,
    gpu: bool,
    from_server: bool,
    fault: bool,
    count: usize,
}
fn batch(
    link: &mut TcpStream,
    server: bool,
    b: &mut Buffers,
    reference: &mut [u8],
    case: Case,
) -> io::Result<()> {
    let Case {
        trial,
        size,
        gpu,
        from_server,
        fault,
        count,
    } = case;
    let sender = server == from_server;
    let n = count.min((24 << 20) / size);
    let warmup = (n / 10).clamp(4, 100);
    let len = (n + warmup) * size;
    let expected = &mut reference[..len];
    let seed = ((trial as u64) << 40) | ((from_server as u64) << 32) | size as u64;
    fill(expected, seed);
    if sender {
        b.host()[..len].copy_from_slice(expected);
        if fault {
            b.host()[warmup * size + size / 2] ^= 1;
        }
    } else {
        // Every untouched device byte must disagree with its expected counterpart.
        for (v, src) in b.host()[..len].iter_mut().zip(expected.iter()) {
            *v = !*src;
        }
    }
    if gpu {
        b.upload(0, len)?;
        // Avoid a false pass from reading preloaded sender bytes or a stale host copy.
        b.host()[..len].fill(0);
    }
    let mut times = Vec::with_capacity(n);
    sync(link, &seed.to_be_bytes())?;
    for row in 0..n + warmup {
        let off = row * size;
        let seq = row as u32;
        if sender {
            let start = Instant::now();
            if gpu {
                send_frame(link, b, off, size, seq)?;
            } else {
                send_host(link, &b.host()[off..off + size], seq)?;
            }
            let ns = start.elapsed().as_nanos() as u64;
            if row >= warmup {
                times.push(ns);
            }
        } else if gpu {
            receive_frame(link, b, off, size, seq)?;
        } else {
            link.read_exact(&mut b.host()[off..off + size])?;
            link.write_all(&seq.to_be_bytes())?;
        }
    }
    if !sender {
        if gpu {
            b.host()[..len].fill(0);
            b.download(0, len)?;
        }
        let actual = &b.host()[..len];
        if let Some(i) = actual.iter().zip(expected.iter()).position(|(a, e)| a != e) {
            link.write_all(b"X")?;
            return Err(io::Error::other(format!(
                "activation mismatch row={} byte={}",
                i / size,
                i % size
            )));
        }
        link.write_all(b"V")?;
    } else {
        let mut ack = [0; 1];
        link.read_exact(&mut ack)?;
        require(ack == *b"V", "receiver rejected batch")?;
        let mode = if gpu { "gpu" } else { "host" };
        let mut out = io::stdout().lock();
        write!(out, "{trial},{mode},{size},{warmup}")?;
        for t in times {
            write!(out, ",{t}")?;
        }
        writeln!(out)?;
    }
    Ok(())
}

fn main() -> io::Result<()> {
    let args: Vec<_> = env::args().collect();
    require(args.len()==8,"usage: mesh-link (listen IP ALLOWED_IP | connect IP:PORT LOCAL_IP) GPU_INDEX TRIALS COUNT (run|fault)")?;
    let device: i32 = args[4].parse().map_err(io::Error::other)?;
    let trials: u32 = args[5].parse().map_err(io::Error::other)?;
    let count: usize = args[6].parse().map_err(io::Error::other)?;
    let fault = args[7] == "fault";
    require(
        (1..=20).contains(&trials) && (1..=10000).contains(&count) && (fault || args[7] == "run"),
        "invalid configuration",
    )?;
    let mut b = Buffers::new(device, CAP)?;
    let mut reference = vec![0; CAP];
    let (mut link, server) = connect(&args)?;
    link.set_nodelay(true)?;
    link.set_read_timeout(Some(TIMEOUT))?;
    link.set_write_timeout(Some(TIMEOUT))?;
    sync(
        &mut link,
        &[
            b'M',
            b'L',
            1,
            trials as u8,
            (count >> 8) as u8,
            count as u8,
            fault as u8,
        ],
    )?;
    if fault {
        return batch(
            &mut link,
            server,
            &mut b,
            &mut reference,
            Case {
                trial: 1,
                size: 8192,
                gpu: true,
                from_server: true,
                fault,
                count: 8,
            },
        );
    }
    for trial in 1..=trials {
        let mut sizes = [4, 8192, 16384, 32768, 65536, 1048576];
        if trial % 2 == 0 {
            sizes.reverse();
        }
        for size in sizes {
            for from_server in [trial % 2 == 1, trial % 2 == 0] {
                for gpu in [trial % 2 == 1, trial % 2 == 0] {
                    batch(
                        &mut link,
                        server,
                        &mut b,
                        &mut reference,
                        Case {
                            trial,
                            size,
                            gpu,
                            from_server,
                            fault,
                            count,
                        },
                    )?;
                }
            }
        }
    }
    sync(&mut link, b"DONE")
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn varies_across_rows_and_trials() {
        let mut a = [0; 16384];
        let mut b = a;
        fill(&mut a, 1);
        fill(&mut b, 2);
        assert_ne!(a, b);
        assert_ne!(a[..8192], a[8192..]);
        fill(&mut b, 1);
        assert_eq!(a, b);
    }
}
