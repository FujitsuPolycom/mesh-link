//! One in-flight frame. Both peers agree on the size and sequence before replay.
//! Discard the connection on any error, including a partial send or receive.
mod cuda;
pub use cuda::Buffers;
use std::io::{self, Read, Write};

pub fn send_frame(
    link: &mut (impl Read + Write),
    buffers: &mut Buffers,
    offset: usize,
    size: usize,
    seq: u32,
) -> io::Result<()> {
    buffers.download(offset, size)?;
    send_host(link, &buffers.host()[offset..offset + size], seq)
}

pub fn receive_frame(
    link: &mut (impl Read + Write),
    buffers: &mut Buffers,
    offset: usize,
    size: usize,
    seq: u32,
) -> io::Result<()> {
    let bytes = buffers
        .host()
        .get_mut(offset..offset.saturating_add(size))
        .ok_or_else(|| io::Error::other("invalid receive range"))?;
    link.read_exact(bytes)?;
    buffers.upload(offset, size)?;
    link.write_all(&seq.to_be_bytes())
}

pub fn send_host(link: &mut (impl Read + Write), bytes: &[u8], seq: u32) -> io::Result<()> {
    link.write_all(bytes)?;
    let mut reply = [0; 4];
    link.read_exact(&mut reply)?;
    if reply != seq.to_be_bytes() {
        return Err(io::Error::other("wrong sequence reply"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;
    struct Partial {
        input: Cursor<Vec<u8>>,
        output: Vec<u8>,
    }
    impl Read for Partial {
        fn read(&mut self, b: &mut [u8]) -> io::Result<usize> {
            self.input.read(&mut b[..1])
        }
    }
    impl Write for Partial {
        fn write(&mut self, b: &[u8]) -> io::Result<usize> {
            let n = b.len().min(17);
            self.output.extend_from_slice(&b[..n]);
            Ok(n)
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    #[test]
    fn exact_bits_with_short_io() {
        let bytes: Vec<_> = (0..=u16::MAX).flat_map(u16::to_le_bytes).collect();
        let mut io = Partial {
            input: Cursor::new(vec![0, 0, 1, 0]),
            output: vec![],
        };
        send_host(&mut io, &bytes, 256).unwrap();
        assert_eq!(io.output, bytes);
    }
    #[test]
    fn reject_stale_or_truncated_ack() {
        for data in [vec![0, 0, 0, 2], vec![0, 0, 0]] {
            let mut io = Partial {
                input: Cursor::new(data),
                output: vec![],
            };
            assert!(send_host(&mut io, &[42; 64], 3).is_err());
        }
    }
}
