use anyhow::{Result, anyhow};
use byteorder::{BigEndian, ReadBytesExt, WriteBytesExt};
use image::RgbImage;
use ndarray::Array3;
use std::io::Write;
use std::time::Duration;
use std::{io::Read, net::TcpStream};

pub struct EdgeSocket {
    pub stream: TcpStream,
}

impl EdgeSocket {
    pub fn new(addr: &str) -> Result<Self> {
        let stream = TcpStream::connect_timeout(&addr.parse()?, Duration::from_secs(1));
        match stream {
            Ok(s) => Ok(EdgeSocket { stream: s }),
            Err(_) => Err(anyhow!("Can't connect to edge server at {}", addr)),
        }
    }

    pub fn send(&mut self, idx: u32, imgs: Vec<RgbImage>) -> Result<()> {
        let stream = &mut self.stream;
        let img_data: Vec<&[u8]> = imgs.iter().map(|i| i.as_raw().as_slice()).collect();
        let img_len: u32 = img_data.iter().map(|i| i.len() as u32).sum();
        stream.write_u8(1)?;
        stream.write_u32::<BigEndian>(idx)?;
        stream.write_u32::<BigEndian>(img_data.len() as u32)?;
        stream.write_u32::<BigEndian>(img_len)?;
        for img in img_data {
            stream.write_all(img)?;
        }
        Ok(())
    }

    pub fn recv(&mut self, idx: u32) -> Result<Vec<Array3<f32>>> {
        let stream = &mut self.stream;

        let _msg_type = stream.read_u8()?;
        let recv_idx = stream.read_u32::<BigEndian>()?;
        if idx != recv_idx {
            return Err(anyhow!("Expected idx {}, got {}", idx, recv_idx));
        }
        let bs = stream.read_u32::<BigEndian>()? as usize;
        let size = stream.read_u32::<BigEndian>()?;

        let mut buf = vec![0u8; size as usize];
        stream.read_exact(&mut buf)?;

        let floats: &[f32] = bytemuck::cast_slice(&buf);
        const LATENT_SIZE: usize = 4 * 64 * 64;
        assert_eq!(floats.len(), bs * LATENT_SIZE);

        let mut out = Vec::with_capacity(bs);
        for chunk in floats.chunks_exact(LATENT_SIZE) {
            // from_shape_vec expects owned data, so we clone the chunk
            let arr = Array3::from_shape_vec((4, 64, 64), chunk.to_vec())?;
            out.push(arr);
        }
        Ok(out)
    }
}
