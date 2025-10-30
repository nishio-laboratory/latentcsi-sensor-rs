use std::io::Write;
use std::net::TcpStream;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Context;
use anyhow::Result;
use anyhow::anyhow;
use binrw::io::NoSeek;
use binrw::{BinWrite, binrw};
use byteorder::BigEndian;
use byteorder::WriteBytesExt;
use crossbeam::queue::ArrayQueue;
use image::RgbImage;
use ndarray::{Array2, Array4, Axis};
use nokhwa::{Buffer, pixel_format::RgbFormat};
use rayon::prelude::*;

use crate::camera::{self};
use crate::edge;

#[derive(Clone)]
pub struct DataPair {
    pub ts: Instant,
    pub csi: Vec<f32>,
    pub img_raw: Buffer,
}

impl DataPair {
    pub fn new(csi: Vec<f32>, img_raw: Buffer) -> Self {
        DataPair {
            ts: Instant::now(),
            csi,
            img_raw,
        }
    }
}

pub struct TrainServerSocket {
    pub stream: TcpStream,
}

#[binrw]
#[brw(big)]
pub struct Shape {
    #[bw(calc = dims.len() as u32)]
    axes: u32,
    #[br(count = axes)]
    dims: Vec<u32>,
}

#[binrw]
#[brw(big)]
pub struct TrainServerPacket {
    #[bw(calc = input_bytes.len() as u32)]
    input_len: u32,
    #[bw(calc = output_bytes.len() as u32)]
    output_len: u32,
    input_shape: Shape,
    output_shape: Shape,
    batch_size: u32,
    #[br(count = input_len)]
    input_bytes: Vec<u8>,
    #[br(count = output_len)]
    output_bytes: Vec<u8>,
}

impl TrainServerSocket {
    pub fn new(addr: &str) -> Result<Self> {
        let stream = TcpStream::connect_timeout(&addr.parse()?, Duration::from_secs(1));
        match stream {
            Ok(s) => Ok(TrainServerSocket { stream: s }),
            Err(_) => Err(anyhow!("Can't connect to training server at {}", addr)),
        }
    }

    pub fn send_batch(&mut self, csi: Array2<f32>, latents: Array4<f32>) -> Result<()> {
        assert!(csi.len_of(Axis(0)) == latents.len_of(Axis(0)));
        let csi_bytes = bytemuck::cast_slice::<f32, u8>(csi.as_slice().unwrap());
        let lat_bytes = bytemuck::cast_slice::<f32, u8>(latents.as_slice().unwrap());
        let mut buf = Vec::new();
        TrainServerPacket {
            input_shape: Shape {
                dims: csi.shape().iter().map(|x| *x as u32).collect(),
            },
            output_shape: Shape {
                dims: latents.shape().iter().map(|x| *x as u32).collect(),
            },
            batch_size: csi.len_of(Axis(0)) as u32,
            input_bytes: csi_bytes.to_vec(),
            output_bytes: lat_bytes.to_vec(),
        }
        .write_be(&mut NoSeek::new(&mut buf))?;
        self.stream.write_all(b"train")?;
        self.stream.write_u32::<BigEndian>(buf.len() as u32)?;
        self.stream.write_all(&buf)?;
        Ok(())
    }
}

fn batch_to_csi(batches: &Vec<DataPair>) -> Array2<f32> {
    let n = batches.len();
    assert!(n > 0);
    let dim = batches[0].csi.len();

    // flatten all features into one Vec<f32>
    let mut flat = Vec::with_capacity(n * dim);
    for b in batches {
        assert_eq!(b.csi.len(), dim);
        flat.extend_from_slice(&b.csi);
    }
    Array2::from_shape_vec((n, dim), flat).unwrap()
}

pub fn process_thread(queue: Arc<ArrayQueue<Vec<DataPair>>>, server_addr: String) -> Result<()> {
    let mut edge = edge::EdgeSocket::new("10.0.0.1:8000")
        .with_context(|| "Failed to init edge server connection")?;
    let mut server = TrainServerSocket::new(&server_addr)
        .with_context(|| "Failed to init training server connection")?;

    loop {
        while let Some(batch) = queue.pop() {
            let imgs = batch
                .par_iter()
                .map(|pair| {
                    let img = pair.img_raw.decode_image::<RgbFormat>()?;
                    Ok(camera::center_crop(img, 512))
                })
                .collect::<Result<Vec<RgbImage>>>()?;
            edge.send(0, imgs)
                .with_context(|| "Failed to send imgs to edge")?;
            let latents = edge
                .recv(0)
                .with_context(|| "Failed to recv latents from edge")?;
            let csi: Array2<f32> = batch_to_csi(&batch);
            server
                .send_batch(csi, latents)
                .with_context(|| "Failed to send csi, latent pair to server.")?;
            println!(
                "Sent. Time to send oldest packet: {}",
                batch.last().unwrap().ts.elapsed().as_millis()
            );
        }
    }
}
