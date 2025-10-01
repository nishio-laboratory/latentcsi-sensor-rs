use std::io::Write;
use std::iter::zip;
use std::net::TcpStream;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Context;
use anyhow::Result;
use anyhow::anyhow;
use byteorder::{BigEndian, WriteBytesExt};
use crossbeam::queue::ArrayQueue;
use image::RgbImage;
use ndarray::Array3;
use nokhwa::{Buffer, pixel_format::RgbFormat};

use crate::camera::{self};
use crate::edge;
use rayon::prelude::*;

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

impl TrainServerSocket {
    pub fn new(addr: &str) -> Result<Self> {
        let stream = TcpStream::connect_timeout(&addr.parse()?, Duration::from_secs(1));
        match stream {
            Ok(s) => Ok(TrainServerSocket { stream: s }),
            Err(_) => Err(anyhow!("Can't connect to training server at {}", addr)),
        }
    }
    pub fn send(&mut self, csi: &[f32], latent: Array3<f32>) -> Result<()> {
        let csis_bytes = bytemuck::cast_slice::<f32, u8>(csi);
        let lat_bytes = bytemuck::cast_slice::<f32, u8>(latent.as_slice().unwrap());

        let batch_size = 1;

        let mut hdr = Vec::with_capacity(5 + 4 * 3);
        hdr.extend_from_slice(b"train"); // 5 bytes
        hdr.write_u32::<BigEndian>(csis_bytes.len() as u32)?;
        hdr.write_u32::<BigEndian>(lat_bytes.len() as u32)?;
        hdr.write_u32::<BigEndian>(batch_size)?;

        self.stream.write_all(&hdr)?;
        self.stream.write_all(csis_bytes)?;
        self.stream.write_all(lat_bytes)?;
        Ok(())
    }
}

pub fn process_thread(queue: Arc<ArrayQueue<Vec<DataPair>>>) -> Result<()> {
    let mut edge = edge::EdgeSocket::new("10.0.0.1:8000")
        .with_context(|| "Failed to init edge server connection")?;
    let mut server = TrainServerSocket::new("192.168.1.221:9999")
        .with_context(|| "Failed to init training server connection")?;

    loop {
        while let Some(batch) = queue.pop() {
            let now = Instant::now();
            let imgs = batch
                .par_iter()
                .map(|pair| {
                    let img = pair.img_raw.decode_image::<RgbFormat>()?;
                    Ok(camera::center_crop(img, 512))
                })
                .collect::<Result<Vec<RgbImage>>>()?;
            println!("Image encoding time: {}", now.elapsed().as_millis());
            let now = Instant::now();
            edge.send(0, imgs)
                .with_context(|| "Failed to send imgs to edge")?;
            let latents: Vec<Array3<f32>> = edge
                .recv(0)
                .with_context(|| "Failed to recv latents from edge")?;
            println!("latent time: {}", now.elapsed().as_millis());
            for ((ts, csi), lat) in zip(batch.iter().map(|f| (&f.ts, &f.csi)), latents) {
                server
                    .send(csi, lat)
                    .with_context(|| "Failed to send csi, lat pair to server")?;
                println!("Time to send sample: {}", ts.elapsed().as_millis());
            }
        }
    }
}
