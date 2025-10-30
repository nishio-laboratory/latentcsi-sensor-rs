use std::{
    io::{Read, Write},
    net::{TcpListener, TcpStream},
    sync::{Arc, RwLock},
    thread,
};

use anyhow::{Result, anyhow};
use byteorder::{BigEndian, WriteBytesExt};

use crate::process::DataPair;

fn handler(stream: &mut TcpStream, latest_pair: Arc<RwLock<DataPair>>) -> Result<()> {
    let mut hdr_buf = [0u8; 3];
    stream.read_exact(&mut hdr_buf)?;
    let hdr = str::from_utf8(&hdr_buf)?;
    match hdr {
        "jpg" => {
            let dp = latest_pair
                .read()
                .expect("Couldn't acquire latest data lock from server thread.");
            let csi_bytes = bytemuck::cast_slice::<f32, u8>(&dp.csi);
            let buf = dp.img_raw.buffer();
            stream.write_u32::<BigEndian>(buf.len() as u32)?;
            stream.write_u32::<BigEndian>(csi_bytes.len() as u32)?;
            stream.write_all(buf)?;
            stream.write_all(csi_bytes)?;
            eprintln!("Sent jpg data!");
        }
        s => return Err(anyhow!("Unrecognized header str: {s}")),
    }
    Ok(())
}

pub fn server(latest_pair: Arc<RwLock<DataPair>>) -> Result<()> {
    let listener = TcpListener::bind("0.0.0.0:10000")?;
    for stream in listener.incoming() {
        match stream {
            Ok(mut s) => {
                eprintln!("Client connected!");
                let latest_pair_c = Arc::clone(&latest_pair);
                thread::spawn(move || {
                    if let Err(e) = handler(&mut s, latest_pair_c) {
                        eprintln!("Client handler failed: {e}")
                    }
                });
            }
            Err(e) => eprintln!("Error: {e}"),
        }
    }
    Ok(())
}
