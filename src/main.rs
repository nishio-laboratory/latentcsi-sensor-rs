mod camera;
mod edge;
mod machines;
mod parse;
mod process;
mod server;

use crate::camera::init_camera;
use crate::machines::{RX, TX, Terminal};
use crate::process::{DataPair, process_thread};
use crate::server::server;
use anyhow::Result;
use clap::{Parser, ValueEnum};
use colored::*;
use crossbeam::queue::ArrayQueue;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use std::thread;

#[derive(Debug, Copy, Clone, PartialEq, Eq, PartialOrd, Ord, ValueEnum, strum_macros::Display)]
#[strum(serialize_all = "UPPERCASE")]
enum PacketFormat {
    Hesu,
    Noht,
    Ht,
    Vht,
}

#[derive(Parser, Debug)]
struct WifiOptions {
    #[arg(short, long, default_value_t = 5180)]
    frequency: u64,

    #[arg(short, long, default_value_t = 10000)]
    transmit_delay: u64,

    #[arg(short, long, default_value_t = 15000)]
    sample_count: u64,

    #[arg(short, long, value_enum, default_value_t = PacketFormat::Hesu)]
    packet_format: PacketFormat,
}

impl WifiOptions {
    pub fn to_tx_cmd(&self) -> String {
        format!(
            "feitcsi --mode inject -f {} -w 160 -r {} --inject-delay {}",
            self.frequency, self.packet_format, self.transmit_delay
        )
    }
    pub fn to_rx_cmd(&self) -> String {
        format!(
            "feitcsi -f {} -w 160 -r {}",
            self.frequency, self.packet_format,
        )
    }
}

#[derive(Parser, Debug)]
#[command(version, about, long_about = None)]
struct Args {
    #[command(flatten)]
    wireless: WifiOptions,

    #[arg(long, default_value_t = String::from("192.168.1.221:9000"))]
    server_addr: String,

    #[arg(long, default_value_t = String::from("192.168.2.5"))]
    tx_addr: String,
}

macro_rules! print_err {
    ($($arg:tt)*) => {
        eprintln!("{}", format!($($arg)*).yellow().bold())
    };
}

fn main() -> Result<()> {
    let args = Args::parse();
    let tx = TX {
        addr: args.tx_addr,
        port: 8008,
    };
    let mut rx = RX::default();

    tx.start()?;
    rx.start()?;
    tx.send_tx_cmd(&args.wireless)?;
    rx.send_rx_cmd(&args.wireless)?;

    let running = Arc::new(AtomicBool::new(true));
    ctrlc::set_handler({
        let running_clone = Arc::clone(&running);
        move || {
            eprintln!("\nSIGINT received, shutting down…");
            running_clone.store(false, Ordering::SeqCst);
        }
    })
    .expect("Error setting Ctrl-C handler");

    let mut camera = init_camera()?;

    let queue = Arc::new(ArrayQueue::<Vec<DataPair>>::new(10));
    thread::spawn({
        let queue = Arc::clone(&queue);
        let running = Arc::clone(&running);
        move || {
            if let Err(e) = process_thread(queue, args.server_addr) {
                running.store(false, Ordering::SeqCst);
                print_err!("Encoding/sending thread failed: {e:?}");
            }
        }
    });

    let latest_pair: Arc<RwLock<DataPair>>;
    {
        println!("-- Sanity check --");
        println!("Getting csi...");
        let csi = rx.get_csi()?;
        println!("Getting camera data...");
        let img_raw = camera.frame().unwrap();
        latest_pair = Arc::new(RwLock::new(DataPair::new(csi, img_raw)));
        println!("-- Complete --")
    }
    thread::spawn({
        let latest_pair = Arc::clone(&latest_pair);
        let running = Arc::clone(&running);
        move || {if let Err(e) = server(latest_pair) {
            running.store(false, Ordering::SeqCst);
            print_err!("Server thread failed: {e:?}");
        }}
    });

    const BUFFER_SIZE: usize = 16;
    let mut data_buffer: Vec<DataPair> = Vec::with_capacity(BUFFER_SIZE);
    while running.load(Ordering::SeqCst) {
        let data = DataPair::new(rx.avg_csi(5)?, camera.frame().unwrap());
        {
            let mut data_pair = latest_pair.write().unwrap();
            *data_pair = data.clone();
        }
        data_buffer.push(data);
        if data_buffer.len() == BUFFER_SIZE {
            if queue.is_full() {
                while queue.pop().is_some() {}
            }
            let old_buf = std::mem::replace(&mut data_buffer, Vec::with_capacity(BUFFER_SIZE));
            let _ = queue.push(old_buf);
        }
    }
    Ok(())
}
