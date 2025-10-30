use anyhow::{Context, Result, anyhow};
use ndarray::{Array2, Axis};
use std::fmt::Display;
use std::fmt::{self};
use std::net::UdpSocket;
use std::process::Command;

use crate::WifiOptions;
use crate::parse::fast_parse_single_csi;

pub struct RX {
    pub addr: String,
    pub port: u64,
    pub socket: UdpSocket,
}

impl Default for RX {
    fn default() -> Self {
        RX {
            addr: "127.0.0.1".into(),
            port: 8008,
            socket: UdpSocket::bind("0.0.0.0:0").expect("Couldn't bind to self (RX)"),
        }
    }
}

pub struct TX {
    pub addr: String,
    pub port: u64,
}

impl fmt::Display for RX {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("RX")
    }
}

impl Terminal for RX {
    fn get_addr(&self) -> &String {
        &self.addr
    }
    fn get_port(&self) -> u64 {
        self.port
    }
}

impl fmt::Display for TX {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("TX")
    }
}

impl Terminal for TX {
    fn get_addr(&self) -> &String {
        &self.addr
    }
    fn get_port(&self) -> u64 {
        self.port
    }
}

impl Drop for TX {
    fn drop(&mut self) {
        self.stop()
            .unwrap_or_else(|e| eprintln!("Stop errored during drop for TX: {e}"));
        self.kill()
            .unwrap_or_else(|e| eprintln!("Kill errored during drop for TX: {e}"));
        eprintln!("Cleaned up TX");
    }
}

impl Drop for RX {
    fn drop(&mut self) {
        self.stop()
            .unwrap_or_else(|e| eprintln!("Stop errored during drop for RX: {e}"));
        self.kill()
            .unwrap_or_else(|e| eprintln!("Kill errored during drop for RX: {e}"));
        eprintln!("Cleaned up RX");
    }
}

pub trait Terminal: Display {
    fn get_addr(&self) -> &String;
    fn get_port(&self) -> u64;
    fn format_addr_port(&self) -> String {
        format!("{}:{}", self.get_addr(), self.get_port())
    }
    fn check_up(&self) -> Result<bool> {
        let status = Command::new("ssh")
            .arg(self.get_addr())
            .arg(r#"ps auxw | grep '^root.*feitcsi -u'"#)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .with_context(|| {
                format!(
                    "Can't reach {} at {} to check if feitcsi -u is running",
                    self,
                    self.get_addr()
                )
            })?;
        Ok(status.code().is_some_and(|i| i == 0))
    }

    fn start(&self) -> Result<()> {
        let name = self.to_string();
        if self.check_up()? {
            eprintln!("{name} is running... trying to kill");
            self.kill()?;
            eprintln!("{name} killed!");
        }
        eprintln!("Starting feitcsi process on {name}");
        Command::new("ssh")
            .arg(self.get_addr())
            .arg("nohup sudo feitcsi -u >/dev/null 2>&1 &")
            .spawn()
            .with_context(|| format!("Failed to start {self}"))?;
        if !self.check_up()? {
            return Err(anyhow!(
                "Started {} process, but it's not running",
                self.to_string()
            ));
        };
        Ok(())
    }

    #[allow(dead_code)]
    fn stop(&self) -> Result<()> {
        if !self.check_up()? {
            return Err(anyhow!(
                "Tried to send 'stop' to {}, but feitcsi not running.",
                self.to_string()
            ));
        }
        let sock = UdpSocket::bind("0.0.0.0:0")?;
        sock.connect(self.format_addr_port())?;
        sock.send("stop".as_bytes())?;
        Ok(())
    }

    fn kill(&self) -> Result<()> {
        Command::new("ssh")
            .arg(self.get_addr())
            .arg(r#"sudo pkill feitcsi --signal SIGINT"#)
            .spawn()
            .with_context(|| format!("Failed to start {self}"))?
            .wait()?;
        if self.check_up()? {
            return Err(anyhow!(
                "Killed {} process, but it's still running",
                self.to_string()
            ));
        };
        Ok(())
    }
}

impl TX {
    pub fn send_tx_cmd(&self, opts: &WifiOptions) -> Result<()> {
        if !self.check_up()? {
            return Err(anyhow!(
                "Tried to send feitcsi command to TX but feitcsi -u is not running."
            ));
        }
        let sock = UdpSocket::bind("0.0.0.0:0")?;
        sock.connect(self.format_addr_port())?;
        sock.send(&opts.to_tx_cmd().into_bytes())?;
        Ok(())
    }
}

impl RX {
    const BUF_SIZE: usize = 272 + 4 * 1992;
    pub fn send_rx_cmd(&self, opts: &WifiOptions) -> Result<()> {
        if !self.check_up()? {
            return Err(anyhow!(
                "Tried to send feitcsi command to TX but feitcsi -u is not running."
            ));
        }
        self.socket.connect(self.format_addr_port())?;
        self.socket.send(opts.to_rx_cmd().as_bytes())?;
        Ok(())
    }

    pub fn flush(&mut self) -> Result<Option<Vec<u8>>> {
        let mut buf = [0u8; Self::BUF_SIZE];
        let mut latest: Option<Vec<u8>> = None;
        self.socket.set_nonblocking(true)?;
        loop {
            match self.socket.recv(&mut buf) {
                Ok(_) => {
                    latest = Some(buf.to_vec());
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => break,
                Err(e) => return Err(e.into()),
            }
        }
        self.socket.set_nonblocking(false)?;
        Ok(latest)
    }

    pub fn avg_csi(&mut self, samps: usize) -> Result<Vec<f32>> {
        let mut buf = [0u8; Self::BUF_SIZE];
        let latest: Vec<u8> = self.flush()?.unwrap_or_else(|| {
            self.socket.recv(&mut buf).expect("Couldn't get CSI");
            buf.to_vec()
        });
        let mut data = fast_parse_single_csi(&latest)?;
        let nr = samps;
        let nc = data.len();
        for _ in 0..(samps - 1) {
            self.socket.recv(&mut buf).expect("Couldn't get CSI");
            let row = fast_parse_single_csi(&buf)?;
            assert!(row.len() == nc);
            data.extend(row);
        }
        let arr = Array2::from_shape_vec((nr, nc), data)?;
        let mean = arr.mean_axis(Axis(0)).unwrap();
        Ok(mean.to_vec())
    }

    pub fn get_csi(&mut self) -> Result<Vec<f32>> {
        let latest = self.flush()?;
        let data = latest.unwrap_or_else(|| {
            let mut buf = [0u8; Self::BUF_SIZE];
            self.socket.recv(&mut buf).expect("Couldn't get CSI");
            buf.to_vec()
        });
        fast_parse_single_csi(&data)
    }
}
