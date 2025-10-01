#![allow(dead_code)]
use anyhow::{Result, anyhow};
use byteorder::{ByteOrder, LittleEndian as LE};
use ndarray::{Array3, Ix3};
use num_complex::Complex;

const HDR_LEN: usize = 272;

const RATE_MCS_MOD_TYPE_POS: u32 = 8;
const RATE_MCS_MOD_TYPE_MSK: u32 = 0x7 << RATE_MCS_MOD_TYPE_POS;
const RATE_MCS_CCK_MSK: u32 = 0 << RATE_MCS_MOD_TYPE_POS;
const RATE_MCS_LEGACY_OFDM_MSK: u32 = 1 << RATE_MCS_MOD_TYPE_POS;
const RATE_MCS_HT_MSK: u32 = 2 << RATE_MCS_MOD_TYPE_POS;
const RATE_MCS_VHT_MSK: u32 = 3 << RATE_MCS_MOD_TYPE_POS;
const RATE_MCS_HE_MSK: u32 = 4 << RATE_MCS_MOD_TYPE_POS;
const RATE_MCS_EHT_MSK: u32 = 5 << RATE_MCS_MOD_TYPE_POS;

const RATE_MCS_CHAN_WIDTH_POS: u32 = 11;
const RATE_MCS_CHAN_WIDTH_MSK: u32 = 0x7 << RATE_MCS_CHAN_WIDTH_POS;
const RATE_MCS_CHAN_WIDTH_20: u32 = 0 << RATE_MCS_CHAN_WIDTH_POS;
const RATE_MCS_CHAN_WIDTH_40: u32 = 1 << RATE_MCS_CHAN_WIDTH_POS;
const RATE_MCS_CHAN_WIDTH_80: u32 = 2 << RATE_MCS_CHAN_WIDTH_POS;
const RATE_MCS_CHAN_WIDTH_160: u32 = 3 << RATE_MCS_CHAN_WIDTH_POS;
const RATE_MCS_CHAN_WIDTH_320: u32 = 4 << RATE_MCS_CHAN_WIDTH_POS;

const RATE_HT_MCS_CODE_MSK: u32 = 7;

const RATE_MCS_ANT_A_POS: u32 = 14;
const RATE_MCS_ANT_A_MSK: u32 = 1 << RATE_MCS_ANT_A_POS;
const RATE_MCS_ANT_B_POS: u32 = 15;
const RATE_MCS_ANT_B_MSK: u32 = 1 << RATE_MCS_ANT_B_POS;

const RATE_MCS_LDPC_POS: u32 = 16;
const RATE_MCS_LDPC_MSK: u32 = 1 << RATE_MCS_LDPC_POS;
const RATE_MCS_SS_POS: u32 = 16;
const RATE_MCS_SS_MSK: u32 = 1 << RATE_MCS_SS_POS;
const RATE_MCS_BEAMF_POS: u32 = 16;
const RATE_MCS_BEAMF_MSK: u32 = 1 << RATE_MCS_BEAMF_POS;

#[derive(Debug, Clone, Copy)]
enum RateFormat {
    Cck,
    LegacyOfdm,
    Ht,
    Vht,
    He,
    Eht,
    Unknown,
}

#[derive(Debug, Clone, Copy)]
enum ChannelWidth {
    W20,
    W40,
    W80,
    W160,
    W320,
    Unknown,
}

#[derive(Debug, Clone)]
struct Header {
    csi_size: u32,
    ftm_clock: u32,
    num_rx: u8,
    num_tx: u8,
    num_subcarriers: u32,
    rssi1: u32,
    rssi2: u32,
    source_mac: [u8; 6],
    source_mac_string: String,
    rate_flags: u32,
    rate_format: RateFormat,
    channel_width: ChannelWidth,
    mcs: u32,
    antenna_a: bool,
    antenna_b: bool,
    ldpc: bool,
    ss: u8,
    beamforming: bool,
}

#[derive(Debug, Clone)]
pub struct Frame {
    header: Header,
    // Shape: [num_subcarriers, num_rx, num_tx]
    pub csi_matrix: Array3<Complex<i16>>,
}

fn parse_header(buf: &[u8]) -> Result<Header> {
    if buf.len() < HDR_LEN {
        return Err(anyhow!("short header: {} < {}", buf.len(), HDR_LEN));
    }

    let csi_size = LE::read_u32(&buf[0..4]);
    let ftm_clock = LE::read_u32(&buf[8..12]);
    let num_rx = buf[46];
    let num_tx = buf[47];
    let num_subcarriers = LE::read_u32(&buf[52..56]);
    let rssi1 = LE::read_u32(&buf[60..64]);
    let rssi2 = LE::read_u32(&buf[64..68]);

    let mut mac = [0u8; 6];
    mac.copy_from_slice(&buf[68..74]);
    let mac_str = format!(
        "{:02x}:{:02x}:{:02x}:{:02x}:{:02x}:{:02x}",
        mac[0], mac[1], mac[2], mac[3], mac[4], mac[5]
    );

    let rate_flags = LE::read_u32(&buf[92..96]);

    let rf_masked = rate_flags & RATE_MCS_MOD_TYPE_MSK;
    let rate_format = match rf_masked {
        RATE_MCS_CCK_MSK => RateFormat::Cck,
        RATE_MCS_LEGACY_OFDM_MSK => RateFormat::LegacyOfdm,
        RATE_MCS_VHT_MSK => RateFormat::Vht,
        RATE_MCS_HT_MSK => RateFormat::Ht,
        RATE_MCS_HE_MSK => RateFormat::He,
        RATE_MCS_EHT_MSK => RateFormat::Eht,
        _ => RateFormat::Unknown,
    };

    let cw_masked = rate_flags & RATE_MCS_CHAN_WIDTH_MSK;
    let channel_width = match cw_masked {
        RATE_MCS_CHAN_WIDTH_20 => ChannelWidth::W20,
        RATE_MCS_CHAN_WIDTH_40 => ChannelWidth::W40,
        RATE_MCS_CHAN_WIDTH_80 => ChannelWidth::W80,
        RATE_MCS_CHAN_WIDTH_160 => ChannelWidth::W160,
        RATE_MCS_CHAN_WIDTH_320 => ChannelWidth::W320,
        _ => ChannelWidth::Unknown,
    };

    let mcs = rate_flags & RATE_HT_MCS_CODE_MSK;
    let antenna_a = (rate_flags & RATE_MCS_ANT_A_MSK) != 0;
    let antenna_b = (rate_flags & RATE_MCS_ANT_B_MSK) != 0;
    let ldpc = (rate_flags & RATE_MCS_LDPC_MSK) != 0;
    let ss = if (rate_flags & RATE_MCS_SS_MSK) != 0 {
        2
    } else {
        1
    };
    let beamforming = (rate_flags & RATE_MCS_BEAMF_MSK) != 0;

    let num_rx_eff = num_rx;
    // if true {
    //     // data["header"]["num_rx"] = 1  # TODO: Try to reproduce RX2
    //     num_rx_eff = 1;
    // }

    Ok(Header {
        csi_size,
        ftm_clock,
        num_rx: num_rx_eff,
        num_tx,
        num_subcarriers,
        rssi1,
        rssi2,
        source_mac: mac,
        source_mac_string: mac_str,
        rate_flags,
        rate_format,
        channel_width,
        mcs,
        antenna_a,
        antenna_b,
        ldpc,
        ss,
        beamforming,
    })
}

fn parse_csi_data(data: &[u8], h: &Header) -> Result<Array3<Complex<i16>>> {
    let nr = h.num_rx as usize;
    let nt = h.num_tx as usize;
    let ns = h.num_subcarriers as usize;

    let need = ns
        .checked_mul(nr)
        .and_then(|x| x.checked_mul(nt))
        .and_then(|x| x.checked_mul(4))
        .ok_or_else(|| anyhow!("size overflow"))?;

    if data.len() < need {
        return Err(anyhow!("short CSI: {} < {}", data.len(), need));
    }

    let mut arr: Array3<Complex<i16>> = Array3::from_elem(Ix3(ns, nr, nt), Complex::new(0, 0));

    let mut pos = 0usize;
    for j in 0..nr {
        for k in 0..nt {
            for n in 0..ns {
                let re = LE::read_i16(&data[pos..pos + 2]);
                let im = LE::read_i16(&data[pos + 2..pos + 4]);
                pos += 4;
                arr[(n, j, k)] = Complex::new(re, im);
            }
        }
    }
    Ok(arr)
}

pub fn fast_parse_single_csi(input: &[u8]) -> Result<Vec<f32>> {
    if input.len() < 272 + 4 * 1992 {
        return Err(anyhow!("Input too small"));
    }
    let hdr = parse_header(&input[..HDR_LEN])?;
    let data = &input[HDR_LEN..];
    // let nr = hdr.num_rx as usize;
    let nr = 1;
    let nt = hdr.num_tx as usize;
    let ns = hdr.num_subcarriers as usize;
    let num_samples = ns * nr * nt;
    if data.len() < num_samples {
        return Err(anyhow!("short CSI: {} < {}", data.len(), num_samples));
    }
    let mut out = Vec::with_capacity(num_samples);
    let mut pos = 0usize;
    for _i in 0..num_samples {
        let re = LE::read_i16(&data[pos..pos + 2]) as f32;
        let im = LE::read_i16(&data[pos + 2..pos + 4]) as f32;
        out.push((re * re + im * im).sqrt());
        pos += 4;
    }
    Ok(out)
}

pub fn parse_frames(input: &[u8]) -> Result<Vec<Frame>> {
    let mut out = Vec::new();
    let mut step = 0usize;

    while step < input.len() {
        if input.len() - step < HDR_LEN {
            return Err(anyhow!("truncated header at {}", step));
        }
        let hdr = parse_header(&input[step..step + HDR_LEN])?;
        step += HDR_LEN;

        let csi_size = hdr.csi_size as usize;
        if input.len() - step < csi_size {
            return Err(anyhow!("truncated CSI at {}", step));
        }
        let csi = parse_csi_data(&input[step..step + csi_size], &hdr)?;
        step += csi_size;

        out.push(Frame {
            header: hdr,
            csi_matrix: csi,
        });
    }
    Ok(out)
}
