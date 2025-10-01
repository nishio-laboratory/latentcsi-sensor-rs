use anyhow::{Context, Result};
use image::RgbImage;
use image::imageops::crop_imm;
use nokhwa::{
    Camera,
    pixel_format::RgbFormat,
    query,
    utils::{CameraFormat, CameraIndex, FrameFormat, RequestedFormat, RequestedFormatType},
};

fn find_camera() -> CameraIndex {
    let backend = nokhwa::native_api_backend().unwrap();
    let mut devices = query(backend).expect("Couldn't enumerate camera devices");
    // when multiple camera devices with the same name exist, the correct one
    // is always the first /dev/videoX.
    // TODO: add a stronger condition in the find closure.
    devices.sort_by(|a, b| a.description().cmp(b.description()));
    devices
        .iter()
        .find(|d| d.human_name().starts_with("HD USB Camera"))
        .expect("Couldn't find correct camera")
        .index()
        .clone()
}

pub fn init_camera() -> Result<Camera> {
    let mut camera = Camera::new(
        find_camera(),
        RequestedFormat::new::<RgbFormat>(RequestedFormatType::Exact(CameraFormat::new(
            nokhwa::utils::Resolution {
                width_x: 1280,
                height_y: 720,
            },
            FrameFormat::MJPEG,
            120,
        ))),
    )
    .with_context(|| "Failed to initialize camera")?;
    camera.open_stream()?;
    Ok(camera)
}


pub fn center_crop(img: RgbImage, size: u32) -> RgbImage {
    let (w, h) = img.dimensions();
    assert!(w >= size && h >= size, "Image too small to crop");

    let left = (w - size) / 2;
    let top = (h - size) / 2;

    // crop returns a view, so convert it back to an owned RgbImage
    crop_imm(&img, left, top, size, size).to_image()
}
