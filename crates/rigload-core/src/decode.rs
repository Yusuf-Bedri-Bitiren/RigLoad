use std::path::Path;

use image::{ColorType, DynamicImage, ImageDecoder, ImageError, ImageReader};

use crate::error::{Error, Result};
use crate::manifest::SampleMeta;

/// 8-bit RGB, row-major HWC: pixel (u, v) channel c is `data[(v * width + u) * 3 + c]`.
#[derive(Debug, Clone)]
pub struct Rgb {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

/// 16-bit depth, row-major HW. Metres = value / depth_scale; 0 = invalid.
#[derive(Debug, Clone)]
pub struct Depth {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u16>,
}

/// One decoded sample. Owns its buffers.
#[derive(Debug, Clone)]
pub struct Sample {
    pub rgb: Rgb,
    pub depth: Depth,
    pub k: [[f64; 3]; 3],
}

fn image_err(path: &Path) -> impl FnOnce(ImageError) -> Error + '_ {
    |e| match e {
        ImageError::IoError(source) => Error::Io {
            path: path.to_path_buf(),
            source,
        },
        other => Error::Decode {
            path: path.to_path_buf(),
            msg: other.to_string(),
        },
    }
}

fn open(path: &Path) -> Result<DynamicImage> {
    image::open(path).map_err(image_err(path))
}

/// A decoder that hasn't decoded yet: size and colour type are known, pixels not.
fn decoder(path: &Path) -> Result<impl ImageDecoder> {
    let reader = ImageReader::open(path).map_err(|e| image_err(path)(e.into()))?;
    reader.into_decoder().map_err(image_err(path))
}

fn check_size(meta: &SampleMeta, path: &Path, (w, h): (u32, u32)) -> Result<()> {
    if (w, h) == (meta.width, meta.height) {
        return Ok(());
    }
    Err(Error::Decode {
        path: path.to_path_buf(),
        msg: format!(
            "size {w}x{h} does not match manifest {}x{} (sample {})",
            meta.width, meta.height, meta.id
        ),
    })
}

/// Decode a sample's RGB straight into `out` (HWC, the manifest's size), with no intermediate
/// buffer. Files that aren't 8-bit RGB (grey, RGBA) are converted, at the cost of one copy.
pub fn decode_rgb_into(meta: &SampleMeta, out: &mut [u8]) -> Result<()> {
    let d = decoder(&meta.rgb)?;
    check_size(meta, &meta.rgb, d.dimensions())?;
    if d.color_type() == ColorType::Rgb8 {
        return d.read_image(out).map_err(image_err(&meta.rgb));
    }
    out.copy_from_slice(&decode_rgb(&meta.rgb)?.data);
    Ok(())
}

/// Decode a sample's 16-bit depth straight into `out` (HW, the manifest's size).
pub fn decode_depth_into(meta: &SampleMeta, out: &mut [u16]) -> Result<()> {
    let d = decoder(&meta.depth)?;
    check_size(meta, &meta.depth, d.dimensions())?;
    if d.color_type() != ColorType::L16 {
        return Err(not_depth(&meta.depth, d.color_type()));
    }
    // the decoder writes native-endian samples, which is what a u16 slice holds
    d.read_image(bytemuck::cast_slice_mut(out))
        .map_err(image_err(&meta.depth))
}

fn not_depth(path: &Path, color: ColorType) -> Error {
    Error::Decode {
        path: path.to_path_buf(),
        msg: format!("expected a 16-bit grayscale PNG, got {color:?}"),
    }
}

/// Decode a JPEG or PNG into 8-bit RGB (grey or RGBA input is converted).
pub fn decode_rgb(path: &Path) -> Result<Rgb> {
    let img = open(path)?.into_rgb8(); // no copy when the file is already 8-bit RGB
    Ok(Rgb {
        width: img.width(),
        height: img.height(),
        data: img.into_raw(),
    })
}

/// Decode a 16-bit single-channel PNG. Anything else is an error, never a silent conversion:
/// rescaling 8-bit data would corrupt metric depth.
pub fn decode_depth(path: &Path) -> Result<Depth> {
    match open(path)? {
        DynamicImage::ImageLuma16(img) => Ok(Depth {
            width: img.width(),
            height: img.height(),
            data: img.into_raw(),
        }),
        other => Err(not_depth(path, other.color())),
    }
}

/// Decode a sample's RGB and dense depth, and check both match the manifest's size.
pub fn load_sample(meta: &SampleMeta) -> Result<Sample> {
    let rgb = decode_rgb(&meta.rgb)?;
    let depth = decode_depth(&meta.depth)?;
    check_size(meta, &meta.rgb, (rgb.width, rgb.height))?;
    check_size(meta, &meta.depth, (depth.width, depth.height))?;
    Ok(Sample {
        rgb,
        depth,
        k: meta.k,
    })
}
