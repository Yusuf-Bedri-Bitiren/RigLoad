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
    #[cfg(feature = "turbojpeg")]
    {
        let slot: &mut [u8] = &mut *out;
        let fill = move |w, h| check_size(meta, &meta.rgb, (w, h)).map(|()| slot);
        if let Some(r) = turbo::decode(&meta.rgb, fill) {
            return r;
        }
    }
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

/// libjpeg-turbo decode (feature `turbojpeg`); everything that isn't a JPEG stays with `image`.
#[cfg(feature = "turbojpeg")]
mod turbo {
    use std::cell::RefCell;
    use std::fs::File;
    use std::io::Read;
    use std::path::Path;

    use turbojpeg::{Decompressor, Image, PixelFormat};

    use crate::error::{Error, Result};

    thread_local! {
        // per worker thread: the decompressor handle and the file buffer are reused
        static STATE: RefCell<(Option<Decompressor>, Vec<u8>)> =
            const { RefCell::new((None, Vec::new())) };
    }

    /// Decode `path` into the RGB buffer `out(width, height)` returns. None if the file isn't a
    /// JPEG, so the caller falls back to the `image` crate.
    pub(super) fn decode<'a>(
        path: &Path,
        out: impl FnOnce(u32, u32) -> Result<&'a mut [u8]>,
    ) -> Option<Result<()>> {
        STATE.with_borrow_mut(|(tj, data)| {
            data.clear();
            if let Err(source) = File::open(path).and_then(|mut f| f.read_to_end(data)) {
                let path = path.to_path_buf();
                return Some(Err(Error::Io { path, source }));
            }
            if !data.starts_with(&[0xFF, 0xD8]) {
                return None; // JPEG SOI marker missing
            }
            let err = |e: turbojpeg::Error| Error::Decode {
                path: path.to_path_buf(),
                msg: format!("libjpeg-turbo: {e}"),
            };
            Some((|| {
                let d = match tj {
                    Some(d) => d,
                    None => tj.insert(Decompressor::new().map_err(err)?),
                };
                let h = d.read_header(data).map_err(err)?;
                let pixels = out(h.width as u32, h.height as u32)?;
                let (width, height, pitch) = (h.width, h.height, h.width * 3);
                let format = PixelFormat::RGB;
                let image = Image {
                    pixels,
                    width,
                    pitch,
                    height,
                    format,
                };
                d.decompress(data, image).map_err(err)
            })())
        })
    }
}

fn not_depth(path: &Path, color: ColorType) -> Error {
    Error::Decode {
        path: path.to_path_buf(),
        msg: format!("expected a 16-bit grayscale PNG, got {color:?}"),
    }
}

/// Decode a JPEG or PNG into 8-bit RGB (grey or RGBA input is converted).
pub fn decode_rgb(path: &Path) -> Result<Rgb> {
    #[cfg(feature = "turbojpeg")]
    {
        let (mut data, mut dims) = (Vec::new(), (0, 0));
        let (buf, d) = (&mut data, &mut dims);
        // written inline so the closure is inferred FnOnce and may hand `buf` out
        if let Some(r) = turbo::decode(path, move |w, h| {
            *d = (w, h);
            buf.resize(w as usize * h as usize * 3, 0);
            Ok(buf.as_mut_slice())
        }) {
            r?;
            let (width, height) = dims;
            return Ok(Rgb {
                width,
                height,
                data,
            });
        }
    }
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

#[cfg(all(test, feature = "turbojpeg"))]
mod turbo_tests {
    use super::*;

    /// libjpeg-turbo (the feature) against the pure-Rust decoder on every fixture JPEG. They
    /// may round the IDCT differently, so the bound is the one tests/test_decode.py uses for
    /// Pillow (itself libjpeg-turbo): max 4 levels, mean < 0.05.
    #[test]
    fn turbojpeg_matches_the_pure_rust_decoder() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/synthetic/rgb");
        let mut n = 0;
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            let turbo = decode_rgb(&path).unwrap();
            let pure = open(&path).unwrap().into_rgb8();
            assert_eq!((turbo.width, turbo.height), pure.dimensions());
            let diff: Vec<u8> = turbo
                .data
                .iter()
                .zip(pure.as_raw())
                .map(|(a, b)| a.abs_diff(*b))
                .collect();
            let mean = diff.iter().map(|&d| d as f64).sum::<f64>() / diff.len() as f64;
            assert!(
                *diff.iter().max().unwrap() <= 4 && mean < 0.05,
                "{path:?}: mean {mean}"
            );
            n += 1;
        }
        assert!(n >= 20);
    }
}
