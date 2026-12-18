use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use fast_image_resize::images::Image;
use fast_image_resize::{FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};
use image::ExtendedColorType;
use image::codecs::jpeg::JpegEncoder;

use crate::error::{Error, Result};
use crate::vision::coords::CaptureRegion;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PixelLayout {
    Bgra,
    Rgba,
}

#[derive(Debug, Clone)]
pub struct RawFrame {
    pub width: u32,
    pub height: u32,
    pub bytes_per_row: usize,
    pub layout: PixelLayout,
    pub bytes: Vec<u8>,
    pub region: CaptureRegion,
}

#[derive(Debug, Clone)]
pub struct EncodedImage {
    pub mime_type: &'static str,
    pub base64: String,
    pub width: u32,
    pub height: u32,
    pub byte_len: usize,
    pub region: CaptureRegion,
}

/// Converts a raw BGRA/RGBA frame (stripping any row-stride padding), downscales with SIMD
/// `fast_image_resize` only when larger than `max_long_edge`, and encodes lossy JPEG in memory.
pub fn encode_jpeg(frame: &RawFrame, max_long_edge: u32, quality: u8) -> Result<EncodedImage> {
    if frame.width == 0 || frame.height == 0 {
        return Err(Error::Image("captured frame has zero dimension".into()));
    }
    let tight_row = (frame.width as usize)
        .checked_mul(4)
        .ok_or_else(|| Error::Image("frame dimensions overflow".into()))?;
    if frame.bytes_per_row < tight_row {
        return Err(Error::Image(format!(
            "bytes_per_row ({}) is smaller than width * 4 ({tight_row})",
            frame.bytes_per_row
        )));
    }
    let needed = frame
        .bytes_per_row
        .checked_mul(frame.height as usize)
        .ok_or_else(|| Error::Image("frame stride overflow".into()))?;
    if frame.bytes.len() < needed {
        return Err(Error::Image(format!(
            "frame buffer too short: got {}, expected at least {needed}",
            frame.bytes.len()
        )));
    }

    let mut rgb = Vec::with_capacity((frame.width as usize) * (frame.height as usize) * 3);
    for row in 0..(frame.height as usize) {
        let start = row * frame.bytes_per_row;
        let line = &frame.bytes[start..start + tight_row];
        match frame.layout {
            PixelLayout::Bgra => {
                for px in line.chunks_exact(4) {
                    rgb.extend_from_slice(&[px[2], px[1], px[0]]);
                }
            }
            PixelLayout::Rgba => {
                for px in line.chunks_exact(4) {
                    rgb.extend_from_slice(&[px[0], px[1], px[2]]);
                }
            }
        }
    }

    let (dst_w, dst_h) = scaled_dims(frame.width, frame.height, max_long_edge);
    let final_rgb = if (dst_w, dst_h) == (frame.width, frame.height) {
        rgb
    } else {
        let src = Image::from_vec_u8(frame.width, frame.height, rgb, PixelType::U8x3)
            .map_err(|e| Error::Image(format!("invalid source image: {e}")))?;
        let mut dst = Image::new(dst_w, dst_h, PixelType::U8x3);
        let mut resizer = Resizer::new();
        let opts = ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::CatmullRom));
        resizer
            .resize(&src, &mut dst, &opts)
            .map_err(|e| Error::Image(format!("resize failed: {e}")))?;
        dst.into_vec()
    };

    let mut jpeg = Vec::new();
    let mut encoder = JpegEncoder::new_with_quality(&mut jpeg, quality);
    encoder
        .encode(&final_rgb, dst_w, dst_h, ExtendedColorType::Rgb8)
        .map_err(|e| Error::Image(format!("JPEG encode failed: {e}")))?;

    let byte_len = jpeg.len();
    Ok(EncodedImage {
        mime_type: "image/jpeg",
        base64: BASE64.encode(&jpeg),
        width: dst_w,
        height: dst_h,
        byte_len,
        region: frame.region,
    })
}

fn scaled_dims(width: u32, height: u32, max_long_edge: u32) -> (u32, u32) {
    let long = width.max(height);
    if long <= max_long_edge {
        return (width, height);
    }
    let ratio = max_long_edge as f64 / long as f64;
    (
        (width as f64 * ratio).round().max(1.0) as u32,
        (height as f64 * ratio).round().max(1.0) as u32,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_padded_bgra_resizes_and_encodes_jpeg() {
        let width = 8u32;
        let height = 4u32;
        let stride = (width as usize) * 4 + 8; // 8-byte padding per row
        let mut bytes = vec![0xAAu8; stride * height as usize];
        for r in 0..height as usize {
            for c in 0..width as usize {
                let off = r * stride + c * 4;
                bytes[off] = 10; // B
                bytes[off + 1] = 20; // G
                bytes[off + 2] = 220; // R
                bytes[off + 3] = 255; // A
            }
        }
        let frame = RawFrame {
            width,
            height,
            bytes_per_row: stride,
            layout: PixelLayout::Bgra,
            bytes,
            region: CaptureRegion {
                origin_x_pt: 0.0,
                origin_y_pt: 0.0,
                width_pt: 8.0,
                height_pt: 4.0,
                scale_factor: 1.0,
                display_id: 1,
                window_id: None,
            },
        };
        let encoded = encode_jpeg(&frame, 4, 80).unwrap();
        assert_eq!((encoded.width, encoded.height), (4, 2));
        let raw = BASE64.decode(&encoded.base64).unwrap();
        assert_eq!(&raw[..2], &[0xFF, 0xD8]); // JPEG SOI marker
        assert_eq!(&raw[raw.len() - 2..], &[0xFF, 0xD9]); // JPEG EOI marker
    }
}
