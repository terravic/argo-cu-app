use serde::Serialize;

/// Logical-point geometry of a captured display or window (macOS `CGEvent` coordinate space).
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct CaptureRegion {
    pub origin_x_pt: f64,
    pub origin_y_pt: f64,
    pub width_pt: f64,
    pub height_pt: f64,
    pub scale_factor: f64,
    pub display_id: u32,
    pub window_id: Option<u32>,
}

/// Global logical display point passed to `CGEvent` (not Retina physical pixels).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScreenPoint {
    pub x_pt: f64,
    pub y_pt: f64,
}

impl CaptureRegion {
    /// Maps normalized `0..=999` model coordinates to global logical screen points.
    /// Out-of-range coordinates are clamped before scaling.
    pub fn denormalize(&self, x: i64, y: i64) -> ScreenPoint {
        let nx = x.clamp(0, 999) as f64 / 1000.0;
        let ny = y.clamp(0, 999) as f64 / 1000.0;
        ScreenPoint {
            x_pt: self.origin_x_pt + nx * self.width_pt,
            y_pt: self.origin_y_pt + ny * self.height_pt,
        }
    }

    /// Computes aspect-preserving target pixel dimensions capped on the long edge.
    pub fn target_pixels(&self, max_long_edge: u32) -> (u32, u32) {
        let w = (self.width_pt * self.scale_factor).max(1.0);
        let h = (self.height_pt * self.scale_factor).max(1.0);
        let long = w.max(h);
        let ratio = if long > max_long_edge as f64 {
            max_long_edge as f64 / long
        } else {
            1.0
        };
        (
            (w * ratio).round().max(1.0) as u32,
            (h * ratio).round().max(1.0) as u32,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn denormalizes_retina_and_negative_origin_and_window() {
        let retina = CaptureRegion {
            origin_x_pt: 0.0,
            origin_y_pt: 0.0,
            width_pt: 1512.0,
            height_pt: 982.0,
            scale_factor: 2.0,
            display_id: 1,
            window_id: None,
        };
        let mid = retina.denormalize(500, 500);
        assert!((mid.x_pt - 756.0).abs() < 1e-6);
        assert!((mid.y_pt - 491.0).abs() < 1e-6);

        let left_monitor = CaptureRegion {
            origin_x_pt: -1920.0,
            origin_y_pt: 100.0,
            width_pt: 1920.0,
            height_pt: 1080.0,
            scale_factor: 1.0,
            display_id: 2,
            window_id: None,
        };
        let tl = left_monitor.denormalize(-50, 0);
        assert_eq!(
            tl,
            ScreenPoint {
                x_pt: -1920.0,
                y_pt: 100.0
            }
        );
        let br = left_monitor.denormalize(1500, 999);
        assert!((br.x_pt - (-1920.0 + 0.999 * 1920.0)).abs() < 1e-6);
        assert!((br.y_pt - (100.0 + 0.999 * 1080.0)).abs() < 1e-6);

        let window = CaptureRegion {
            origin_x_pt: 240.0,
            origin_y_pt: 80.0,
            width_pt: 800.0,
            height_pt: 600.0,
            scale_factor: 2.0,
            display_id: 1,
            window_id: Some(42),
        };
        assert_eq!(
            window.denormalize(250, 500),
            ScreenPoint {
                x_pt: 440.0,
                y_pt: 380.0
            }
        );
    }

    #[test]
    fn preserves_aspect_ratio_without_upscaling() {
        let r = CaptureRegion {
            origin_x_pt: 0.0,
            origin_y_pt: 0.0,
            width_pt: 1512.0,
            height_pt: 982.0,
            scale_factor: 2.0,
            display_id: 1,
            window_id: None,
        };
        assert_eq!(r.target_pixels(1280), (1280, 831));

        let small = CaptureRegion {
            width_pt: 640.0,
            height_pt: 480.0,
            scale_factor: 1.0,
            ..r
        };
        assert_eq!(small.target_pixels(1280), (640, 480));
    }
}
