//! Per-stage time of one augmented LiDAR sample, single-threaded: where does a sample's time go?
//! Same calls, in the same order, as `load_one` in pipeline.rs (augment + LiDAR path).
//!
//! cargo run --release -p rigload-core --example stage_profile -- <manifest> [n] [out_w,out_h]

use std::time::Instant;

use rigload_core::{
    AugmentConfig, AugmentParams, Sample, augment_into, augment_lidar, decode_depth, decode_rgb,
    point_count, project_sparse, read_manifest, read_points_into, transform_points,
};

const STAGES: [&str; 7] = [
    "decode RGB (JPEG)",
    "decode depth (PNG16)",
    "crop + resize + flip + jitter",
    "read points (.bin)",
    "transform points",
    "project sparse depth",
    "total",
];

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let manifest = args
        .get(1)
        .ok_or("usage: stage_profile <manifest> [n] [w,h]")?;
    let n: usize = args.get(2).map_or(Ok(300), |s| s.parse())?;
    let (w, h) = match args.get(3) {
        Some(s) => {
            let (a, b) = s.split_once(',').ok_or("size is w,h")?;
            (a.parse()?, b.parse()?)
        }
        None => (704, 256),
    };
    let cfg = AugmentConfig {
        out_width: w,
        out_height: h,
        ..AugmentConfig::default()
    };
    let samples = read_manifest(std::path::Path::new(manifest))?;
    let samples = &samples[..n.min(samples.len())];
    for m in samples {
        // warm the page cache, like bench.py does
        std::fs::read(&m.rgb)?;
        std::fs::read(&m.depth)?;
        std::fs::read(m.lidar.as_ref().ok_or("needs LiDAR rows")?)?;
    }

    let (mut rgb_out, mut depth_out, mut sparse) = (
        vec![0u8; (w * h * 3) as usize],
        vec![0u16; (w * h) as usize],
        vec![0u16; (w * h) as usize],
    );
    let mut times: Vec<[f64; 7]> = Vec::with_capacity(samples.len());
    for (i, m) in samples.iter().enumerate() {
        let mut t = [0.0; 7];
        let mut lap = Instant::now();
        let mut stage = |k: usize, t: &mut [f64; 7]| {
            t[k] = lap.elapsed().as_secs_f64() * 1e3;
            lap = Instant::now();
        };
        let rgb = decode_rgb(&m.rgb)?;
        stage(0, &mut t);
        let depth = decode_depth(&m.depth)?;
        stage(1, &mut t);
        let p = AugmentParams::draw(&cfg, 0, 0, i as u64, rgb.width, rgb.height);
        let s = Sample { rgb, depth, k: m.k };
        let k = augment_into(&s, &p, w, h, &mut rgb_out, &mut depth_out)?;
        stage(2, &mut t);
        let path = m.lidar.as_ref().ok_or("no lidar")?;
        let mut points = vec![0f32; point_count(path, m.lidar_dims)? * m.lidar_dims];
        read_points_into(path, &mut points)?;
        stage(3, &mut t);
        let tcl = m.t_cam_lidar.ok_or("no T_cam_lidar")?;
        let (a, t2) = augment_lidar(&tcl, &p);
        transform_points(&mut points, m.lidar_dims, &a);
        stage(4, &mut t);
        sparse.fill(0);
        let scale = m.depth_scale / p.scale;
        project_sparse(&points, m.lidar_dims, &t2, &k, w, h, scale, &mut sparse);
        stage(5, &mut t);
        t[6] = t[..6].iter().sum();
        times.push(t);
    }

    println!(
        "{} samples, output {w}x{h}, 1 thread, warm cache",
        samples.len()
    );
    println!("| stage | median ms | mean ms | share of mean total |");
    println!("|---|---:|---:|---:|");
    let mean = |k: usize| times.iter().map(|t| t[k]).sum::<f64>() / times.len() as f64;
    for (k, name) in STAGES.iter().enumerate() {
        let mut v: Vec<f64> = times.iter().map(|t| t[k]).collect();
        v.sort_by(f64::total_cmp);
        let share = 100.0 * mean(k) / mean(6);
        println!(
            "| {name} | {:.2} | {:.2} | {share:.0} % |",
            v[v.len() / 2],
            mean(k)
        );
    }
    Ok(())
}
