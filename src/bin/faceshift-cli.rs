use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use faceshift_engine::models::{
    MODEL_CATALOG, default_models_dir, download_model, find_model_spec, verify_sha256,
};
use faceshift_engine::{
    EngineModelPaths, ExecutionProvider, FaceMapping, FaceSwapEngine, FrameMut, FrameRef,
    PixelFormat, SwapConfig, cluster_scanned_faces,
};
use std::io::{BufRead, IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

#[derive(Parser)]
#[command(
    name = "faceshift-cli",
    version,
    about = "Fast local face-swapping engine CLI for macOS (ONNX Runtime + CoreML)"
)]
struct Cli {
    /// Directory containing ONNX models (defaults to ~/Library/Application Support/FaceShift/models)
    #[arg(long, global = true)]
    models_dir: Option<PathBuf>,

    /// Force CPU execution instead of CoreML
    #[arg(long, global = true)]
    cpu: bool,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// List available models and installation status
    Models,
    /// Download required core pack or a specific model ID
    Download {
        /// Model IDs to download (omit for required core pack)
        ids: Vec<String>,
        /// Download all models including optional occlusion and enhancers
        #[arg(long)]
        all: bool,
    },
    /// Swap a source face onto a target image file
    SwapImage {
        #[arg(long)]
        source: PathBuf,
        #[arg(long)]
        target: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, default_value_t = 0.75)]
        color: f32,
        #[arg(long)]
        enhance: bool,
        #[arg(long)]
        no_occluder: bool,
    },
    /// Swap a source face onto a target video file via FFmpeg pipe (preserves original audio)
    SwapVideo {
        #[arg(long)]
        source: PathBuf,
        #[arg(long)]
        target: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, default_value_t = 0.75)]
        color: f32,
        #[arg(long)]
        enhance: bool,
        #[arg(long)]
        no_occluder: bool,
        /// Swap all faces in the video without prompting when multiple people are detected
        #[arg(long)]
        all_faces: bool,
        /// Specific 1-based detected person ID(s) to swap (comma-separated, e.g. "1,3")
        #[arg(long, value_delimiter = ',')]
        faces: Vec<u32>,
    },
    /// Benchmark per-frame swap latency on a target image
    Bench {
        #[arg(long)]
        source: PathBuf,
        #[arg(long)]
        target: PathBuf,
        #[arg(long, default_value_t = 30)]
        iterations: usize,
        #[arg(long, default_value_t = 1)]
        max_faces: u32,
        #[arg(long)]
        enhance: bool,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let models_dir = cli.models_dir.unwrap_or_else(default_models_dir);
    let provider = if cli.cpu {
        ExecutionProvider::Cpu
    } else {
        ExecutionProvider::CoreML
    };

    match cli.command {
        Commands::Models => {
            println!("Models directory: {}", models_dir.display());
            for m in MODEL_CATALOG {
                let p = models_dir.join(m.filename);
                let status = if p.exists() { "installed" } else { "missing" };
                let req = if m.required { "core" } else { "optional" };
                println!(
                    "  {:20} [{:9} | {:8}] {:6.1} MB  {}",
                    m.id,
                    status,
                    req,
                    m.size_bytes as f64 / 1e6,
                    m.display_name
                );
            }
        }
        Commands::Download { ids, all } => {
            let specs: Vec<_> = if all {
                MODEL_CATALOG.iter().collect()
            } else if ids.is_empty() {
                MODEL_CATALOG.iter().filter(|m| m.required).collect()
            } else {
                ids.iter()
                    .map(|id| {
                        find_model_spec(id)
                            .with_context(|| format!("unknown model id: {id}"))
                    })
                    .collect::<Result<Vec<_>>>()?
            };

            for spec in specs {
                let dst = models_dir.join(spec.filename);
                if dst.exists() && verify_sha256(&dst, spec.sha256).unwrap_or(false) {
                    println!("[ok] {} already verified", spec.filename);
                    continue;
                }
                println!("[downloading] {} ({:.1} MB)...", spec.filename, spec.size_bytes as f64 / 1e6);
                let mut last_pct = 101_u64;
                download_model(spec, &models_dir, |done, total| {
                    let pct = (done * 100).checked_div(total).unwrap_or(0);
                    if pct != last_pct && (pct % 10 == 0 || pct == 100) {
                        last_pct = pct;
                        eprint!("\r  {}% ({:.1}/{:.1} MB)", pct, done as f64 / 1e6, total as f64 / 1e6);
                        let _ = std::io::stderr().flush();
                    }
                })?;
                eprintln!("\r  100% verified: {}", dst.display());
            }
        }
        Commands::SwapImage {
            source,
            target,
            output,
            color,
            enhance,
            no_occluder,
        } => {
            let paths = EngineModelPaths::discover(&models_dir, provider);
            let mut engine = FaceSwapEngine::load(&paths)?;
            let src = engine.extract_source_face_from_file(&source)?;
            let mut img = image::ImageReader::open(&target)?
                .with_guessed_format()?
                .decode()?
                .to_rgba8();
            let (w, h) = img.dimensions();
            let mut frame = FrameMut {
                data: img.as_mut(),
                width: w as usize,
                height: h as usize,
                stride: w as usize * 4,
                format: PixelFormat::Rgba8,
            };
            let cfg = SwapConfig {
                color_correction: color,
                enable_enhancer: enhance,
                enable_occluder: !no_occluder,
                enable_smoothing: false,
                ..SwapConfig::default()
            };
            let mapping = FaceMapping {
                source_embedding: src.embedding,
                target_embedding: None,
                similarity_threshold: 0.4,
            };
            let stats = engine.swap_frame(&mut frame, &cfg, &[mapping], 1.0 / 30.0)?;
            img.save(&output)?;
            println!(
                "Swapped {}/{} faces in {:.1} ms (det {:.1}, swap {:.1}, enh {:.1}, blend {:.1}) -> {}",
                stats.faces_swapped,
                stats.faces_detected,
                stats.total_ms,
                stats.detect_ms,
                stats.swap_ms,
                stats.enhance_ms,
                stats.blend_ms,
                output.display()
            );
        }
        Commands::SwapVideo {
            source,
            target,
            output,
            color,
            enhance,
            no_occluder,
            all_faces,
            faces,
        } => {
            let probe = probe_video(&target)?;
            let paths = EngineModelPaths::discover(&models_dir, provider);
            let mut engine = FaceSwapEngine::load(&paths)?;
            let src = engine.extract_source_face_from_file(&source)?;
            let mappings = resolve_video_mappings(
                &mut engine,
                &target,
                probe,
                &src.embedding,
                all_faces,
                &faces,
            )?;
            let (w, h, fps) = (probe.width, probe.height, probe.fps);
            let cfg = SwapConfig {
                color_correction: color,
                enable_enhancer: enhance,
                enable_occluder: !no_occluder,
                enable_smoothing: true,
                ..SwapConfig::default()
            };
            engine.reset_tracking();

            let mut decoder = Command::new("ffmpeg")
                .args([
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    &target.to_string_lossy(),
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgba",
                    "-",
                ])
                .stdout(Stdio::piped())
                .spawn()
                .context("failed to spawn ffmpeg decoder")?;

            let mut encoder = Command::new("ffmpeg")
                .args([
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgba",
                    "-s",
                    &format!("{w}x{h}"),
                    "-r",
                    &format!("{fps:.6}"),
                    "-i",
                    "-",
                    "-i",
                    &target.to_string_lossy(),
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a?",
                    "-c:v",
                    "h264_videotoolbox",
                    "-b:v",
                    "8M",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "copy",
                    &output.to_string_lossy(),
                ])
                .stdin(Stdio::piped())
                .spawn()
                .context("failed to spawn ffmpeg encoder")?;

            let mut dec_out = decoder.stdout.take().context("missing decoder stdout")?;
            let mut enc_in = encoder.stdin.take().context("missing encoder stdin")?;

            let frame_bytes = w * h * 4;
            let mut buf = vec![0_u8; frame_bytes];
            let dt = (1.0 / fps) as f32;
            let started = Instant::now();
            let mut count = 0_u64;

            while read_exact_or_eof(&mut dec_out, &mut buf)? {
                let mut frame = FrameMut {
                    data: &mut buf,
                    width: w,
                    height: h,
                    stride: w * 4,
                    format: PixelFormat::Rgba8,
                };
                let _ = engine.swap_frame(&mut frame, &cfg, &mappings, dt)?;
                enc_in.write_all(&buf)?;
                count += 1;
                if count.is_multiple_of(30) {
                    let eff_fps = count as f64 / started.elapsed().as_secs_f64().max(1e-3);
                    eprint!("\rProcessed {count} frames ({eff_fps:.1} fps)");
                }
            }
            drop(enc_in);
            let _ = decoder.wait();
            let status = encoder.wait()?;
            if !status.success() {
                bail!("ffmpeg encoder exited with status {status}");
            }
            eprintln!(
                "\rDone: {count} frames in {:.1}s -> {}",
                started.elapsed().as_secs_f64(),
                output.display()
            );
        }
        Commands::Bench {
            source,
            target,
            iterations,
            max_faces,
            enhance,
        } => {
            let paths = EngineModelPaths::discover(&models_dir, provider);
            let mut engine = FaceSwapEngine::load(&paths)?;
            let src = engine.extract_source_face_from_file(&source)?;
            let base_img = image::ImageReader::open(&target)?
                .with_guessed_format()?
                .decode()?
                .to_rgba8();
            let (w, h) = base_img.dimensions();
            let mapping = FaceMapping {
                source_embedding: src.embedding,
                target_embedding: None,
                similarity_threshold: 0.4,
            };
            let cfg = SwapConfig {
                enable_enhancer: enhance,
                enable_smoothing: true,
                max_faces,
                ..SwapConfig::default()
            };

            // Warmup run (triggers CoreML specialization).
            let mut warm = base_img.clone();
            let mut wf = FrameMut {
                data: warm.as_mut(),
                width: w as usize,
                height: h as usize,
                stride: w as usize * 4,
                format: PixelFormat::Rgba8,
            };
            let _ = engine.swap_frame(&mut wf, &cfg, std::slice::from_ref(&mapping), 1.0 / 30.0)?;

            let mut total_ms = 0.0_f64;
            let mut det_ms = 0.0_f64;
            let mut swap_ms = 0.0_f64;
            let mut blend_ms = 0.0_f64;

            for _ in 0..iterations {
                let mut img = base_img.clone();
                let mut frame = FrameMut {
                    data: img.as_mut(),
                    width: w as usize,
                    height: h as usize,
                    stride: w as usize * 4,
                    format: PixelFormat::Rgba8,
                };
                let stats =
                    engine.swap_frame(&mut frame, &cfg, std::slice::from_ref(&mapping), 1.0 / 30.0)?;
                total_ms += f64::from(stats.total_ms);
                det_ms += f64::from(stats.detect_ms);
                swap_ms += f64::from(stats.swap_ms);
                blend_ms += f64::from(stats.blend_ms);
            }
            let n = iterations.max(1) as f64;
            let avg = total_ms / n;
            println!(
                "Bench ({iterations} iters, {w}x{h}): avg {:.2} ms ({:.1} fps) | det {:.2} ms | swap {:.2} ms | blend {:.2} ms",
                avg,
                1000.0 / avg.max(0.01),
                det_ms / n,
                swap_ms / n,
                blend_ms / n
            );
        }
    }

    Ok(())
}

fn read_exact_or_eof(r: &mut impl Read, buf: &mut [u8]) -> Result<bool> {
    let mut read_total = 0;
    while read_total < buf.len() {
        let n = r.read(&mut buf[read_total..])?;
        if n == 0 {
            return Ok(false);
        }
        read_total += n;
    }
    Ok(true)
}

#[derive(Clone, Copy)]
struct VideoProbe {
    width: usize,
    height: usize,
    fps: f64,
    duration: f64,
}

fn resolve_video_mappings(
    engine: &mut FaceSwapEngine,
    video_path: &Path,
    probe: VideoProbe,
    source_emb: &faceshift_engine::FaceEmbedding,
    all_faces: bool,
    requested_faces: &[u32],
) -> Result<Vec<FaceMapping>> {
    if all_faces {
        return Ok(vec![FaceMapping {
            source_embedding: source_emb.clone(),
            target_embedding: None,
            similarity_threshold: 0.4,
        }]);
    }

    let sample_fps = if probe.duration > 0.5 {
        (16.0 / probe.duration).clamp(0.25, 2.0)
    } else {
        1.0
    };
    let mut scanner = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            &video_path.to_string_lossy(),
            "-vf",
            &format!("fps={sample_fps:.4}"),
            "-frames:v",
            "16",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "-",
        ])
        .stdout(Stdio::piped())
        .spawn()
        .context("failed to spawn ffmpeg scanner")?;
    let mut scan_out = scanner.stdout.take().context("missing scanner stdout")?;
    let mut buf = vec![0_u8; probe.width * probe.height * 4];
    let mut samples = Vec::new();
    let mut idx = 0_usize;
    while read_exact_or_eof(&mut scan_out, &mut buf)? {
        let ts = (idx as f64) / sample_fps;
        let frame = FrameRef {
            data: &buf,
            width: probe.width,
            height: probe.height,
            stride: probe.width * 4,
            format: PixelFormat::Rgba8,
        };
        if let Ok(found) = engine.scan_frame(&frame, ts, 0.45) {
            samples.extend(found);
        }
        idx += 1;
    }
    let _ = scanner.wait();

    let people = cluster_scanned_faces(&samples, 0.45);
    if people.len() <= 1 {
        return Ok(vec![FaceMapping {
            source_embedding: source_emb.clone(),
            target_embedding: None,
            similarity_threshold: 0.4,
        }]);
    }

    let chosen_ids: Vec<u32> = if !requested_faces.is_empty() {
        requested_faces.to_vec()
    } else if std::io::stdin().is_terminal() {
        eprintln!("Detected {} people in video:", people.len());
        for p in &people {
            eprintln!(
                "  [{}] Person {} — {} appearances (first at {:.1}s, confidence {:.0}%)",
                p.cluster_id,
                p.cluster_id,
                p.appearances,
                p.first_timestamp_sec,
                p.best_score * 100.0
            );
        }
        eprint!("Which face(s) should be swapped? Enter ID(s) comma-separated, or 'all' [1]: ");
        let _ = std::io::stderr().flush();
        let mut line = String::new();
        std::io::stdin().lock().read_line(&mut line)?;
        let trimmed = line.trim();
        if trimmed.eq_ignore_ascii_case("all") {
            return Ok(vec![FaceMapping {
                source_embedding: source_emb.clone(),
                target_embedding: None,
                similarity_threshold: 0.4,
            }]);
        }
        if trimmed.is_empty() {
            vec![people[0].cluster_id]
        } else {
            let parsed: Vec<u32> = trimmed
                .split(',')
                .filter_map(|tok| tok.trim().parse::<u32>().ok())
                .collect();
            if parsed.is_empty() {
                bail!("no valid face IDs entered");
            }
            parsed
        }
    } else {
        vec![people[0].cluster_id]
    };

    let mut out = Vec::new();
    for id in chosen_ids {
        if let Some(person) = people.iter().find(|p| p.cluster_id == id) {
            out.push(FaceMapping {
                source_embedding: source_emb.clone(),
                target_embedding: Some(person.representative_embedding.clone()),
                similarity_threshold: 0.38,
            });
        }
    }
    if out.is_empty() {
        bail!("requested face ID(s) did not match any detected person");
    }
    Ok(out)
}

fn probe_video(path: &Path) -> Result<VideoProbe> {
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate:format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            &path.to_string_lossy(),
        ])
        .output()
        .context("ffprobe is required for CLI swap-video")?;
    if !out.status.success() {
        bail!("ffprobe failed");
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let lines: Vec<&str> = text.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
    if lines.len() < 3 {
        bail!("unexpected ffprobe output: {text}");
    }
    let width: usize = lines[0].parse()?;
    let height: usize = lines[1].parse()?;
    let fps = if let Some((num, den)) = lines[2].split_once('/') {
        let n: f64 = num.parse()?;
        let d: f64 = den.parse()?;
        if d > 0.0 { n / d } else { 30.0 }
    } else {
        lines[2].parse().unwrap_or(30.0)
    };
    let duration = lines.get(3).and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0);
    Ok(VideoProbe {
        width,
        height,
        fps,
        duration,
    })
}
