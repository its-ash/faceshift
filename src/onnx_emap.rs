use crate::error::{EngineError, EngineResult};
use half::f16;
use std::fs;
use std::path::Path;

const ONNX_FLOAT: u64 = 1;
const ONNX_FLOAT16: u64 = 10;

/// Extract the 512x512 `emap` projection matrix from an `inswapper_128` ONNX file (FP32 or FP16).
/// Returns row-major `[512 * 512]` `f32` values.
pub fn extract_inswapper_emap(path: &Path) -> EngineResult<Vec<f32>> {
    let bytes = fs::read(path)?;
    extract_emap_from_bytes(&bytes)
}

pub fn extract_emap_from_bytes(bytes: &[u8]) -> EngineResult<Vec<f32>> {
    let graph = find_length_delimited_field(bytes, 7)
        .ok_or_else(|| EngineError::InvalidModel("ONNX file missing GraphProto (field 7)".into()))?;

    let mut candidate: Option<Vec<f32>> = None;
    let mut cursor = 0_usize;
    while cursor < graph.len() {
        let (field_num, wire_type) = read_tag(graph, &mut cursor)?;
        match (field_num, wire_type) {
            (5, 2) => {
                let tensor_bytes = read_bytes(graph, &mut cursor)?;
                if let Some(matrix) = try_parse_512x512_tensor(tensor_bytes)? {
                    candidate = Some(matrix);
                }
            }
            _ => skip_field(graph, &mut cursor, wire_type)?,
        }
    }

    candidate.ok_or_else(|| {
        EngineError::InvalidModel(
            "could not find [512, 512] emap initializer in inswapper ONNX model".into(),
        )
    })
}

fn try_parse_512x512_tensor(buf: &[u8]) -> EngineResult<Option<Vec<f32>>> {
    let mut dims = Vec::new();
    let mut data_type = 0_u64;
    let mut raw_data: Option<&[u8]> = None;
    let mut float_data: Vec<f32> = Vec::new();
    let mut int32_data: Vec<u16> = Vec::new();

    let mut cursor = 0_usize;
    while cursor < buf.len() {
        let (field_num, wire_type) = read_tag(buf, &mut cursor)?;
        match (field_num, wire_type) {
            (1, 0) => dims.push(read_varint(buf, &mut cursor)?),
            (1, 2) => {
                let packed = read_bytes(buf, &mut cursor)?;
                let mut pc = 0;
                while pc < packed.len() {
                    dims.push(read_varint(packed, &mut pc)?);
                }
            }
            (2, 0) => data_type = read_varint(buf, &mut cursor)?,
            (4, 5) => {
                let chunk = read_fixed(buf, &mut cursor, 4)?;
                float_data.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            (4, 2) => {
                let packed = read_bytes(buf, &mut cursor)?;
                if packed.len().is_multiple_of(4) {
                    float_data.reserve(packed.len() / 4);
                    for c in packed.chunks_exact(4) {
                        float_data.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                    }
                }
            }
            (7, 0) => {
                let v = read_varint(buf, &mut cursor)?;
                int32_data.push(v as u16);
            }
            (7, 2) => {
                let packed = read_bytes(buf, &mut cursor)?;
                let mut pc = 0;
                while pc < packed.len() {
                    int32_data.push(read_varint(packed, &mut pc)? as u16);
                }
            }
            (9, 2) => raw_data = Some(read_bytes(buf, &mut cursor)?),
            _ => skip_field(buf, &mut cursor, wire_type)?,
        }
    }

    if dims != [512, 512] {
        return Ok(None);
    }

    let expected = 512 * 512;
    if let Some(raw) = raw_data {
        match data_type {
            ONNX_FLOAT if raw.len() == expected * 4 => {
                let vals = raw
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                return Ok(Some(vals));
            }
            ONNX_FLOAT16 if raw.len() == expected * 2 => {
                let vals = raw
                    .chunks_exact(2)
                    .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
                    .collect();
                return Ok(Some(vals));
            }
            _ => {}
        }
    }

    if data_type == ONNX_FLOAT && float_data.len() == expected {
        return Ok(Some(float_data));
    }
    if data_type == ONNX_FLOAT16 && int32_data.len() == expected {
        let vals = int32_data
            .into_iter()
            .map(|bits| f16::from_bits(bits).to_f32())
            .collect();
        return Ok(Some(vals));
    }

    Ok(None)
}

fn find_length_delimited_field(buf: &[u8], target_field: u64) -> Option<&[u8]> {
    let mut cursor = 0_usize;
    while cursor < buf.len() {
        let (field_num, wire_type) = read_tag(buf, &mut cursor).ok()?;
        if field_num == target_field && wire_type == 2 {
            return read_bytes(buf, &mut cursor).ok();
        }
        skip_field(buf, &mut cursor, wire_type).ok()?;
    }
    None
}

#[inline]
fn read_varint(buf: &[u8], cursor: &mut usize) -> EngineResult<u64> {
    let mut out = 0_u64;
    let mut shift = 0_u32;
    while *cursor < buf.len() {
        let b = buf[*cursor];
        *cursor += 1;
        out |= u64::from(b & 0x7F) << shift;
        if b & 0x80 == 0 {
            return Ok(out);
        }
        shift += 7;
        if shift >= 64 {
            return Err(EngineError::InvalidModel("protobuf varint overflow".into()));
        }
    }
    Err(EngineError::InvalidModel("unexpected EOF in varint".into()))
}

#[inline]
fn read_tag(buf: &[u8], cursor: &mut usize) -> EngineResult<(u64, u64)> {
    let tag = read_varint(buf, cursor)?;
    Ok((tag >> 3, tag & 0x07))
}

#[inline]
fn read_bytes<'a>(buf: &'a [u8], cursor: &mut usize) -> EngineResult<&'a [u8]> {
    let len = read_varint(buf, cursor)? as usize;
    let end = cursor
        .checked_add(len)
        .ok_or_else(|| EngineError::InvalidModel("protobuf length overflow".into()))?;
    if end > buf.len() {
        return Err(EngineError::InvalidModel("truncated protobuf field".into()));
    }
    let slice = &buf[*cursor..end];
    *cursor = end;
    Ok(slice)
}

#[inline]
fn read_fixed<'a>(buf: &'a [u8], cursor: &mut usize, n: usize) -> EngineResult<&'a [u8]> {
    let end = cursor
        .checked_add(n)
        .ok_or_else(|| EngineError::InvalidModel("protobuf fixed overflow".into()))?;
    if end > buf.len() {
        return Err(EngineError::InvalidModel("truncated fixed field".into()));
    }
    let slice = &buf[*cursor..end];
    *cursor = end;
    Ok(slice)
}

fn skip_field(buf: &[u8], cursor: &mut usize, wire_type: u64) -> EngineResult<()> {
    match wire_type {
        0 => {
            let _ = read_varint(buf, cursor)?;
        }
        1 => {
            let _ = read_fixed(buf, cursor, 8)?;
        }
        2 => {
            let _ = read_bytes(buf, cursor)?;
        }
        5 => {
            let _ = read_fixed(buf, cursor, 4)?;
        }
        other => {
            return Err(EngineError::InvalidModel(format!(
                "unsupported protobuf wire type {other}"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_varint(out: &mut Vec<u8>, mut v: u64) {
        loop {
            let b = (v & 0x7F) as u8;
            v >>= 7;
            if v == 0 {
                out.push(b);
                break;
            }
            out.push(b | 0x80);
        }
    }

    #[test]
    fn extracts_fp16_emap_from_synthetic_onnx() {
        let mut tensor = Vec::new();
        // dims = [512, 512]
        tensor.push(1 << 3);
        push_varint(&mut tensor, 512);
        tensor.push(1 << 3);
        push_varint(&mut tensor, 512);
        // data_type = FLOAT16 (10)
        tensor.push(2 << 3);
        push_varint(&mut tensor, ONNX_FLOAT16);
        // raw_data
        let mut raw = Vec::with_capacity(512 * 512 * 2);
        for i in 0..(512 * 512) {
            let v = if i == 0 { 1.5_f32 } else { 0.0_f32 };
            raw.extend_from_slice(&f16::from_f32(v).to_le_bytes());
        }
        tensor.push((9 << 3) | 2);
        push_varint(&mut tensor, raw.len() as u64);
        tensor.extend_from_slice(&raw);

        let mut graph = Vec::new();
        graph.push((5 << 3) | 2);
        push_varint(&mut graph, tensor.len() as u64);
        graph.extend_from_slice(&tensor);

        let mut model = Vec::new();
        model.push((7 << 3) | 2);
        push_varint(&mut model, graph.len() as u64);
        model.extend_from_slice(&graph);

        let emap = extract_emap_from_bytes(&model).expect("should parse fp16 emap");
        assert_eq!(emap.len(), 512 * 512);
        assert!((emap[0] - 1.5).abs() < 1e-3);
        assert!(emap[1].abs() < 1e-6);
    }
}
