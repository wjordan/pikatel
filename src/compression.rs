//! Database byte-block adapters to the codec library.
pub fn compress(src: &[u8], level: i32) -> Result<Vec<u8>, String> { Ok(zform::bytes::encode(src, level)) }
pub fn decompress_bounded(src: &[u8], limit: usize) -> Result<Vec<u8>, String> { zform::bytes::decode(src, limit).map_err(|e| e.to_string()) }
pub fn decompress_exact(src: &[u8], size: usize) -> Result<Vec<u8>, String> { zform::bytes::decode_exact(src, size).map_err(|e| e.to_string()) }
pub fn decoded_size(src: &[u8], limit: usize) -> Result<usize, String> { zform::bytes::decoded_size(src, limit).map_err(|e| e.to_string()) }
#[derive(Default)]
pub struct Encoder;
impl Encoder {
    pub fn new() -> Result<Self, String> { Ok(Self) }
    pub fn compress_into(&mut self, src: &[u8], level: i32, dst: &mut Vec<u8>) -> Result<(), String> { zform::bytes::encode_into(src, level, dst); Ok(()) }
}
