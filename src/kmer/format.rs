use serde::{Deserialize, Serialize};

#[derive(Clone, Debug)]
pub struct SampleEntry {
    pub index: u32,
    pub sample_id: String,
    pub kmc_prefix: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BucketPartSummary {
    pub bucket_id: usize,
    pub n_kmers: u64,
    pub bkmer_part: String,
    pub pgen_records_part: String,
    pub pgen_types_part: String,
    pub pgen_lengths_part: String,
    pub pgen_max_record_len: u32,
    pub pgen_max_record_type: u8,
}
