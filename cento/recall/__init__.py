"""M4 4-Bucket Tri-Channel Recall Engine (32B Dual-Transform Scan + Borrow + BERT-CCPoem FAISS SQ8)."""

from cento.recall.borrow_dict import BorrowDictionary, BorrowExpansion, get_default_borrow_dict
from cento.recall.buckets import (
    BUCKET_RECORD_DTYPE,
    BucketScanner,
    build_structural_buckets,
    infer_query_routing,
    pack_char_sig,
    route_line_to_buckets,
    unpack_record_profile,
)
from cento.recall.ccpoem_faiss import (
    BucketFaissIndex,
    CCPoemQueryEncoder,
    build_ccpoem_faiss_buckets,
    export_ccpoem_int8_onnx,
    extract_ccpoem_embeddings_mps,
)
from cento.recall.retriever import RecallBatch, RecallCandidate, TriChannelRetriever, build_all_buckets

__all__ = [
    "BUCKET_RECORD_DTYPE",
    "BorrowDictionary",
    "BorrowExpansion",
    "BucketFaissIndex",
    "BucketScanner",
    "CCPoemQueryEncoder",
    "RecallBatch",
    "RecallCandidate",
    "TriChannelRetriever",
    "build_all_buckets",
    "build_ccpoem_faiss_buckets",
    "build_structural_buckets",
    "export_ccpoem_int8_onnx",
    "extract_ccpoem_embeddings_mps",
    "get_default_borrow_dict",
    "infer_query_routing",
    "pack_char_sig",
    "route_line_to_buckets",
    "unpack_record_profile",
]
