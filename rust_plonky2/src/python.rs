use crate::prelude::{Field, Hasher, PoseidonHash, PrimeField64, F};
use crate::proof1::{proof1_pca_proof, proof1_vector_proof};
use crate::proof2::{
    proof2_hash_pca_proof, proof2_hash_raw_proof, proof2_hybrid_pca_proof, proof2_hybrid_raw_proof,
    Proof2HashPcaContext, Proof2HashRawContext, Proof2SetupMetrics,
};
use crate::proof3::{
    proof3_hash_pca_proof, proof3_hash_raw_proof, proof3_hybrid_pca_proof, proof3_hybrid_raw_proof,
    Proof3HashPcaContext, Proof3HashRawContext, Proof3SetupMetrics,
};
use crate::proof4::proof4_merge_proof;
use crate::utils::metrics::ProofMetrics;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

#[pyclass(name = "Proof2HashRawContext", unsendable)]
struct PyProof2HashRawContext {
    inner: Proof2HashRawContext,
}

#[pymethods]
impl PyProof2HashRawContext {
    #[new]
    fn new(batch_size: usize, slots: usize, dim: usize, depth: usize) -> PyResult<Self> {
        let inner = Proof2HashRawContext::new(batch_size, slots, dim, depth)
            .map_err(to_py_runtime_error)?;
        Ok(Self { inner })
    }

    fn setup_metrics(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        setup_metrics_to_dict(py, self.inner.setup_metrics())
    }

    #[allow(clippy::too_many_arguments)]
    fn prove(
        &self,
        py: Python<'_>,
        valids: Vec<Vec<u64>>,                  // (B,S), valid bit
        payloads: Vec<Vec<u64>>,                // (B,S), payload / pi
        raw_vectors: Vec<Vec<Vec<i64>>>,        // (B,S,D), 原始向量 x
        projection_vectors: Vec<Vec<Vec<i64>>>, // (B,H,D), path 投影向量
        thresholds: Vec<Vec<i64>>,              // (B,H), path 阈值
        threshold_payloads: Vec<Vec<u64>>,      // threshold key payload, same shape as thresholds
        route_bits: Vec<Vec<u64>>,              // (B,H), 公开 bucket route bits
        dummy_payload: u64,                     // (1,), dummy payload
        alpha: u64,                             // (1,), 挑战 alpha
        betas: Vec<u64>,                        // (D,), 挑战 beta
    ) -> PyResult<Py<PyDict>> {
        let metrics = self
            .inner
            .prove(
                valids,
                payloads,
                raw_vectors,
                projection_vectors,
                thresholds,
                threshold_payloads,
                route_bits,
                dummy_payload,
                alpha,
                betas,
            )
            .map_err(to_py_runtime_error)?;
        metrics_to_dict(py, metrics)
    }
}

#[pyclass(name = "Proof2HashPcaContext", unsendable)]
struct PyProof2HashPcaContext {
    inner: Proof2HashPcaContext,
}

#[pymethods]
impl PyProof2HashPcaContext {
    #[new]
    fn new(
        batch_size: usize,
        slots: usize,
        raw_dim: usize,
        reduced_dim: usize,
        depth: usize,
        bind_reduced_vectors: bool,
    ) -> PyResult<Self> {
        let inner = Proof2HashPcaContext::new(
            batch_size,
            slots,
            raw_dim,
            reduced_dim,
            depth,
            bind_reduced_vectors,
        )
        .map_err(to_py_runtime_error)?;
        Ok(Self { inner })
    }

    fn setup_metrics(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        setup_metrics_to_dict(py, self.inner.setup_metrics())
    }

    #[allow(clippy::too_many_arguments)]
    fn prove(
        &self,
        py: Python<'_>,
        valids: Vec<Vec<u64>>,                  // (B,S), valid bit
        payloads: Vec<Vec<u64>>,                // (B,S), payload / pi
        raw_vectors: Vec<Vec<Vec<i64>>>,        // (B,S,D_x), 原始向量 x
        reduced_vectors: Vec<Vec<Vec<i64>>>,    // (B,S,D_z), materialized routing 向量 z
        projection_vectors: Vec<Vec<Vec<i64>>>, // (B,H,D_z), path 投影向量
        thresholds: Vec<Vec<i64>>,              // (B,H), path 阈值
        threshold_payloads: Vec<Vec<u64>>,      // threshold key payload, same shape as thresholds
        route_bits: Vec<Vec<u64>>,              // (B,H), 公开 bucket route bits
        dummy_payload: u64,                     // (1,), dummy payload
        alpha: u64,                             // (1,), 挑战 alpha
        betas: Vec<u64>,                        // (D_x+D_z,), 挑战 beta
    ) -> PyResult<Py<PyDict>> {
        let metrics = self
            .inner
            .prove(
                valids,
                payloads,
                raw_vectors,
                reduced_vectors,
                projection_vectors,
                thresholds,
                threshold_payloads,
                route_bits,
                dummy_payload,
                alpha,
                betas,
            )
            .map_err(to_py_runtime_error)?;
        metrics_to_dict(py, metrics)
    }
}

#[pyclass(name = "Proof3HashRawContext", unsendable)]
struct PyProof3HashRawContext {
    inner: Proof3HashRawContext,
}

#[pymethods]
impl PyProof3HashRawContext {
    #[new]
    fn new(batch_size: usize, slots: usize, dim: usize, depth: usize) -> PyResult<Self> {
        let inner = Proof3HashRawContext::new(batch_size, slots, dim, depth)
            .map_err(to_py_runtime_error)?;
        Ok(Self { inner })
    }

    fn setup_metrics(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        proof3_setup_metrics_to_dict(py, self.inner.setup_metrics())
    }

    #[allow(clippy::too_many_arguments)]
    fn prove(
        &self,
        py: Python<'_>,
        query: Vec<i64>,                        // (D,), 公开 query
        valids: Vec<Vec<u64>>,                  // (B,S), valid bit
        payloads: Vec<Vec<u64>>,                // (B,S), payload / pi
        raw_vectors: Vec<Vec<Vec<i64>>>,        // (B,S,D), 原始向量 x
        projection_vectors: Vec<Vec<Vec<i64>>>, // (B,H,D), path 投影向量
        thresholds: Vec<Vec<i64>>,              // (B,H), path 阈值
        threshold_payloads: Vec<Vec<u64>>,      // threshold key payload, same shape as thresholds
        path_bits: Vec<Vec<u64>>,               // (B,H), hidden selected path
        route_siblings: Vec<Vec<u64>>,          // (B,H), routing tree siblings
        bucket_siblings: Vec<Vec<u64>>,         // (B,H), bucket table siblings
        pad_distance: u64,                      // (1,), invalid slot 距离
    ) -> PyResult<Py<PyDict>> {
        let metrics = self
            .inner
            .prove(
                query,
                valids,
                payloads,
                raw_vectors,
                projection_vectors,
                thresholds,
                threshold_payloads,
                path_bits,
                route_siblings,
                bucket_siblings,
                pad_distance,
            )
            .map_err(to_py_runtime_error)?;
        metrics_to_dict(py, metrics)
    }
}

#[pyclass(name = "Proof3HashPcaContext", unsendable)]
struct PyProof3HashPcaContext {
    inner: Proof3HashPcaContext,
}

#[pymethods]
impl PyProof3HashPcaContext {
    #[new]
    fn new(
        batch_size: usize,
        slots: usize,
        raw_dim: usize,
        reduced_dim: usize,
        depth: usize,
        bind_reduced_vectors: bool,
    ) -> PyResult<Self> {
        let inner = Proof3HashPcaContext::new(
            batch_size,
            slots,
            raw_dim,
            reduced_dim,
            depth,
            bind_reduced_vectors,
        )
        .map_err(to_py_runtime_error)?;
        Ok(Self { inner })
    }

    fn setup_metrics(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        proof3_setup_metrics_to_dict(py, self.inner.setup_metrics())
    }

    #[allow(clippy::too_many_arguments)]
    fn prove(
        &self,
        py: Python<'_>,
        query: Vec<i64>,                        // (D_x,), 公开 query
        pca_matrix: Vec<Vec<i64>>,              // (D_z,D_x), 公开 routing-space 映射 W
        mean: Vec<i64>,
        routing_query: Vec<i64>,
        model_commitment: u64,
        accepted_roots: Vec<[u64; 2]>,
        valids: Vec<Vec<u64>>,                  // (B,S), valid bit
        payloads: Vec<Vec<u64>>,                // (B,S), payload / pi
        raw_vectors: Vec<Vec<Vec<i64>>>,        // (B,S,D_x), 原始向量 x
        reduced_vector_hashes: Vec<Vec<u64>>,   // (B,S), H(z)
        projection_vectors: Vec<Vec<Vec<i64>>>, // (B,H,D_z), path 投影向量
        thresholds: Vec<Vec<i64>>,              // (B,H), path 阈值
        threshold_payloads: Vec<Vec<u64>>,      // threshold key payload, same shape as thresholds
        path_bits: Vec<Vec<u64>>,               // (B,H), hidden selected path
        route_siblings: Vec<Vec<u64>>,          // (B,H), routing tree siblings
        bucket_siblings: Vec<Vec<u64>>,         // (B,H), bucket table siblings
        pad_distance: u64,                      // (1,), invalid slot 距离
    ) -> PyResult<Py<PyDict>> {
        let statement = crate::pca::PcaQueryStatement {
            model: crate::pca::PcaModel { w: pca_matrix, mean }, model_commitment,
            query: query.clone(), pad_distance, roots: accepted_roots,
        };
        let metrics = self
            .inner
            .prove(
                query,
                routing_query,
                &statement,
                valids,
                payloads,
                raw_vectors,
                reduced_vector_hashes,
                projection_vectors,
                thresholds,
                threshold_payloads,
                path_bits,
                route_siblings,
                bucket_siblings,
                pad_distance,
            )
            .map_err(to_py_runtime_error)?;
        metrics_to_dict(py, metrics)
    }
}

#[pyfunction]
fn chunk_commitment(
    xs: Vec<Vec<i64>>,
    pis: Vec<u64>,
    snapshot_id: u64,
    chunk_id: u64,
    salt: Vec<u64>,
) -> PyResult<u64> {
    crate::proof1::proof::chunk_commitment(&xs, &pis, snapshot_id, chunk_id, &salt)
        .map_err(to_py_runtime_error)
}

#[pyfunction]
fn proof1_vector(
    py: Python<'_>,
    xs: Vec<Vec<i64>>, // (N_c,K), 被绑定向量
    pis: Vec<u64>,     // (N_c,), payload / pi
    alpha: u64,        // (1,), 挑战 alpha
    betas: Vec<u64>,   // (K,), 挑战 beta
    snapshot_id: u64,
    chunk_id: u64,
    salt: Vec<u64>,
    commitment: u64,
) -> PyResult<Py<PyDict>> {
    let metrics = proof1_vector_proof(
        xs,
        pis,
        alpha,
        betas,
        snapshot_id,
        chunk_id,
        salt,
        commitment,
    )
    .map_err(to_py_runtime_error)?;
    metrics_to_dict(py, metrics)
}

#[pyfunction]
fn proof1_pca(
    py: Python<'_>,
    xs: Vec<Vec<i64>>, // (N_c,D_x), 原始向量 x
    pis: Vec<u64>,     // (N_c,), payload / pi
    w: Vec<Vec<i64>>,  // (D_z,D_x), 公开降维矩阵 W
    alpha: u64,        // (1,), 挑战 alpha
    betas: Vec<u64>,   // (D_x+D_z,), 挑战 beta
) -> PyResult<Py<PyDict>> {
    let metrics = proof1_pca_proof(xs, pis, w, alpha, betas).map_err(to_py_runtime_error)?;
    metrics_to_dict(py, metrics)
}

#[pyfunction]
fn pca_model_commitment(w: Vec<Vec<i64>>, mean: Vec<i64>) -> PyResult<u64> {
    crate::pca::PcaModel { w, mean }.commitment().map_err(to_py_runtime_error)
}

#[pyfunction]
fn pca_project(w: Vec<Vec<i64>>, mean: Vec<i64>, x: Vec<i64>) -> PyResult<Vec<i64>> {
    crate::pca::PcaModel { w, mean }.project(&x).map_err(to_py_runtime_error)
}

#[pyfunction(signature = (xs, pis, w, mean, alpha, betas, snapshot_id, chunk_id,
    salt, commitment, model_commitment, *, folded=false))]
#[allow(clippy::too_many_arguments)]
fn proof1_pca_bound(py: Python<'_>, xs: Vec<Vec<i64>>, pis: Vec<u64>,
    w: Vec<Vec<i64>>, mean: Vec<i64>, alpha: u64, betas: Vec<u64>,
    snapshot_id: u64, chunk_id: u64, salt: Vec<u64>, commitment: u64, model_commitment: u64, folded: bool,
) -> PyResult<Py<PyDict>> {
    let statement = crate::proof1::proof::PcaChunkStatement {
        snapshot_id, chunk_id, records: xs.len(), raw_dim: mean.len(), reduced_dim: w.len(),
        commitment, model_commitment, alpha, betas,
    };
    let prove = if folded { crate::proof1::proof::proof1_pca_folded_proof }
        else { crate::proof1::proof::proof1_pca_bound_proof };
    let metrics = prove(xs, pis, crate::pca::PcaModel { w, mean }, salt, statement)
        .map_err(to_py_runtime_error)?;
    metrics_to_dict(py, metrics)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn proof2_hash_raw(
    py: Python<'_>,
    valids: Vec<Vec<u64>>,                  // (B,S), valid bit
    payloads: Vec<Vec<u64>>,                // (B,S), payload / pi
    raw_vectors: Vec<Vec<Vec<i64>>>,        // (B,S,D), 原始向量 x
    projection_vectors: Vec<Vec<Vec<i64>>>, // (B,H,D), path 投影向量
    thresholds: Vec<Vec<i64>>,              // (B,H), path 阈值
    threshold_payloads: Vec<Vec<u64>>,      // threshold key payload, same shape as thresholds
    route_bits: Vec<Vec<u64>>,              // (B,H), 公开 bucket route bits
    dummy_payload: u64,                     // (1,), dummy payload
    alpha: u64,                             // (1,), 挑战 alpha
    betas: Vec<u64>,                        // (D,), 挑战 beta
) -> PyResult<Py<PyDict>> {
    let metrics = proof2_hash_raw_proof(
        valids,
        payloads,
        raw_vectors,
        projection_vectors,
        thresholds,
        threshold_payloads,
        route_bits,
        dummy_payload,
        alpha,
        betas,
    )
    .map_err(to_py_runtime_error)?;
    metrics_to_dict(py, metrics)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn proof2_hash_pca(
    py: Python<'_>,
    valids: Vec<Vec<u64>>,                  // (B,S), valid bit
    payloads: Vec<Vec<u64>>,                // (B,S), payload / pi
    raw_vectors: Vec<Vec<Vec<i64>>>,        // (B,S,D_x), 原始向量 x
    reduced_vectors: Vec<Vec<Vec<i64>>>,    // (B,S,D_z), materialized routing 向量 z
    bind_reduced_vectors: bool,             // (host bool), 是否把 z 纳入 bucket_hash
    projection_vectors: Vec<Vec<Vec<i64>>>, // (B,H,D_z), path 投影向量
    thresholds: Vec<Vec<i64>>,              // (B,H), path 阈值
    threshold_payloads: Vec<Vec<u64>>,      // threshold key payload, same shape as thresholds
    route_bits: Vec<Vec<u64>>,              // (B,H), 公开 bucket route bits
    dummy_payload: u64,                     // (1,), dummy payload
    alpha: u64,                             // (1,), 挑战 alpha
    betas: Vec<u64>,                        // (D_x+D_z,), 挑战 beta
) -> PyResult<Py<PyDict>> {
    let metrics = proof2_hash_pca_proof(
        valids,
        payloads,
        raw_vectors,
        reduced_vectors,
        bind_reduced_vectors,
        projection_vectors,
        thresholds,
        threshold_payloads,
        route_bits,
        dummy_payload,
        alpha,
        betas,
    )
    .map_err(to_py_runtime_error)?;
    metrics_to_dict(py, metrics)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn proof2_hybrid_raw(
    py: Python<'_>,
    valids: Vec<Vec<u64>>,                  // (B,S), valid bit
    payloads: Vec<Vec<u64>>,                // (B,S), payload / pi
    raw_vectors: Vec<Vec<Vec<i64>>>,        // (B,S,D), 原始向量 x
    projection_vectors: Vec<Vec<Vec<i64>>>, // (B,H,D), path 投影向量
    thresholds: Vec<Vec<i64>>,              // (B,H), path 阈值
    threshold_payloads: Vec<Vec<u64>>,      // threshold key payload, same shape as thresholds
    route_bits: Vec<Vec<u64>>,              // (B,H), 公开 bucket route bits
    dummy_payload: u64,                     // (1,), dummy payload
    alpha: u64,                             // (1,), 挑战 alpha
    betas: Vec<u64>,                        // (D,), 挑战 beta
) -> PyResult<Py<PyDict>> {
    let metrics = proof2_hybrid_raw_proof(
        valids,
        payloads,
        raw_vectors,
        projection_vectors,
        thresholds,
        threshold_payloads,
        route_bits,
        dummy_payload,
        alpha,
        betas,
    )
    .map_err(to_py_runtime_error)?;
    metrics_to_dict(py, metrics)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn proof2_hybrid_pca(
    py: Python<'_>,
    valids: Vec<Vec<u64>>,                  // (B,S), valid bit
    payloads: Vec<Vec<u64>>,                // (B,S), payload / pi
    raw_vectors: Vec<Vec<Vec<i64>>>,        // (B,S,D_x), 原始向量 x
    reduced_vectors: Vec<Vec<Vec<i64>>>,    // (B,S,D_z), materialized routing 向量 z
    projection_vectors: Vec<Vec<Vec<i64>>>, // (B,H,D_z), path 投影向量
    thresholds: Vec<Vec<i64>>,              // (B,H), path 阈值
    threshold_payloads: Vec<Vec<u64>>,      // threshold key payload, same shape as thresholds
    route_bits: Vec<Vec<u64>>,              // (B,H), 公开 bucket route bits
    dummy_payload: u64,                     // (1,), dummy payload
    alpha: u64,                             // (1,), 挑战 alpha
    betas: Vec<u64>,                        // (D_x+D_z,), 挑战 beta
) -> PyResult<Py<PyDict>> {
    let metrics = proof2_hybrid_pca_proof(
        valids,
        payloads,
        raw_vectors,
        reduced_vectors,
        projection_vectors,
        thresholds,
        threshold_payloads,
        route_bits,
        dummy_payload,
        alpha,
        betas,
    )
    .map_err(to_py_runtime_error)?;
    metrics_to_dict(py, metrics)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn proof3_hash_raw(
    py: Python<'_>,
    query: Vec<i64>,                        // (D,), 公开 query
    valids: Vec<Vec<u64>>,                  // (B,S), valid bit
    payloads: Vec<Vec<u64>>,                // (B,S), payload / pi
    raw_vectors: Vec<Vec<Vec<i64>>>,        // (B,S,D), 原始向量 x
    projection_vectors: Vec<Vec<Vec<i64>>>, // (B,H,D), path 投影向量
    thresholds: Vec<Vec<i64>>,              // (B,H), path 阈值
    threshold_payloads: Vec<Vec<u64>>,      // threshold key payload, same shape as thresholds
    path_bits: Vec<Vec<u64>>,               // (B,H), hidden selected path
    route_siblings: Vec<Vec<u64>>,          // (B,H), routing tree siblings
    bucket_siblings: Vec<Vec<u64>>,         // (B,H), bucket table siblings
    pad_distance: u64,                      // (1,), invalid slot 距离
) -> PyResult<Py<PyDict>> {
    let metrics = proof3_hash_raw_proof(
        query,
        valids,
        payloads,
        raw_vectors,
        projection_vectors,
        thresholds,
        threshold_payloads,
        path_bits,
        route_siblings,
        bucket_siblings,
        pad_distance,
    )
    .map_err(to_py_runtime_error)?;
    metrics_to_dict(py, metrics)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn proof3_hash_pca(
    py: Python<'_>,
    query: Vec<i64>,                        // (D_x,), 公开 query
    pca_matrix: Vec<Vec<i64>>,              // (D_z,D_x), 公开 routing-space 映射 W
    valids: Vec<Vec<u64>>,                  // (B,S), valid bit
    payloads: Vec<Vec<u64>>,                // (B,S), payload / pi
    raw_vectors: Vec<Vec<Vec<i64>>>,        // (B,S,D_x), 原始向量 x
    reduced_vector_hashes: Vec<Vec<u64>>,   // (B,S), H(z)，仅 bind_reduced_vectors=true 时使用
    bind_reduced_vectors: bool,             // (host bool), bucket hash 是否包含 H(z)
    projection_vectors: Vec<Vec<Vec<i64>>>, // (B,H,D_z), path 投影向量
    thresholds: Vec<Vec<i64>>,              // (B,H), path 阈值
    threshold_payloads: Vec<Vec<u64>>,      // threshold key payload, same shape as thresholds
    path_bits: Vec<Vec<u64>>,               // (B,H), hidden selected path
    route_siblings: Vec<Vec<u64>>,          // (B,H), routing tree siblings
    bucket_siblings: Vec<Vec<u64>>,         // (B,H), bucket table siblings
    pad_distance: u64,                      // (1,), invalid slot 距离
) -> PyResult<Py<PyDict>> {
    let metrics = proof3_hash_pca_proof(
        query,
        pca_matrix,
        valids,
        payloads,
        raw_vectors,
        reduced_vector_hashes,
        bind_reduced_vectors,
        projection_vectors,
        thresholds,
        threshold_payloads,
        path_bits,
        route_siblings,
        bucket_siblings,
        pad_distance,
    )
    .map_err(to_py_runtime_error)?;
    metrics_to_dict(py, metrics)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn proof3_hybrid_raw(
    py: Python<'_>,
    query: Vec<i64>,                        // (D,), 公开 query
    valids: Vec<Vec<u64>>,                  // (B,S), valid bit
    payloads: Vec<Vec<u64>>,                // (B,S), payload / pi
    raw_vectors: Vec<Vec<Vec<i64>>>,        // (B,S,D), 原始向量 x
    projection_vectors: Vec<Vec<Vec<i64>>>, // (B,H,D), path 投影向量
    thresholds: Vec<Vec<i64>>,              // (B,H), path 阈值
    threshold_payloads: Vec<Vec<u64>>,      // threshold key payload, same shape as thresholds
    path_bits: Vec<Vec<u64>>,               // (B,H), 公开 selected path
    pad_distance: u64,                      // (1,), invalid slot 距离
) -> PyResult<Py<PyDict>> {
    let metrics = proof3_hybrid_raw_proof(
        query,
        valids,
        payloads,
        raw_vectors,
        projection_vectors,
        thresholds,
        threshold_payloads,
        path_bits,
        pad_distance,
    )
    .map_err(to_py_runtime_error)?;
    metrics_to_dict(py, metrics)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn proof3_hybrid_pca(
    py: Python<'_>,
    query: Vec<i64>,                        // (D_x,), 公开 query
    pca_matrix: Vec<Vec<i64>>,              // (D_z,D_x), 公开 routing-space 映射 W
    valids: Vec<Vec<u64>>,                  // (B,S), valid bit
    payloads: Vec<Vec<u64>>,                // (B,S), payload / pi
    raw_vectors: Vec<Vec<Vec<i64>>>,        // (B,S,D_x), 原始向量 x
    projection_vectors: Vec<Vec<Vec<i64>>>, // (B,H,D_z), path 投影向量
    thresholds: Vec<Vec<i64>>,              // (B,H), path 阈值
    threshold_payloads: Vec<Vec<u64>>,      // threshold key payload, same shape as thresholds
    path_bits: Vec<Vec<u64>>,               // (B,H), 公开 selected path
    pad_distance: u64,                      // (1,), invalid slot 距离
) -> PyResult<Py<PyDict>> {
    let metrics = proof3_hybrid_pca_proof(
        query,
        pca_matrix,
        valids,
        payloads,
        raw_vectors,
        projection_vectors,
        thresholds,
        threshold_payloads,
        path_bits,
        pad_distance,
    )
    .map_err(to_py_runtime_error)?;
    metrics_to_dict(py, metrics)
}

#[pyfunction]
fn proof4_merge(
    py: Python<'_>,
    table_result_hashes: Vec<u64>, // (L,), 公开 G_t
    item_hashes: Vec<Vec<u64>>,    // (L,S), candidate item hashes
    output_payloads: Vec<u64>,     // (M,), 公开输出 payload
    output_distances: Vec<u64>,    // (M,), 隐藏输出 distance
    context: u64,                  // (1,), accepted query/snapshot context
    dummy_payload: u64,
    pad_distance: u64,
) -> PyResult<Py<PyDict>> {
    let metrics = proof4_merge_proof(
        table_result_hashes,
        item_hashes,
        output_payloads,
        output_distances,
        context,
        dummy_payload,
        pad_distance,
    )
    .map_err(to_py_runtime_error)?;
    metrics_to_dict(py, metrics)
}

#[pyfunction]
fn hash_scalar(inputs: Vec<u64>) -> PyResult<u64> {
    let fields = inputs
        .iter()
        .map(|value| F::from_canonical_u64(*value))
        .collect::<Vec<_>>();
    Ok(PoseidonHash::hash_no_pad(&fields).elements[0].to_canonical_u64())
}

#[pyfunction]
fn zero_knowledge_enabled() -> bool {
    crate::prelude::make_builder().config.zero_knowledge
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(zero_knowledge_enabled, m)?)?;
    m.add_class::<PyProof2HashRawContext>()?;
    m.add_class::<PyProof2HashPcaContext>()?;
    m.add_class::<PyProof3HashRawContext>()?;
    m.add_class::<PyProof3HashPcaContext>()?;
    m.add_function(wrap_pyfunction!(hash_scalar, m)?)?;
    m.add_function(wrap_pyfunction!(proof1_vector, m)?)?;
    m.add_function(wrap_pyfunction!(chunk_commitment, m)?)?;
    m.add_function(wrap_pyfunction!(proof1_pca, m)?)?;
    m.add_function(wrap_pyfunction!(proof1_pca_bound, m)?)?;
    m.add_function(wrap_pyfunction!(pca_model_commitment, m)?)?;
    m.add_function(wrap_pyfunction!(pca_project, m)?)?;
    m.add_function(wrap_pyfunction!(proof2_hash_raw, m)?)?;
    m.add_function(wrap_pyfunction!(proof2_hash_pca, m)?)?;
    m.add_function(wrap_pyfunction!(proof2_hybrid_raw, m)?)?;
    m.add_function(wrap_pyfunction!(proof2_hybrid_pca, m)?)?;
    m.add_function(wrap_pyfunction!(proof3_hash_raw, m)?)?;
    m.add_function(wrap_pyfunction!(proof3_hash_pca, m)?)?;
    m.add_function(wrap_pyfunction!(proof3_hybrid_raw, m)?)?;
    m.add_function(wrap_pyfunction!(proof3_hybrid_pca, m)?)?;
    m.add_function(wrap_pyfunction!(proof4_merge, m)?)?;
    Ok(())
}

fn metrics_to_dict(py: Python<'_>, metrics: ProofMetrics) -> PyResult<Py<PyDict>> {
    let dict = PyDict::new_bound(py);
    dict.set_item("backend", metrics.backend)?;
    dict.set_item("proof", metrics.proof)?;
    dict.set_item("records", metrics.records)?;
    dict.set_item("batch_size", metrics.batch_size)?;
    dict.set_item("slots", metrics.slots)?;
    dict.set_item("dim", metrics.dim)?;
    dict.set_item("raw_dim", metrics.raw_dim)?;
    dict.set_item("reduced_dim", metrics.reduced_dim)?;
    dict.set_item("depth", metrics.depth)?;
    dict.set_item("bind_reduced_vectors", metrics.bind_reduced_vectors)?;
    dict.set_item("synthesis_ms", metrics.synthesis_ms)?;
    dict.set_item("build_ms", metrics.build_ms)?;
    dict.set_item("prove_ms", metrics.prove_ms)?;
    dict.set_item("compress_ms", metrics.compress_ms)?;
    dict.set_item("verify_ms", metrics.verify_ms)?;
    dict.set_item("proof_bytes", metrics.proof_bytes)?;
    dict.set_item("verified", metrics.verified)?;
    dict.set_item("public_inputs", metrics.public_inputs)?;
    dict.set_item("logical_gates", metrics.logical_gates)?;
    dict.set_item("degree_bits", metrics.degree_bits)?;
    dict.set_item("rss_kb", metrics.rss_kb)?;
    dict.set_item("peak_rss_kb", metrics.peak_rss_kb)?;
    Ok(dict.unbind())
}

fn setup_metrics_to_dict(py: Python<'_>, metrics: Proof2SetupMetrics) -> PyResult<Py<PyDict>> {
    let dict = PyDict::new_bound(py);
    dict.set_item("backend", metrics.backend)?;
    dict.set_item("proof", metrics.proof)?;
    dict.set_item("records", metrics.records)?;
    dict.set_item("batch_size", metrics.batch_size)?;
    dict.set_item("slots", metrics.slots)?;
    dict.set_item("dim", metrics.dim)?;
    dict.set_item("raw_dim", metrics.raw_dim)?;
    dict.set_item("reduced_dim", metrics.reduced_dim)?;
    dict.set_item("depth", metrics.depth)?;
    dict.set_item("bind_reduced_vectors", metrics.bind_reduced_vectors)?;
    dict.set_item("synthesis_ms", metrics.synthesis_ms)?;
    dict.set_item("build_ms", metrics.build_ms)?;
    dict.set_item("public_inputs", metrics.public_inputs)?;
    dict.set_item("logical_gates", metrics.logical_gates)?;
    dict.set_item("degree_bits", metrics.degree_bits)?;
    dict.set_item("rss_kb", metrics.rss_kb)?;
    dict.set_item("peak_rss_kb", metrics.peak_rss_kb)?;
    Ok(dict.unbind())
}

fn proof3_setup_metrics_to_dict(
    py: Python<'_>,
    metrics: Proof3SetupMetrics,
) -> PyResult<Py<PyDict>> {
    let dict = PyDict::new_bound(py);
    dict.set_item("backend", metrics.backend)?;
    dict.set_item("proof", metrics.proof)?;
    dict.set_item("records", metrics.records)?;
    dict.set_item("batch_size", metrics.batch_size)?;
    dict.set_item("slots", metrics.slots)?;
    dict.set_item("dim", metrics.dim)?;
    dict.set_item("raw_dim", metrics.raw_dim)?;
    dict.set_item("reduced_dim", metrics.reduced_dim)?;
    dict.set_item("depth", metrics.depth)?;
    dict.set_item("bind_reduced_vectors", metrics.bind_reduced_vectors)?;
    dict.set_item("synthesis_ms", metrics.synthesis_ms)?;
    dict.set_item("build_ms", metrics.build_ms)?;
    dict.set_item("public_inputs", metrics.public_inputs)?;
    dict.set_item("logical_gates", metrics.logical_gates)?;
    dict.set_item("degree_bits", metrics.degree_bits)?;
    dict.set_item("rss_kb", metrics.rss_kb)?;
    dict.set_item("peak_rss_kb", metrics.peak_rss_kb)?;
    Ok(dict.unbind())
}

fn to_py_runtime_error(err: anyhow::Error) -> PyErr {
    PyRuntimeError::new_err(err.to_string())
}
