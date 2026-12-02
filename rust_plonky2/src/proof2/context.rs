use super::gadgets::{proof2_hash_pca_gadget, proof2_hash_raw_gadget};
use crate::prelude::*;
use crate::utils::metrics::{current_rss_kb, peak_rss_kb, time, time_value, ProofMetrics};
use plonky2::plonk::circuit_data::CircuitData;

// 本文件实现 Proof 2 hash 版本的常驻证明上下文。
//
// 与 proof.rs 中的单次 benchmark 接口不同，这里把证明生命周期拆成两段:
// 1. setup 阶段: 根据固定 shape 创建 Target、写入约束、build CircuitData。
// 2. prove 阶段: 对每个 bucket batch 重新填 PartialWitness，并复用同一个 CircuitData。
//
// 这样更贴近论文中的 worker/service 模型:
// - Python 侧负责准备真实或合成的 witness 输入。
// - Rust proof context 只消费证明数据，不负责数据生成。
// - 每个常驻 worker 进程初始化一个 context，随后可连续处理多个 proof task。
//
// 指标口径:
// - setup_metrics() 返回 context 构造时保存的 setup 开销和 setup 后 RSS 快照。
// - prove(...) 返回单次证明开销；其中 build_ms 恒为 0，表示没有重新 build 电路。
// - prove(...) 返回的 peak_rss_kb 是当前进程截至本次调用后的 HWM，不是可重置的单次峰值。
//   对常驻 worker 来说，这正好表示服务运行到当前任务时的资源上界。
//
// shape 约定:
// - 本文件不做生产级 shape 校验；调用方必须保证输入 shape 与 context shape 完全一致。
// - shape 不一致时，Plonky2 可能因 witness 缺失报错；这是学术原型里刻意保留的简洁边界。

// Proof 2 hash/raw 的 setup-once context。
//
// shape参数列表:
// B: 当前 proof 同时证明的 bucket 数量。
// S: 每个 bucket 的固定 slot 数。
// D: 原始向量维度，同时也是 routing 维度。
// H: bucket route 深度。
//
// 这个 context 在构造时只做一次:
// - 创建固定 shape 的 Target。
// - 写入 Proof 2 hash/raw 约束。
// - build Plonky2 CircuitData。
//
// 后续每次 prove 只重新填 PartialWitness，不重新 synthesis/build 电路。
pub struct Proof2HashRawContext {
    circuit: CircuitData<F, C, D>, // 固定 shape 的 Plonky2 CircuitData，后续 proof 复用
    targets: Proof2HashRawTargets, // 固定 shape 的 witness/public input Target 句柄
    batch_size: usize,             // (1,), B
    slots: usize,                  // (1,), S
    dim: usize,                    // (1,), D
    depth: usize,                  // (1,), H
    synthesis_ms: f64,             // (1,), setup 阶段 target 分配和约束写入时间
    build_ms: f64,                 // (1,), setup 阶段 builder.build::<C>() 时间
    public_inputs: usize,          // (1,), public input 个数
    logical_gates: usize,          // (1,), Plonky2 逻辑 gate 数
    degree_bits: usize,            // (1,), padded circuit size 的 log2
    setup_rss_kb: u64,             // (1,), setup 完成后的当前 RSS
    setup_peak_rss_kb: u64,        // (1,), setup 完成时进程 HWM
}

// Proof 2 hash/PCA 的 setup-once context。
//
// shape参数列表:
// B: 当前 proof 同时证明的 bucket 数量。
// S: 每个 bucket 的固定 slot 数。
// D_x: 原始向量维度。
// D_z: routing-space / 降维向量维度。
// H: bucket route 深度。
//
// bind_reduced_vectors 是电路结构参数:
// - false: bucket_hash 只绑定 (valid,pi,x)，z 由外部 commitment/PC 边界处理。
// - true: bucket_hash 绑定 (valid,pi,x,z)，作为本文 hash 主线采用的自包含版本。
pub struct Proof2HashPcaContext {
    circuit: CircuitData<F, C, D>, // 固定 shape 的 Plonky2 CircuitData，后续 proof 复用
    targets: Proof2HashPcaTargets, // 固定 shape 的 witness/public input Target 句柄
    batch_size: usize,             // (1,), B
    slots: usize,                  // (1,), S
    raw_dim: usize,                // (1,), D_x
    reduced_dim: usize,            // (1,), D_z
    depth: usize,                  // (1,), H
    bind_reduced_vectors: bool,    // (host bool), bucket_hash 是否绑定 z
    synthesis_ms: f64,             // (1,), setup 阶段 target 分配和约束写入时间
    build_ms: f64,                 // (1,), setup 阶段 builder.build::<C>() 时间
    public_inputs: usize,          // (1,), public input 个数
    logical_gates: usize,          // (1,), Plonky2 逻辑 gate 数
    degree_bits: usize,            // (1,), padded circuit size 的 log2
    setup_rss_kb: u64,             // (1,), setup 完成后的当前 RSS
    setup_peak_rss_kb: u64,        // (1,), setup 完成时进程 HWM
}

struct Proof2HashRawTargets {
    valids: Vec<Vec<Target>>,                  // (B,S), valid bit
    payloads: Vec<Vec<Target>>,                // (B,S), payload / pi
    raw_vectors: Vec<Vec<Vec<Target>>>,        // (B,S,D), 原始向量 x
    projection_vectors: Vec<Vec<Vec<Target>>>, // (B,H,D), path 投影向量
    thresholds: Vec<Vec<Target>>,              // (B,H), path 阈值
    threshold_payloads: Vec<Vec<Target>>,      // threshold key payload, same shape as thresholds
    route_bits: Vec<Vec<Target>>,              // (B,H), 公开 bucket route bits
    dummy_payload: Target,                     // (1,), 公开 dummy payload
    alpha: Target,                             // (1,), 公开挑战 alpha
    betas: Vec<Target>,                        // (D,), 公开挑战 beta
}

struct Proof2HashPcaTargets {
    valids: Vec<Vec<Target>>,                  // (B,S), valid bit
    payloads: Vec<Vec<Target>>,                // (B,S), payload / pi
    raw_vectors: Vec<Vec<Vec<Target>>>,        // (B,S,D_x), 原始向量 x
    reduced_vectors: Vec<Vec<Vec<Target>>>,    // (B,S,D_z), materialized routing 向量 z
    projection_vectors: Vec<Vec<Vec<Target>>>, // (B,H,D_z), path 投影向量
    thresholds: Vec<Vec<Target>>,              // (B,H), path 阈值
    threshold_payloads: Vec<Vec<Target>>,      // threshold key payload, same shape as thresholds
    route_bits: Vec<Vec<Target>>,              // (B,H), 公开 bucket route bits
    dummy_payload: Target,                     // (1,), 公开 dummy payload
    alpha: Target,                             // (1,), 公开挑战 alpha
    betas: Vec<Target>,                        // (D_x+D_z,), 公开挑战 beta
}

#[derive(Clone, Copy)]
pub struct Proof2SetupMetrics {
    pub backend: &'static str,              // "plonky2"
    pub proof: &'static str,                // setup 对应的 proof/context 名称
    pub records: usize,                     // (1,), B*S
    pub batch_size: usize,                  // (1,), B
    pub slots: usize,                       // (1,), S
    pub dim: usize,                         // (1,), D 或 D_x+D_z
    pub raw_dim: Option<usize>,             // (1,), D_x，仅 PCA 版本有值
    pub reduced_dim: Option<usize>,         // (1,), D_z，仅 PCA 版本有值
    pub depth: usize,                       // (1,), H
    pub bind_reduced_vectors: Option<bool>, // (host bool), 仅 PCA hash 版本有值
    pub synthesis_ms: f64,                  // (1,), setup synthesis 时间
    pub build_ms: f64,                      // (1,), setup build 时间
    pub public_inputs: usize,               // (1,), public input 个数
    pub logical_gates: usize,               // (1,), Plonky2 逻辑 gate 数
    pub degree_bits: usize,                 // (1,), padded circuit size 的 log2
    pub rss_kb: u64,                        // (1,), setup 完成后的当前 RSS
    pub peak_rss_kb: u64,                   // (1,), setup 完成时进程 HWM
}

impl Proof2HashRawContext {
    // 初始化一个 hash/raw 常驻 context。
    //
    // 这一步只依赖 shape 参数，不依赖具体 bucket 数据。
    // 因此同一个 context 可以服务任意多组相同 shape 的 witness。
    pub fn new(batch_size: usize, slots: usize, dim: usize, depth: usize) -> Result<Self> {
        let mut builder = make_builder();

        let (targets, synthesis_ms) = time_value(|| {
            let targets = Proof2HashRawTargets::new(&mut builder, batch_size, slots, dim, depth);
            proof2_hash_raw_gadget(
                &mut builder,
                &targets.valids,
                &targets.payloads,
                &targets.raw_vectors,
                &targets.projection_vectors,
                &targets.thresholds,
                &targets.threshold_payloads,
                &targets.route_bits,
                targets.dummy_payload,
                targets.alpha,
                &targets.betas,
            );
            targets
        });

        // (1,), Plonky2 逻辑 gate 数
        let logical_gates = builder.num_gates();
        let (circuit, build_ms) = time_value(|| builder.build::<C>());
        // (1,), public input 个数
        let public_inputs = circuit.common.num_public_inputs;
        // (1,), padded circuit size 的 log2
        let degree_bits = circuit.common.degree_bits();
        // builder.build::<C>() 会 consume builder；这里读到的是 CircuitData 建好后的进程状态。
        let setup_rss_kb = current_rss_kb(); // (1,), setup 结束时当前 RSS
        let setup_peak_rss_kb = peak_rss_kb(); // (1,), setup 结束时进程峰值 RSS

        Ok(Self {
            circuit,
            targets,
            batch_size,
            slots,
            dim,
            depth,
            synthesis_ms,
            build_ms,
            public_inputs,
            logical_gates,
            degree_bits,
            setup_rss_kb,
            setup_peak_rss_kb,
        })
    }

    // 使用已 build 的 CircuitData 证明一组新的 bucket witness。
    //
    // 输入shape:
    // valids: (B,S)
    // payloads: (B,S)
    // raw_vectors: (B,S,D)
    // projection_vectors: (B,H,D)
    // thresholds: (B,H)
    // route_bits: (B,H)
    // dummy_payload: (1,)
    // alpha: (1,)
    // betas: (D,)
    #[allow(clippy::too_many_arguments)]
    pub fn prove(
        &self,
        valids: Vec<Vec<u64>>,
        payloads: Vec<Vec<u64>>,
        raw_vectors: Vec<Vec<Vec<i64>>>,
        projection_vectors: Vec<Vec<Vec<i64>>>,
        thresholds: Vec<Vec<i64>>,
        threshold_payloads: Vec<Vec<u64>>, // threshold key payload, same shape as thresholds
        route_bits: Vec<Vec<u64>>,
        dummy_payload: u64,
        alpha: u64,
        betas: Vec<u64>,
    ) -> Result<ProofMetrics> {
        let (witness, synthesis_ms) = time(|| {
            self.targets.fill_witness(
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
        })?;
        self.prove_witness("proof2_hash_raw_context", witness, synthesis_ms)
    }

    // 返回 context 初始化时保存的 setup 指标。
    //
    // 注意这里不重新读取 synthesis/build 时间；这两个值只在构造 context 时产生一次。
    pub fn setup_metrics(&self) -> Proof2SetupMetrics {
        Proof2SetupMetrics {
            backend: "plonky2",
            proof: "proof2_hash_raw_context_setup",
            records: self.batch_size * self.slots,
            batch_size: self.batch_size,
            slots: self.slots,
            dim: self.dim,
            raw_dim: None,
            reduced_dim: None,
            depth: self.depth,
            bind_reduced_vectors: None,
            synthesis_ms: self.synthesis_ms,
            build_ms: self.build_ms,
            public_inputs: self.public_inputs,
            logical_gates: self.logical_gates,
            degree_bits: self.degree_bits,
            rss_kb: self.setup_rss_kb,
            peak_rss_kb: self.setup_peak_rss_kb,
        }
    }

    fn prove_witness(
        &self,
        proof: &'static str,
        witness: PartialWitness<F>,
        synthesis_ms: f64,
    ) -> Result<ProofMetrics> {
        // 这里复用 self.circuit，因此不会重新 build CircuitData。
        // proof.rs 中的单次接口会把 build_ms 计入每次调用；本 context 接口把它移到 setup_metrics()。
        let (proof_value, prove_ms) = time(|| self.circuit.prove(witness))?;
        let ((compressed, proof_bytes), compress_ms) = time(|| {
            let compressed = self.circuit.compress(proof_value)?;
            let proof_bytes = compressed.to_bytes().len();
            Ok::<_, anyhow::Error>((compressed, proof_bytes))
        })?;
        let (_, verify_ms) = time(|| self.circuit.verify_compressed(compressed))?;

        Ok(ProofMetrics {
            backend: "plonky2",
            proof,
            records: self.batch_size * self.slots,
            batch_size: Some(self.batch_size),
            slots: Some(self.slots),
            dim: self.dim,
            raw_dim: None,
            reduced_dim: None,
            depth: Some(self.depth),
            bind_reduced_vectors: None,
            synthesis_ms,  // context 路径中表示填充本次 PartialWitness 的时间
            build_ms: 0.0, // CircuitData 已在 context 构造时 build，这里不重复计入
            prove_ms,
            compress_ms,
            verify_ms,
            proof_bytes,
            verified: true,
            public_inputs: self.public_inputs,
            logical_gates: self.logical_gates,
            degree_bits: self.degree_bits,
            rss_kb: current_rss_kb(),
            peak_rss_kb: peak_rss_kb(),
        })
    }
}

impl Proof2HashPcaContext {
    // 初始化一个 hash/PCA 常驻 context。
    //
    // 这一步只依赖 shape 参数和 bind_reduced_vectors 这个电路结构参数。
    // 具体的 (x,z,path parameters,challenge) 都在 prove 阶段作为 witness/public input 填入。
    pub fn new(
        batch_size: usize,
        slots: usize,
        raw_dim: usize,
        reduced_dim: usize,
        depth: usize,
        bind_reduced_vectors: bool,
    ) -> Result<Self> {
        anyhow::ensure!(bind_reduced_vectors, "PCA certificate requires binding H(z)");
        let mut builder = make_builder();

        let (targets, synthesis_ms) = time_value(|| {
            let targets = Proof2HashPcaTargets::new(
                &mut builder,
                batch_size,
                slots,
                raw_dim,
                reduced_dim,
                depth,
            );
            proof2_hash_pca_gadget(
                &mut builder,
                &targets.valids,
                &targets.payloads,
                &targets.raw_vectors,
                &targets.reduced_vectors,
                &targets.projection_vectors,
                &targets.thresholds,
                &targets.threshold_payloads,
                &targets.route_bits,
                targets.dummy_payload,
                targets.alpha,
                &targets.betas,
                bind_reduced_vectors,
            );
            targets
        });

        // (1,), Plonky2 逻辑 gate 数
        let logical_gates = builder.num_gates();
        let (circuit, build_ms) = time_value(|| builder.build::<C>());
        // (1,), public input 个数
        let public_inputs = circuit.common.num_public_inputs;
        // (1,), padded circuit size 的 log2
        let degree_bits = circuit.common.degree_bits();
        // builder.build::<C>() 会 consume builder；这里读到的是 CircuitData 建好后的进程状态。
        let setup_rss_kb = current_rss_kb(); // (1,), setup 结束时当前 RSS
        let setup_peak_rss_kb = peak_rss_kb(); // (1,), setup 结束时进程峰值 RSS

        Ok(Self {
            circuit,
            targets,
            batch_size,
            slots,
            raw_dim,
            reduced_dim,
            depth,
            bind_reduced_vectors,
            synthesis_ms,
            build_ms,
            public_inputs,
            logical_gates,
            degree_bits,
            setup_rss_kb,
            setup_peak_rss_kb,
        })
    }

    // 使用已 build 的 CircuitData 证明一组新的 PCA bucket witness。
    //
    // 输入shape:
    // valids: (B,S)
    // payloads: (B,S)
    // raw_vectors: (B,S,D_x)
    // reduced_vectors: (B,S,D_z)
    // projection_vectors: (B,H,D_z)
    // thresholds: (B,H)
    // route_bits: (B,H)
    // dummy_payload: (1,)
    // alpha: (1,)
    // betas: (D_x+D_z,)
    #[allow(clippy::too_many_arguments)]
    pub fn prove(
        &self,
        valids: Vec<Vec<u64>>,
        payloads: Vec<Vec<u64>>,
        raw_vectors: Vec<Vec<Vec<i64>>>,
        reduced_vectors: Vec<Vec<Vec<i64>>>,
        projection_vectors: Vec<Vec<Vec<i64>>>,
        thresholds: Vec<Vec<i64>>,
        threshold_payloads: Vec<Vec<u64>>, // threshold key payload, same shape as thresholds
        route_bits: Vec<Vec<u64>>,
        dummy_payload: u64,
        alpha: u64,
        betas: Vec<u64>,
    ) -> Result<ProofMetrics> {
        let (witness, synthesis_ms) = time(|| {
            self.targets.fill_witness(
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
        })?;
        self.prove_witness("proof2_hash_pca_context", witness, synthesis_ms)
    }

    // 返回 context 初始化时保存的 setup 指标。
    //
    // bind_reduced_vectors=true/false 会改变 bucket_hash 约束，因此属于 setup shape 的一部分。
    pub fn setup_metrics(&self) -> Proof2SetupMetrics {
        Proof2SetupMetrics {
            backend: "plonky2",
            proof: if self.bind_reduced_vectors {
                "proof2_hash_pca_bind_z_context_setup"
            } else {
                "proof2_hash_pca_raw_hash_context_setup"
            },
            records: self.batch_size * self.slots,
            batch_size: self.batch_size,
            slots: self.slots,
            dim: self.raw_dim + self.reduced_dim,
            raw_dim: Some(self.raw_dim),
            reduced_dim: Some(self.reduced_dim),
            depth: self.depth,
            bind_reduced_vectors: Some(self.bind_reduced_vectors),
            synthesis_ms: self.synthesis_ms,
            build_ms: self.build_ms,
            public_inputs: self.public_inputs,
            logical_gates: self.logical_gates,
            degree_bits: self.degree_bits,
            rss_kb: self.setup_rss_kb,
            peak_rss_kb: self.setup_peak_rss_kb,
        }
    }

    fn prove_witness(
        &self,
        proof: &'static str,
        witness: PartialWitness<F>,
        synthesis_ms: f64,
    ) -> Result<ProofMetrics> {
        // 这里复用 self.circuit，因此不会重新 build CircuitData。
        // proof.rs 中的单次接口会把 build_ms 计入每次调用；本 context 接口把它移到 setup_metrics()。
        let (proof_value, prove_ms) = time(|| self.circuit.prove(witness))?;
        let ((compressed, proof_bytes), compress_ms) = time(|| {
            let compressed = self.circuit.compress(proof_value)?;
            let proof_bytes = compressed.to_bytes().len();
            Ok::<_, anyhow::Error>((compressed, proof_bytes))
        })?;
        let (_, verify_ms) = time(|| self.circuit.verify_compressed(compressed))?;

        Ok(ProofMetrics {
            backend: "plonky2",
            proof,
            records: self.batch_size * self.slots,
            batch_size: Some(self.batch_size),
            slots: Some(self.slots),
            dim: self.raw_dim + self.reduced_dim,
            raw_dim: Some(self.raw_dim),
            reduced_dim: Some(self.reduced_dim),
            depth: Some(self.depth),
            bind_reduced_vectors: Some(self.bind_reduced_vectors),
            synthesis_ms,  // context 路径中表示填充本次 PartialWitness 的时间
            build_ms: 0.0, // CircuitData 已在 context 构造时 build，这里不重复计入
            prove_ms,
            compress_ms,
            verify_ms,
            proof_bytes,
            verified: true,
            public_inputs: self.public_inputs,
            logical_gates: self.logical_gates,
            degree_bits: self.degree_bits,
            rss_kb: current_rss_kb(),
            peak_rss_kb: peak_rss_kb(),
        })
    }
}

impl Proof2HashRawTargets {
    // 只分配固定 shape 的 Target，不写 witness value。
    //
    // 这些 Target 是 context 可复用的“电路插槽”；每次 prove 时再把一组具体数据写入 PartialWitness。
    fn new(
        builder: &mut CircuitBuilder<F, D>,
        batch_size: usize,
        slots: usize,
        dim: usize,
        depth: usize,
    ) -> Self {
        Self {
            valids: alloc_matrix(builder, batch_size, slots), // (B,S)
            payloads: alloc_matrix(builder, batch_size, slots), // (B,S)
            raw_vectors: alloc_tensor3(builder, batch_size, slots, dim), // (B,S,D)
            projection_vectors: alloc_tensor3(builder, batch_size, depth, dim), // (B,H,D)
            thresholds: alloc_matrix(builder, batch_size, depth), // (B,H)
            threshold_payloads: alloc_matrix(builder, batch_size, depth), // threshold key payload, same shape as thresholds
            route_bits: alloc_matrix(builder, batch_size, depth),         // (B,H)
            dummy_payload: builder.add_virtual_target(),                  // (1,)
            alpha: builder.add_virtual_target(),                          // (1,)
            betas: alloc_vec(builder, dim),                               // (D,)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn fill_witness(
        &self,
        valids: Vec<Vec<u64>>,                  // (B,S)
        payloads: Vec<Vec<u64>>,                // (B,S)
        raw_vectors: Vec<Vec<Vec<i64>>>,        // (B,S,D)
        projection_vectors: Vec<Vec<Vec<i64>>>, // (B,H,D)
        thresholds: Vec<Vec<i64>>,              // (B,H)
        threshold_payloads: Vec<Vec<u64>>,      // threshold key payload, same shape as thresholds
        route_bits: Vec<Vec<u64>>,              // (B,H)
        dummy_payload: u64,                     // (1,)
        alpha: u64,                             // (1,)
        betas: Vec<u64>,                        // (D,)
    ) -> Result<PartialWitness<F>> {
        // 每次 prove 创建新的 PartialWitness，避免不同 proof task 之间共享 witness 状态。
        let mut witness = PartialWitness::new();
        set_u64_matrix(&mut witness, &self.valids, &valids)?;
        set_u64_matrix(&mut witness, &self.payloads, &payloads)?;
        set_i64_tensor3(&mut witness, &self.raw_vectors, &raw_vectors)?;
        set_i64_tensor3(&mut witness, &self.projection_vectors, &projection_vectors)?;
        set_i64_matrix(&mut witness, &self.thresholds, &thresholds)?;
        set_u64_matrix(&mut witness, &self.threshold_payloads, &threshold_payloads)?;
        set_u64_matrix(&mut witness, &self.route_bits, &route_bits)?;
        set_u64_target(&mut witness, self.dummy_payload, dummy_payload)?;
        set_u64_target(&mut witness, self.alpha, alpha)?;
        set_u64_vec(&mut witness, &self.betas, &betas)?;
        Ok(witness)
    }
}

impl Proof2HashPcaTargets {
    // 只分配固定 shape 的 Target，不写 witness value。
    //
    // PCA 版本额外保留 reduced_vectors: (B,S,D_z)，用于 routing 和可选 bucket_hash 绑定。
    fn new(
        builder: &mut CircuitBuilder<F, D>,
        batch_size: usize,
        slots: usize,
        raw_dim: usize,
        reduced_dim: usize,
        depth: usize,
    ) -> Self {
        Self {
            valids: alloc_matrix(builder, batch_size, slots), // (B,S)
            payloads: alloc_matrix(builder, batch_size, slots), // (B,S)
            raw_vectors: alloc_tensor3(builder, batch_size, slots, raw_dim), // (B,S,D_x)
            reduced_vectors: alloc_tensor3(builder, batch_size, slots, reduced_dim), // (B,S,D_z)
            projection_vectors: alloc_tensor3(builder, batch_size, depth, reduced_dim), // (B,H,D_z)
            thresholds: alloc_matrix(builder, batch_size, depth), // (B,H)
            threshold_payloads: alloc_matrix(builder, batch_size, depth), // threshold key payload, same shape as thresholds
            route_bits: alloc_matrix(builder, batch_size, depth),         // (B,H)
            dummy_payload: builder.add_virtual_target(),                  // (1,)
            alpha: builder.add_virtual_target(),                          // (1,)
            betas: alloc_vec(builder, raw_dim + reduced_dim),             // (D_x+D_z,)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn fill_witness(
        &self,
        valids: Vec<Vec<u64>>,                  // (B,S)
        payloads: Vec<Vec<u64>>,                // (B,S)
        raw_vectors: Vec<Vec<Vec<i64>>>,        // (B,S,D_x)
        reduced_vectors: Vec<Vec<Vec<i64>>>,    // (B,S,D_z)
        projection_vectors: Vec<Vec<Vec<i64>>>, // (B,H,D_z)
        thresholds: Vec<Vec<i64>>,              // (B,H)
        threshold_payloads: Vec<Vec<u64>>,      // threshold key payload, same shape as thresholds
        route_bits: Vec<Vec<u64>>,              // (B,H)
        dummy_payload: u64,                     // (1,)
        alpha: u64,                             // (1,)
        betas: Vec<u64>,                        // (D_x+D_z,)
    ) -> Result<PartialWitness<F>> {
        // 每次 prove 创建新的 PartialWitness，避免不同 proof task 之间共享 witness 状态。
        let mut witness = PartialWitness::new();
        set_u64_matrix(&mut witness, &self.valids, &valids)?;
        set_u64_matrix(&mut witness, &self.payloads, &payloads)?;
        set_i64_tensor3(&mut witness, &self.raw_vectors, &raw_vectors)?;
        set_i64_tensor3(&mut witness, &self.reduced_vectors, &reduced_vectors)?;
        set_i64_tensor3(&mut witness, &self.projection_vectors, &projection_vectors)?;
        set_i64_matrix(&mut witness, &self.thresholds, &thresholds)?;
        set_u64_matrix(&mut witness, &self.threshold_payloads, &threshold_payloads)?;
        set_u64_matrix(&mut witness, &self.route_bits, &route_bits)?;
        set_u64_target(&mut witness, self.dummy_payload, dummy_payload)?;
        set_u64_target(&mut witness, self.alpha, alpha)?;
        set_u64_vec(&mut witness, &self.betas, &betas)?;
        Ok(witness)
    }
}

/* ==================== Target 分配与 witness 填充辅助 ==================== */

// 下列辅助函数刻意保持简单:
// - alloc_* 只创建 Target。
// - set_* 只把 Python/Rust 传入的数据写入 PartialWitness。
// - 不做 shape assert；调用方按 context shape 传入数据。

fn alloc_vec(builder: &mut CircuitBuilder<F, D>, len: usize) -> Vec<Target> {
    (0..len).map(|_| builder.add_virtual_target()).collect()
}

fn alloc_matrix(builder: &mut CircuitBuilder<F, D>, rows: usize, cols: usize) -> Vec<Vec<Target>> {
    (0..rows).map(|_| alloc_vec(builder, cols)).collect()
}

fn alloc_tensor3(
    builder: &mut CircuitBuilder<F, D>,
    outer: usize,
    rows: usize,
    cols: usize,
) -> Vec<Vec<Vec<Target>>> {
    (0..outer)
        .map(|_| alloc_matrix(builder, rows, cols))
        .collect()
}

fn set_u64_target(witness: &mut PartialWitness<F>, target: Target, value: u64) -> Result<()> {
    witness.set_target(target, F::from_canonical_u64(value))
}

fn set_i64_target(witness: &mut PartialWitness<F>, target: Target, value: i64) -> Result<()> {
    witness.set_target(target, signed_to_field(value))
}

fn set_u64_vec(
    witness: &mut PartialWitness<F>,
    targets: &[Target], // (N,)
    values: &[u64],     // (N,)
) -> Result<()> {
    for (target, value) in targets.iter().zip(values) {
        set_u64_target(witness, *target, *value)?;
    }
    Ok(())
}

fn set_i64_vec(
    witness: &mut PartialWitness<F>,
    targets: &[Target], // (N,)
    values: &[i64],     // (N,)
) -> Result<()> {
    for (target, value) in targets.iter().zip(values) {
        set_i64_target(witness, *target, *value)?;
    }
    Ok(())
}

fn set_u64_matrix(
    witness: &mut PartialWitness<F>,
    targets: &[Vec<Target>], // (R,C)
    values: &[Vec<u64>],     // (R,C)
) -> Result<()> {
    for (target_row, value_row) in targets.iter().zip(values) {
        set_u64_vec(witness, target_row, value_row)?;
    }
    Ok(())
}

fn set_i64_matrix(
    witness: &mut PartialWitness<F>,
    targets: &[Vec<Target>], // (R,C)
    values: &[Vec<i64>],     // (R,C)
) -> Result<()> {
    for (target_row, value_row) in targets.iter().zip(values) {
        set_i64_vec(witness, target_row, value_row)?;
    }
    Ok(())
}

fn set_i64_tensor3(
    witness: &mut PartialWitness<F>,
    targets: &[Vec<Vec<Target>>], // (B,R,C)
    values: &[Vec<Vec<i64>>],     // (B,R,C)
) -> Result<()> {
    for (target_matrix, value_matrix) in targets.iter().zip(values) {
        set_i64_matrix(witness, target_matrix, value_matrix)?;
    }
    Ok(())
}
