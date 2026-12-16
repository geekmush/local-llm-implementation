# Local LLM Architecture & Apple Silicon Sizing Guide: Qwen4-35B-A3B on 2026 Mac Mini & Mac Studio

This guide provides a comprehensive workload-first analysis for deploying **Qwen4-35B-A3B** on Apple Silicon, evaluating inference mechanics across unified memory architectures, speculative execution runtimes, and multi-user concurrency. By analyzing single-node constraints and homogeneous Thunderbolt 5 RDMA clusters, it maps memory bandwidth, context scaling, and capital costs to concrete hardware recommendations.

## Table of Contents

[1. Understanding Qwen4-35B-A3B: Dense Models vs. Mixture-of-Experts (MoE)](#understanding-qwen4-35b-a3b-dense-models-vs.-mixture-of-experts-moe)  
[2. Quantization Precision Explained: FP16 Full Precision vs. 4-Bit, 3-Bit, 2-Bit & 1-Bit](#quantization-precision-explained-fp16-full-precision-vs.-4-bit-3-bit-2-bit-1-bit)  
[3. Single-Node Prefill & Time-to-First-Token (TTFT) Analysis](#single-node-prefill-time-to-first-token-ttft-analysis)  
[4. Single-Node Generation (Decode) Throughput: Qwen4-35B-A3B (MLX & Splash + DFlash2)](#single-node-generation-decode-throughput-qwen4-35b-a3b-mlx-splash-dflash2)  
[5. Single-Node Multi-User Concurrency Scaling (1, 2, 3, and 4+ Concurrent Users)](#single-node-multi-user-concurrency-scaling-1-2-3-and-4-concurrent-users)  
[6. Homogeneous 2-Node Thunderbolt Clustering: Thunderbolt 4 vs. Thunderbolt 5 & Exo RDMA](#homogeneous-2-node-thunderbolt-clustering-thunderbolt-4-vs.-thunderbolt-5-exo-rdma)  
[7. Multi-User Concurrent Scaling on a 2-Node Cluster](#multi-user-concurrent-scaling-on-a-2-node-cluster)  
[8. When a 2-Node Cluster Wins: Parallel Sub-Agents, Ultra-Long Context (200K–1M) & Cluster ROI](#when-a-2-node-cluster-wins-parallel-sub-agents-ultra-long-context-200k1m-cluster-roi)  
[9. 2026 Mac mini & Mac Studio Hardware Specifications & Memory Bandwidth (32GB–128GB)](#mac-mini-mac-studio-hardware-specifications-memory-bandwidth-32gb128gb)  
[10. U.S. Retail Pricing & Single-Node Price-to-Performance Analysis](#u.s.-retail-pricing-single-node-price-to-performance-analysis)  
[11. DeepSeek-V4.1-Flash-1214 on 2026 Mac mini & Mac Studio: Sizing & Performance Analysis](#deepseek-v4.1-flash-1214-on-2026-mac-mini-mac-studio-sizing-performance-analysis)  
[12. DeepSeek-V4.1-Flash-1214 on Non-Mac Hardware: DGX Spark, Multi-GPU Workstations, AMD & eGPUs](#deepseek-v4.1-flash-1214-on-non-mac-hardware-dgx-spark-multi-gpu-workstations-amd-egpus)  
[13. Hybrid Disaggregated Clusters: Combining NVIDIA DGX Spark (Prefill) + Apple Mac Studio (Decode)](#hybrid-disaggregated-clusters-combining-nvidia-dgx-spark-prefill-apple-mac-studio-decode)  
[14. Multi-User & Concurrent Agent Scaling on Non-Mac Platforms (DGX Spark, AMD Strix Halo & Workstation GPUs)](#multi-user-concurrent-agent-scaling-on-non-mac-platforms-dgx-spark-amd-strix-halo-workstation-gpus)  
[15. Multi-User & Concurrent Agent Scaling on Hybrid Clusters & eGPU Solutions](#multi-user-concurrent-agent-scaling-on-hybrid-clusters-egpu-solutions)  
[Appendix A: Side Exercise — Should You Build a Mixed Apple Hardware 2-Node Cluster?](#appendix-a-side-exercise-should-you-build-a-mixed-apple-hardware-2-node-cluster)  
[Appendix B: Side Exercise — Adding External GPUs (eGPUs): Consumer & Workstation Builds (24GB–96GB) vs. Apple Silicon Reality Check](#appendix-b-side-exercise-adding-external-gpus-egpus-consumer-workstation-builds-24gb96gb-vs.-apple-silicon-reality-check)  
[Appendix C: Side Exercise — Training & Fine-Tuning Open-Weight Models Locally (Process, Portability & Mistake Recovery)](#appendix-c-side-exercise-training-fine-tuning-open-weight-models-locally-process-portability-mistake-recovery)  
[Appendix D: Side Exercise — Cross-Platform Deployment & Build Support (Linux & Windows vs. macOS)](#appendix-d-side-exercise-cross-platform-deployment-build-support-linux-windows-vs.-macos)  
[Reference: Floating-Point Formats Explained (FP32 vs. FP16 vs. BF16)](#reference-floating-point-formats-explained-fp32-vs.-fp16-vs.-bf16)
