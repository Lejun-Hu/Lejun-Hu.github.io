---
layout: learning
title: 学习路线 & 精选资料
description: AI Infra 阶段性学习路线与精选参考资料
permalink: /learning/
---

## 学习计划

以下列出持续推进的技术专题（已完成输出的部分可直接跳转至对应笔记或问答）：

### 集合通信与网络

| 主题 | 状态 | 关联输出 |
|------|:----:|----------|
| NCCL 源码精读：Ring/Tree 搜索、Channel 与 Connector、Transport 与设备侧 GIN | 已沉淀 | [NCCL 源码学习笔记](/notes/nccl-source-study/) |
| DeepEP 源码精读：对 NCCL 的依赖以及 MoE 不规则 all-to-all 内核设计 | 持续更新 | [DeepEP 源码学习笔记](/notes/deepep-source-study/) |
| GPU Scale-up / Scale-out 互联协议、UEC 与交换芯片全景调研 | 已沉淀 | [GPU 卡间互联协议深度调研](/notes/GPU_Interconnect_Research/) |
| 集合通信算法与拓扑实现的量化分析（Ring/Tree/AlltoAll 开销与 BUF） | 计划中 | — |
| RDMA / InfiniBand / RoCEv2 协议栈与 Verbs 编程 | 计划中 | — |
| 国产集合通信库（HCCL 等）与 NCCL 的对比分析 | 计划中 | — |

### 加速器架构与软件栈

| 主题 | 状态 | 关联输出 |
|------|:----:|----------|
| GPU、TPU 与 LPU 底层计算架构分野 | 已沉淀 | [GPU、TPU 与 LPU 架构分析](/notes/gpu-tpu-lpu-architecture/) |
| CUDA 软件栈全路径拆解与国产 AI 芯片生态兼容 | 已沉淀 | [CUDA 软件栈与国产芯片兼容](/notes/cuda-ecosystem-compatibility/) |
| CUDA kernel 优化：Memory Coalescing、Shared Memory、Warp 调度与 Tensor Core | 计划中 | — |

### 大模型分布式与推理系统

| 主题 | 状态 | 关联输出 |
|------|:----:|----------|
| 通信-计算重叠（Overlap）与通算融合技术 | 已沉淀 | [面试难题集：通算融合与集合通信库](/qa/collective-comm-fusion/) |
| vLLM 与 SGLang 核心推理机制（PagedAttention / RadixAttention） | 已沉淀 | [20 分钟快速了解 vLLM 和 SGLang](/notes/vllm-sglang-quick-start/) |
| 大模型训练与推理集群的端到端通信瓶颈量化优化 | 计划中 | — |

> 计划会随着工作重心与研究进展持续调整，欢迎通过邮件交流或推荐优质资料。

## 算力卡与选型参考

| 资料 | 说明 | 标签 |
|------|------|------|
| [MirrorFrog — AI 算力卡百科](https://mirrorfrog.com/) | 收录 233 款 AI 芯片规格对比与排行，覆盖 NVIDIA / AMD / 昇腾 / 寒武纪等，附路线图与 TCO 计算器。 | 选型 |

## 精选在线书

| 资料 | 说明 | 标签 |
|------|------|------|
| [How to Scale Your Model（JAX Scaling Book）](https://jax-ml.github.io/scaling-book/) | Google DeepMind 出品的大规模 LLM 训练系统教程：Roofline 分析、TPU 原理、Sharding 与并行策略、训练/服务成本估算，含 GPU 专题章。 | 分布式训练 |

## 网络与通信经典长文

| 资料 | 说明 | 标签 |
|------|------|------|
| [Everything You Wanted to Know About RDMA（SNIA, 2025）](https://www.snia.org/educational-library/everything-you-wanted-to-know-about-rdma-were-too-proud-ask-2025) | SNIA 教育库的 RDMA 体系化入门长文：涵盖 RDMA 核心概念、RoCE / InfiniBand / iWARP 差异以及 NVMe-oF 存储网络。 | RDMA |

## 技术博客精选

| 资料 | 说明 | 标签 |
|------|------|------|
| [知乎回答：英伟达 GTC 2026 发布 Groq 3 LPX 前景解析](https://www.zhihu.com/question/2017232869022512910/answer/2018309068712851309) | 解析 Groq 3 LPX 256 卡机架与全 SRAM、确定性编译执行架构，重点探讨 AFD 将解码阶段 FFN/MoE 卸载至 LPX 的低延迟推理思路。 | 技术博客 |
| [NVIDIA GTC 2026 LPU 解读（一）](https://zhuanlan.zhihu.com/p/2019872712642798509) | 围绕 GTC 2026 主题演讲梳理 LPU/LPX 机架、CPO 硅光交换与 Rubin Ultra / Feynman 多机架互联演进。 | AI 硬件 |
