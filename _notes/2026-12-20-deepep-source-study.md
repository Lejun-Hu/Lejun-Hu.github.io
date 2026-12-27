---
title: "【未完成】DeepEP 源码学习笔记"
permalink: /notes/deepep-source-study/
date: 2026-12-30
category: "集合通信"
tags: ["DeepEP", "MoE", "Expert Parallel", "NCCL", "GIN", "对称内存", "NVSHMEM", "源码分析"]
description: "DeepEP 源码学习笔记：从 MoE 的通信特征出发，沿 Python 入口、C++ runtime、JIT 编译到 GPU 内核逐级拆解架构设计，说明 DeepEP 如何复用 NCCL 的通信器、对称内存与 GIN 后端完成不规则 all-to-all。"
published: true
---

本文是《[NCCL 源码学习笔记](/notes/nccl-source-study/)》的姊妹篇。NCCL 笔记回答的是底层通信能力从何而来（建网、拓扑调度、对称内存与 GIN 机制）；本文则站在上层库视角，说明 **DeepEP 如何把这些底层能力当作基础接口来解决通用集合通信库不擅长的问题**。由于大量建链与传输细节已经下沉给 NCCL，DeepEP 的核心代码量远小于 NCCL，阅读重点不在于逐行语法，而在于看清它在每一层做出的架构取舍。

DeepEP（全名 DeepEveryParallel）是 DeepSeek 开源的专家并行（Expert Parallelism, EP）通信库，面向 MoE（Mixture of Experts，混合专家）模型训练与推理中的 token 分发与回收，提供高吞吐、低延迟的 all-to-all GPU 内核（同时包含 PP、CP、Engram 等实验性原语）。

进入正文前，先明确贯穿全文的一条底层分界线：**一次通信是用普通访存指令完成的，还是作为传输请求提交给网卡完成的**。NCCL 的设备侧能力据此分为两类：

- **内存语义（LSA，Load/Store Accessible）**：适用于同一 P2P 可达域（NVLink 或部分 PCIe P2P 互连）内的设备。NCCL 将同域对端显存映射到本进程虚拟地址空间，内核拿到对端地址后直接用普通 load/store 或 TMA 指令读写，没有独立的提交与完成队列，可见性与先后顺序由 PTX 内存序（如 `relaxed` / `release` 与作用域 `cta` / `gpu` / `sys`）和内存屏障保证。一旦目标跨出本机 P2P 域，其显存不在本进程地址空间内，内存语义失效。
- **消息语义（GIN，GPU-Initiated Networking）**：适用于跨节点 RDMA 网络。GPU 内核线程不再直接读写对端地址，而是向网卡发送队列提交包含「窗口句柄、窗口内偏移、目标 rank」的传输请求（写 WQE 与门铃），由网卡异步执行，再通过完成队列或 signal 通知完成。

下表浓缩两类语义的核心差异，它们直接决定了 2.4 与 2.5 节中双路径分流的接口形态。

| 维度 | 内存语义（LSA） | 消息语义（GIN） |
|------|----------------|----------------|
| 通信形式 | 一条 load/store 或 TMA 访存指令 | 提交给网卡的异步传输请求 |
| 目的地标识 | 虚拟地址（映射后的对端显存指针） | 窗口句柄 + 窗口内偏移 + 目标 rank |
| 适用范围 | 同 P2P 可达域（NVLink、部分 PCIe） | 跨节点 RDMA 网络 |
| 完成保障 | 内存序、fence 与硬件一致性 | 完成队列或 signal，需显式 flush 与等待 |
| DeepEP 对应接口 | `get_sym_ptr` 直写、`put_value` 直写（`handle.cuh`） | `gin.put` / `gin.get` / `gin.signal`（`handle.cuh`） |

全文分三章展开，下表列出各章主线与读完应建立的认知。

| 章节 | 关注的问题 | 读完应掌握 |
|------|-----------|-----------|
| 一、问题背景 | MoE 通信为何不能直接用 NCCL 集合操作？V1/V2 演进的本质是什么？ | 不规则 all-to-all 的三大特征；DeepEP 三层架构与场景划分；从 IBGDA 切换到 GIN 的四层原因 |
| 二、代码骨架 | 一次 `dispatch`/`combine` 从 Python 到 GPU 内核如何流转？ | 初始化期与调用期的职责切分；JIT 特化原理；内核并发流水线、GIN 选路、`EPHandle` 与对称内存 |
| 三、设计要点 | DeepEP 的性能优势与工程取舍来自哪里？ | 性能来源总账；多层次计算-通信重叠；低延迟场景的边界取舍；按模块探索仓库的阅读路径 |

前置知识：第二章会直接使用 NCCL 的 `ncclDevComm`、`ncclWindow_t`、Team、QP、TMA 等概念，其内部原理见《[NCCL 源码学习笔记](/notes/nccl-source-study/)》第四章，本文不再重复展开。

---

## 一、问题背景：MoE 为什么需要专门的通信库

本章不陷入代码细节，先厘清三个前提问题：MoE 的通信形态与稠密模型有何本质差异、DeepEP 采用什么架构思路应对这些差异，以及仓库内 V1 与 V2 两代实现该如何区分。明确这三点，第二章的调用链与第三章的设计取舍才会有清晰依据。

### 1.1 稠密模型与 MoE 的通信差异

要理解 DeepEP 为什么存在，先对照它所处理的通信形态。稠密模型训练的典型通信是 AllReduce：每个 GPU（rank）计算局部梯度后执行全局归约，其数据流对称且规整——各 rank 收发字节数相同、通信对象覆盖全体、消息形状在初始化期即可确定。NCCL 的 Ring/Tree 算法与带宽模型正是围绕这种规整模式设计的。

MoE 打破了这种规整性。每个 token 经门控路由后交给 top-k 个专家，而专家分散在不同 GPU 上，由此产生一对互逆通信：

- **Dispatch（分发）**：本地这批 token 按各自路由发往不同的目标 rank，去向逐 token 变化。
- **Combine（回收）**：专家计算完成后，输出按原路由送回源 rank 并按权重加权求和。

两类负载的关键差异对照如下：

| 维度 | 稠密层（AllReduce） | MoE 层（dispatch / combine） |
|------|---------------------|------------------------------|
| 通信对象 | 全体 rank，拓扑固定 | 由每个 token 的 top-k 路由动态决定 |
| 单次数据量 | 各 rank 收发字节数完全对称 | 各 rank、各专家负载高度不均衡，可能相差数十倍 |
| 形状可知时机 | 初始化或编译期 | 运行期，且每一步训练/推理都不同 |
| 优化目标 | 大消息下的带宽利用率 | 带宽与延迟并重，且需与昂贵的专家 GEMM 深度重叠 |

NCCL 虽然提供 `ncclAlltoAll` 接口，但其语义要求每个 rank 向所有对端发送固定等量的 `count` 个元素、偏移固定为 `j * count`（见 NCCL `src/nccl.h.in`），无法直接表达 MoE 这种数据相关、各对不等量的稀疏分发布局。因此 DeepEP 没有复用通用集合操作，而是针对 MoE 的路由语义编写定制 all-to-all 内核。

### 1.2 DeepEP 的总体思路

在展开结构前先明确 DeepEP 的定位：它是一个**上层通信库**，而非新的底层通信运行时。它不重写网络协议栈，也不替代集合通信，核心价值是把 MoE 的动态路由语义（逐 token、不均衡、稀疏）翻译为底层设备侧通信原语。

从算法上看，DeepEP 自身只需解决三个核心问题：**发给谁、发多少、放哪里**（动态布局），**走机内还是跨机**（拓扑选路），以及**何时确认送达**（到达保证）。这三件事全部在 GPU 内核内完成；其余代码负责把这套算法接入底层传输与资源体系（V2 接入 NCCL 对称内存与 GIN，V1 接入 CUDA IPC 与 NVSHMEM）。据此，全库可清晰划分为三层：

| 层次 | 关键位置 | 核心职责 |
|------|---------|---------|
| 布局与调度 | `deep_ep/include/deep_ep/impls/*.cuh` | 逐 token 路由统计、前缀和定位、槽位分配、搬运与到达同步 |
| 传输原语 | NCCL 设备侧 API（V2）/ NVSHMEM（V1） | 机内 LSA 直写（TMA store）与跨机 GIN put/get/signal 的自动选路 |
| 资源与生命周期 | Python 接口、C++ runtime、NCCL Host 侧 | communicator、对称内存窗口、devComm、QP 与 signal 配额管理 |

三层之间存在明确的职责与执行边界：

1. **内核内完成布局与搬运（第 1 层）**：dispatch 不在 Host 侧预先排好收发偏移，而是在 GPU 内核内将每个 block 的 warp 划为两类角色——少量 `notify warps` 专司计数统计、交换与前缀和计算，其余 `dispatch warps` 专司数据搬运，把布局计算与数据流合并在同一内核中（2.4 节）。
2. **双路径传输原语（第 2 层）**：通过 `common/handle.cuh` 封装 NCCL 设备侧头文件，内核内联调用底层能力（NCCL 并不替 DeepEP 启动内核）。当目标 rank 位于同 NVLink 域时，直接取出对端窗口的 LSA 映射指针并用 TMA store（异步块写）写入对端显存；跨节点时改走 `gin.put` 由网卡转发（2.5 节）。
3. **一次性控制面注册（第 3 层）**：Host 侧在初始化期一次性完成 communicator 获取、`ncclDevComm` 创建、对称内存分配与窗口注册，此后每次调用直接复用这些句柄，热路径不再触碰控制面（2.1、2.2 节）。

在工程组织上，DeepEP 对应三种执行位置：Python 层（`ElasticBuffer`）对接模型配置、PyTorch 流/事件以及自动估算 SM/QP 数量；编译进 `deep_ep._C` 的 C++ 宿主运行时负责资源管理、缓冲区校验与内核启动；随包分发的 `.cuh` 设备头文件在运行期由 JIT 按模板参数编译成特化 CUBIN 后在 GPU 执行。这种组织方式使通信发起权下沉到 GPU 线程，重叠粒度细化到 warp 级，同时对外只暴露统一的 `ElasticBuffer` 接口。

### 1.3 DeepEP 面向的三类场景

同样是不规则 all-to-all，不同集群规模与工作负载的优化目标并不一致。DeepEP 将核心 EP 通信按数据路径划分为三类（对应 V1 `legacy.py` 中的三套路径）：

| 场景 | 数据路径 | 核心优化目标 |
|------|---------|------------|
| 高吞吐节点内（intranode） | NVLink | 充分释放机内高带宽 |
| 高吞吐节点间（internode） | 跨机 RDMA + 机内 NVLink | 针对非对称带宽优化两级转发，吞吐优先 |
| 低延迟（low-latency） | 纯 RDMA | 面向推理 decode 小 batch，压低端到端延迟 |

前两类服务于训练与推理 prefill，核心诉求是高带宽与通信-计算重叠；第三类服务于推理 decode，单步 token 数极少，核心诉求是消除转发跳数、CPU 同步与 SM 占用。V2 将三类场景收束进统一的 `ElasticBuffer` 接口，底层仍依据拓扑可达性自动分流（但零 SM 占用的纯 RDMA 低延迟 hook 路径未在 V2 保留，详见 3.3 节）。

> 延伸：除 EP 的 all-to-all 外，`ElasticBuffer` 还提供了一类数据方向相反的实验性远程读原语 **Engram**（`README.md` 称作 `0 SM Engram`）。EP 是把本地 token 推送到远端专家并需要接收方参与布局整理；而 Engram 面向「只读大表（如查找式记忆层或超大词表）按行切分在多卡 CPU 内存段中、每 token 仅按索引随机读取少量行」的场景，直接通过单边远程读把目标行拉回本地，表拥有方无需启动内核参与，也不必像 `all_gather` 那样全量复制显存。

### 1.4 V1 与 V2：两代实现的区别

当前仓库为 v2.1.0，同时保留了 V1（`deep_ep/buffers/legacy.py` 的 `Buffer`）与 V2（`deep_ep/buffers/elastic.py` 的 `ElasticBuffer`）两代实现。两代在后端依赖、内存抽象与内核交付方式上差异显著，阅读源码前必须先区分：

| 维度 | V1（`Buffer`） | V2（`ElasticBuffer`） |
|------|----------------|----------------------|
| 跨节点后端 | NVSHMEM + IBGDA | NCCL Gin |
| 机内通信 | CUDA IPC 共享内存 | NCCL 对称内存窗口 + LSA 指针 |
| NCCL communicator | 不使用 | 默认复用 PyTorch 已有 `comm`（特殊情况自建） |
| 收发内存 | NVSHMEM 对称堆 + CUDA IPC（两套体系） | 统一 NCCL 对称内存（支持纯 GPU 或 GPU+CPU 弹性段） |
| API 与资源配置 | 高吞吐与 `low_latency_*` 分离，需手工配 SM/chunk | 统一为 `ElasticBuffer`，SM/QP 按公式自动推算 |
| 内核交付与调度单位 | 安装期编译；channel 独占 block | 运行期 JIT 特化；warp 级通道共享 SM |

总结三点最直接的变化：第一，V2 用 NCCL 的单一对称内存窗口统一了机内与跨机两套内存抽象，并默认复用 PyTorch 已建好的 communicator，不再独立维护 NVSHMEM 通信域；第二，V2 改为运行期 JIT 编译，按实际模型形状生成特化内核（首次编译后命中磁盘缓存），并将资源调度细化到 warp 级；第三，V2 放弃了零 SM 占用的纯 RDMA 低延迟路径，相关需求仍需参考 V1（3.3 节）。因此本文后续以 V2 为主路径，V1 仅在 2.8 与 3.3 节作为对照。

### 1.5 从 IBGDA 到 GIN：同样由 GPU 发起，差别在哪几层

一个常见疑问是：V1 启用 IBGDA（InfiniBand GPU Direct Async）后，本来就是由 GPU 内核线程直接写网卡门铃、不经过 Host 代理线程，且跨机实测吞吐可达 43–58 GB/s，为什么 V2 还要把后端换成 NCCL Gin？答案在于：**两者在“由谁发起 I/O”上相同，真正的分水岭在于“底层驱动代码、内存模型、通信域与资源生命周期由谁管理”**。差别体现在四个层面：

**1. 设备侧驱动代码的维护归属。** V1 为了让内核直接发 RDMA，不得不把 NVSHMEM 的内部 `non_abi` 头文件复制进 DeepEP 仓库（`csrc/kernels/legacy/ibgda_device.cuh`），自己维护 QP 生产者索引、填 WQE 并直接向网卡 BAR 寄存器写门铃（如下方经典门铃函数所示）。一旦 NVSHMEM 内部结构变动，兼容性极脆弱。V2 中，内核只调用公开的 `ncclGin::put(...)`，填 WQE 与写门铃仍在同一条 GPU 线程上执行，但维护责任完全移交给了 NCCL。

```cpp
// 中文注释为笔记所加（以「笔记：」开头）；以下为 csrc/kernels/legacy/ibgda_device.cuh:120-126 原文
__device__ static __forceinline__ void ibgda_ring_db(nvshmemi_ibgda_device_qp_t* qp, uint16_t prod_idx) {
    // 笔记：tx_wq.bf 为网卡门铃（BlueFlame）寄存器地址，GPU 写入索引即可触发发送
    auto bf_ptr = reinterpret_cast<uint64_t*>(qp->tx_wq.bf);
    ibgda_ctrl_seg_t ctrl_seg = {.opmod_idx_opcode = HtoBE32(prod_idx << 8), .qpn_ds = HtoBE32(qp->qpn << 8)};

    EP_STATIC_ASSERT(sizeof(decltype(&ctrl_seg)) == sizeof(uint64_t), "");
    // 笔记：带 release 语义直写 BAR，通知网卡取走已填好的 WQE
    st_na_release(bf_ptr, *(reinterpret_cast<uint64_t*>(&ctrl_seg)));
}
```

> 补充：「交给 NCCL」不会把热路径退化回 Host。执行者是与内核同线程运行的设备侧对象 `ncclGin`。真正决定热路径是否涉及 Host 的是底层 GIN 后端类型：GDAKI 模式下填 WQE 与写门铃全程在设备侧完成；PROXY 模式下才由设备侧写队列、Host proxy 线程代为提交。实际类型由网卡与驱动决定，DeepEP 对此保持透明。

**2. 内存模型统一。** V1 在机内靠 CUDA IPC 映射、跨机靠 NVSHMEM 对称堆，属于两套割裂的内存对象与寻址方式；V2 收敛为同一段 NCCL 对称内存窗口（`ncclCommWindowRegister`），机内 LSA 指针直写与跨机 GIN 窗口偏移共用同一寻址基准。

**3. 通信域与连接范围抽象。** V1 依赖 NVSHMEM 的 PE 集合，并在低延迟模式下手工按步长切分子 team 模拟同 rail 通信；V2 直接复用 NCCL communicator 与预定义的三类 Team（World / Lsa / Rail），连接范围可直接声明为 `RAIL`（仅连同 rail 节点）或 `FULL`，显著压低大规模集群的连接数与 QP 占用。

**4. 资源从隐式全局状态变为显式上下文。** V1 在初始化前通过进程级环境变量（`NVSHMEM_IB_ENABLE_IBGDA`、`NVSHMEM_IBGDA_NUM_RC_PER_PE` 等）隐式配置，内核再从 NVSHMEM 设备侧全局内部结构按数组下标硬算 QP；V2 则在创建 `ncclDevComm` 时通过结构体 `ncclDevCommRequirements_t` 显式声明 QP 数、队列深度、signal 数与连接类型，形成按 `ElasticBuffer` 隔离、生命周期明确且支持 GPU/CTA/THREAD 三种 QP 共享粒度的公开上下文。

综合这四层变化，切换到 NCCL Gin 后 DeepEP 不再需要独立部署 NVSHMEM 与 GDRCopy（仅需与 PyTorch 共用同一份 NCCL 2.30.4+ 动态库），规模上限推进至 EP2048，代码架构大幅精简；代价则是放弃了 V1 零 SM 占用的低延迟接收 hook 路径。明确了背景与演进逻辑后，第二章正式进入代码骨架，追踪一次调用如何从 Python 落到 GPU 内核。

---

## 二、从 Python 调用到 GPU 内核：完整代码骨架

上一章阐明了 DeepEP 的定位与 V2 选择 NCCL Gin 的原因，本章正式进入代码，回答「一次 MoE 通信从 Python 调用到 GPU 执行经过哪些层、每层分别消费了哪项 NCCL 能力」。需要牢记的是：**DeepEP 全程不调用 NCCL 的集合通信 API**，只复用 NCCL 提供的四项底层能力——communicator 句柄、`ncclDevComm` 设备上下文、对称内存窗口与 LSA 指针、以及 GIN 设备侧 API。下文先用 2.0 建立全景调用与代码地图，再按「初始化期（2.1、2.2）→ 调用期与内核（2.3–2.6）→ 内存与后端对照（2.7、2.8）」逐层拆解。

### 2.0 全链路总览：PyTorch 调用 DeepEP 完成一次 MoE 通信

脱离模型代码的最短理解路径是官方测试 `tests/elastic/test_ep.py`。一次完整的 MoE 通信由六步构成：初始化 PyTorch `ProcessGroup` → 构造 `ElasticBuffer`（一次性完成资源与内存注册）→ 调用 `dispatch` 分发 token 并拿回 `EPHandle` → 上层执行本地专家 GEMM → 传入同一个 `EPHandle` 调用 `combine` 回收归约 → 结束时显式 `destroy`。核心接口调用可浓缩为四行：

```python
buffer = deep_ep.ElasticBuffer(group, num_max_tokens_per_rank=..., hidden=..., num_topk=..., num_experts=...)
recv_x, recv_topk_idx, recv_topk_weights, handle, event = buffer.dispatch(x, topk_idx, topk_weights)
y = expert_forward(recv_x)                      # 上层自己的专家计算，DeepEP 不参与
combined_x, combined_topk_weights, event = buffer.combine(y, handle, topk_weights=recv_topk_weights)
```

在这条链路中，`handle`（`EPHandle`）是衔接两次通信的枢纽：它保存本次动态路由生成的布局快照供 `combine` 反向寻址；若把它传回下一次 `dispatch`，则进入缓存模式，直接跳过布局重算与 CPU 同步。

### 2.0.1 从调用反推：库内部要实现哪几块功能

从上层寥寥数行调用反推，DeepEP 内部必须闭环六块彼此独立的功能，本章后续各节正一一对应这六个模块：

| 功能块 | 上层体现 | 内部需要解决的核心问题 | 对应章节 |
|--------|---------|----------------------|---------|
| 资源注册 | `ElasticBuffer(...)` 构造 | 取 communicator、分配对称内存、注册窗口、创建 devComm 与 QP、固定缓冲区布局 | 2.1、2.2、2.7 |
| 路由搬运 | `dispatch(...)` | 内核内统计收发量、算前缀和、原子取槽、按 NVLink/RDMA 分流发送 | 2.3、2.4 |
| 反向归约 | `combine(...)` | 按 `recv_src_metadata` 反向寻址、局部/跨机预归约、累加并叠加 bias | 2.6 |
| 布局载体 | `EPHandle` | 跨调用保存布局快照，支持缓存模式复用 | 2.6 |
| 内核特化 | 首次调用 JIT 编译 | 将运行期形状固化为模板参数，编译 CUBIN、缓存并启动 | 2.3 |
| Python 接口 | `deep_ep/buffers/elastic.py` | 参数整理、SM/QP 公式推算、与 PyTorch 流和事件协同 | 2.1、2.3 |

接入方式上，DeepEP 既不是 `nn.Module` 也不依赖任何自动 hook，而是由模型前向/反向显式调用：训练反向时 dispatch 与 combine 的角色互换，推理 decode 则配合缓存 `handle` 实现无 CPU 同步的低延迟路由。

### 2.0.2 代码地图：四类文件与三种执行位置

展开具体步骤前，先建立仓库的文件与执行位置映射。下表按功能将 V2 代码归为四类，其中真正执行通信搬运的只有「设备侧头文件」一栏，其余三层均围绕它准备资源或触发启动：

| 位置 | 关键文件 | 核心职责 |
|------|---------|---------|
| Python 接口 | `deep_ep/buffers/elastic.py`、`utils/comm.py` | `ElasticBuffer`、`EPHandle`、SM/QP 推算与 communicator 获取（2.1、2.3、2.6） |
| 设备侧头文件 | `deep_ep/include/deep_ep/common/handle.cuh`、`comm.cuh`、`layout.cuh`、`ptx.cuh` | `NCCLGin` 选路封装、QP 分配、`gpu_barrier`、槽位布局与 PTX 封装（2.4、2.5） |
| | `deep_ep/include/deep_ep/impls/dispatch.cuh`、`combine.cuh`、`hybrid_*.cuh`、`*_epilogue.cuh` | dispatch / combine 主内核、hybrid 跨机内核与 PDL 收尾整理内核（2.4、2.6） |
| 宿主侧 runtime 与 JIT | `csrc/elastic/buffer.hpp`、`csrc/kernels/backend/nccl.cu`、`symmetric.hpp` | 资源初始化四步、对称内存实现、参数校验与内核启动准备（2.2、2.3、2.7） |
| | `csrc/kernels/elastic/*.hpp`、`csrc/jit/*.hpp` | 拼接模板源码、调用 nvcc 编译缓存 CUBIN 并加载启动（2.3） |
| 测试与 V1 对照 | `tests/elastic/test_ep.py`；`deep_ep/buffers/legacy.py`、`csrc/legacy/` | 最小可运行用例；V1 旧后端对照（2.8、3.3） |

这几类文件构成一条清晰的单向执行链路：`.py` 在 Python 解释器处理模型侧策略；宿主侧 `.hpp/.cu` 在安装期编译为 C++ 扩展模块 `deep_ep._C`，运行于 CPU 负责资源管理与内核启动；设备侧 `.cuh` 以源码形式随包分发，在运行期由 JIT 拼接并编译为特化 CUBIN 在 GPU 上执行（其中 `layout.cuh` 带 `__host__ __device__` 限定，同时供宿主计算缓冲区大小与设备计算槽位偏移）。

### 2.0.3 阅读顺序与调用链时机

为了避免把一次性控制面操作与每次调用的热路径混为一谈，下表以 `dispatch` 为样本按「时机」切分完整链路（`combine` 复用第 1、2 步产物，第 3 至 6 步结构完全对称）：

| 步骤 | 执行时机 | 关键入口 | 核心产物 |
|------|---------|---------|---------|
| 1. 取得 NCCL communicator | 构造期（一次） | `get_nccl_comm_handle`（`deep_ep/utils/comm.py`） | `NCCLCommHandle` |
| 2. 建立设备上下文与窗口 | 构造期（一次） | `NCCLSymmetricMemoryContext`（`csrc/kernels/backend/nccl.cu`） | `dev_comm` / `window` / `nvl_window_ptrs` |
| 3. Python 参数整理 | 每次调用 | `ElasticBuffer.dispatch`（`deep_ep/buffers/elastic.py`） | 整理后的张量与缓存参数 |
| 4. C++ 启动准备 | 每次调用 | `ElasticBuffer::dispatch` → `launch_dispatch`（`buffer.hpp`、`dispatch.hpp`） | `DispatchRuntime::Args` |
| 5. JIT 生成、编译、启动 | 每次调用（带缓存） | `generate` → `build` → `launch`（`csrc/jit/`） | 特化 CUDA 内核 |
| 6. GPU 内核执行 | 每次调用 | `dispatch_impl`（`impls/dispatch.cuh`） | 接收张量 + `EPHandle` |

下图展示了单次 `dispatch` 跨越 Host 与 GPU 两端的完整调用层级：上层三条链路完全在 Host 侧完成参数校验与 JIT 启动，并将构造期产出的 `dev_comm` 与 `window` 传入内核；真正的数据搬运与选路全部发生在虚线以下的 GPU 设备侧。

![DeepEP dispatch 调用链架构]({{ '/assets/images/notes/deepep-source-study/deepep-call-stack.jpg' | relative_url }})

自此全局地图建立完毕，下文按「初始化期（2.1、2.2）→ 调用期（2.3–2.6）」的真实生命周期顺序逐节深入。

### 2.1 初始化期：取得 NCCL communicator

V2 初始化的第一步，是为 `ElasticBuffer` 取得一个 `ncclComm_t` 控制面句柄。需要明确的是，DeepEP 拿到 communicator 并非为了调用 `ncclAllReduce`，而是因为后续创建设备上下文（`ncclDevCommCreate`）与注册对称内存窗口（`ncclCommWindowRegister`）都必须以它作为参数。

在看获取逻辑之前，先厘清 `ProcessGroup`、`ncclComm_t` 与 `ElasticBuffer` 三者的资源归属与生命周期。`ElasticBuffer` 封装了一整套设备侧通信资源（`dev_comm`、对称内存窗口以及对应的 QP 与 signal 配额）。同一个 PyTorch `ProcessGroup` 对应一个 `ncclComm_t`，组内可按不同配置（例如不同 hidden/topk 或独立的 Engram 区域）创建多个 `ElasticBuffer` 共享同一 communicator，但每个 buffer 仍独立占用一份 `dev_comm`、窗口内存与 QP 配额（且所有 rank 必须以相同顺序构造，因为底层创建是集合操作）；不同 `ProcessGroup` 之间则完全隔离。下图直观展示了这一归属层级：

![DeepEP 通信资源归属层级]({{ '/assets/images/notes/deepep-source-study/deepep-resource-hierarchy.jpg' | relative_url }})

围绕上图可以看到清晰的销毁边界：communicator 的生命周期由 `NCCLCommHandle` 管理，复用 PyTorch communicator 时标记 `managed=False`（DeepEP 不负责销毁）；而 `dev_comm`、窗口与对称内存归属各自 buffer，在 `finalize` 时按「注销窗口 → 销毁 devComm → 释放对称内存」的逆序回收。

具体的 communicator 获取逻辑集中在 `get_nccl_comm_handle`（`deep_ep/utils/comm.py:42-75`），按优先级依次走三条分支：

1. **进程内缓存命中**：若未强制新建且当前 `group` 已在模块缓存 `_storage` 中，直接复用已有句柄。
2. **复用 PyTorch 已有 communicator（主路径）**：当 PyTorch 的 CUDA 后端暴露了 `_comm_ptr()` 且 `EP_REUSE_NCCL_COMM=1`（默认开启）时，直接取出底层 `ncclComm_t` 地址包装为 `NCCLCommHandle(..., managed=False)`，零额外建链开销。
3. **自建 communicator（回退或隔离路径）**：当旧版 PyTorch 未暴露 `_comm_ptr()`、手动关闭复用，或 `ElasticBuffer` 启用了 CPU 弹性内存段触发 `force_new_comm=True`（详见 2.7 节）时，通过 `dist.all_gather_object` 广播 rank 0 生成的 `ncclUniqueId`，各 rank 调用 `ncclCommInitRank` 自建并由 DeepEP 接管销毁（`managed=True`）。

拿到控制面句柄后，GPU 内核仍然无法直接使用它发起通信。下一节说明如何基于这个句柄完成设备侧资源的四步初始化。

### 2.2 初始化期：设备上下文、对称内存与窗口注册

上一节取得了 Host 侧的 `ncclComm_t`，本节回答一个关键过渡问题：**为什么仅有 communicator 还不够，初始化期还要额外构造哪些设备侧资源？**

原因来自三项硬约束：第一，`ncclComm` 是 Host 进程内的 C++ 结构体，其指针在 GPU 上不可读，必须由 `ncclDevCommCreate` 将拓扑、窗口表、GIN 上下文与 signal 表投影为按值传入内核的设备结构体 `ncclDevComm_t`；第二，各进程 `cudaMalloc` 得到的虚拟地址互不相同且未经网卡注册，必须分配对称内存并注册为全局共享窗口 `ncclWindow_t`，再取出同 NVLink 域各 peer 的 LSA 映射指针；第三，NCCL 的设备上下文创建与窗口注册均为**集合调用**（内部先登记需求、在 group 结束时统一分配并经 bootstrap 跨 rank 握手交换连接句柄），因此所有 rank 必须以完全相同的参数与顺序构造 `ElasticBuffer`。

在代码层面，`ElasticBuffer` 的 C++ 构造函数（`csrc/elastic/buffer.hpp`）创建 `NCCLSymmetricMemoryContext`（`csrc/kernels/backend/nccl.cu:62-148`），严格按单向依赖分四步执行：

| 步骤 | 输入依赖 | 核心操作与关键 API | 主要产物 |
|------|---------|-------------------|---------|
| 1. 查询能力并建 devComm | `comm` 句柄 | `ncclCommQueryProperties` → 填 `reqs` → `ncclDevCommCreate` | `dev_comm`（含 QP 与 signal 配额） |
| 2. 划分物理域与逻辑域 | `comm` 句柄 | 查询 `ncclTeamLsa(comm)`，结合 `allow_hybrid_mode` 确定域大小 | `num_scaleup_ranks` / `num_scaleout_ranks` / `is_scaleup_nvlink` |
| 3. 分配对称内存 | 域大小、CPU 段配置 | 调用 `symmetric::alloc`（满足 2 MB 对齐，见 2.7 节） | 连续对称虚拟内存 `symmetric_memory->ptr` |
| 4. 注册窗口并取 LSA 指针 | 对称内存、全 rank 同步 | `ncclCommWindowRegister`（集合操作）→ 逐 peer `ncclGetLsaDevicePointer` | `window` / `mapped_window_ptr` / `nvl_window_ptrs` |

其中第 1 步最集中地体现了 V2 的声明式资源申请方式。以下节选 `csrc/kernels/backend/nccl.cu:82-108` 的核心骨架，重点观察 DeepEP 向 NCCL 声明的六项 GIN 需求字段：

```cpp
// 中文注释为笔记所加（以「笔记：」开头）；以下为 csrc/kernels/backend/nccl.cu:82-108 核心片段
    ncclCommProperties props = NCCL_COMM_PROPERTIES_INITIALIZER;
    NCCL_CHECK(ncclCommQueryProperties(comm, &props));
    ncclDevCommRequirements_t reqs = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
    if (num_ranks > 1 and get_env("EP_DISABLE_GIN", 0) == 0) {
        // 笔记：hybrid 模式校验 RAIL 连接能力，direct 模式校验 FULL 连接能力
        EP_HOST_ASSERT((allow_hybrid_mode ? props.railedGinType : props.ginType) != NCCL_GIN_TYPE_NONE);

        reqs.ginContextCount = num_allocated_qps;       // 申请的 QP 上下文数（Python 侧按模式推算）
        reqs.ginExclusiveContexts = true;
        reqs.ginQueueDepth = kGinQPDepth;               // 发送队列深度（默认 1024）
        reqs.ginTrafficClass = sl_idx;                  // RDMA Service Level
        reqs.ginSignalCount = num_ranks + 2 * 2;        // 同步信号数（前 num_ranks 个供 barrier，余留供 PP）
        reqs.ginConnectionType = allow_hybrid_mode ? NCCL_GIN_CONNECTION_RAIL : NCCL_GIN_CONNECTION_FULL;
    }
    // 笔记：NCCL 2.31+ 支持按运行时 devCommRuntimeVersionSize 动态分配，降低版本耦合
    NCCL_CHECK(ncclDevCommCreate(comm, &reqs, static_cast<ncclDevComm_t*>(dev_comm.ptr)));
```

四步完成后，第 2 步的域划分决定了调用期选择直连内核（`dispatch.cuh`）还是跨机混合内核（`hybrid_dispatch.cuh`）；第 3、4 步则把物理内存封装为全局一致的 `ncclWindow_t` 视图（带 `NCCL_WIN_STRICT_ORDERING` 保证严格序），并缓存本 rank 偏移基准与同域 peer 的 LSA 指针表。至此初始化期全部结束，下一节进入每次调用都会经过的 Host 启动与 JIT 流程。

### 2.3 调用期：从 `dispatch()` 到内核启动

初始化期备齐了 `dev_comm` 与 `window` 后，每次调用 `dispatch()` 在 Host 侧不再触碰任何网络控制面，只依次完成「参数整理 → 启动准备 → 运行期 JIT 编译与启动」三件事。

1. **Python 层参数整理（`deep_ep/buffers/elastic.py`）**：`ElasticBuffer.dispatch` 根据输入形状自动推算 `num_sms` 与 `num_qps`（校验不超过初始化期配额）、解包 FP8 输入的 `(x, sf)` 缩放因子二元组；若调用方传入了历史 `EPHandle`，则从中提取 10 项缓存布局张量并关闭 CPU 同步，随后统一交给 pybind 绑定的 C++ runtime。
2. **C++ 层启动准备（`csrc/elastic/buffer.hpp`、`csrc/kernels/elastic/dispatch.hpp`）**：`ElasticBuffer::dispatch` 校验缓冲区容量边界、清零 Host workspace 中的接收计数，随后把初始化好的 `dev_comm`、`window` 以及数据指针封装为 `DispatchRuntime::Args` 传给 `launch_dispatch`。启动器按硬件共享内存上限计算好 notify/dispatch warp 的数量配比，进入 JIT 三步曲：

```cpp
// 中文注释为笔记所加（以「笔记：」开头）；以下为 csrc/kernels/elastic/dispatch.hpp:227-229 原文
    const auto code = DispatchRuntime::generate(args);          // 1. 拼接模板实例化源码并附头文件哈希
    const auto runtime = jit::compiler->build("dispatch", code);// 2. 查缓存；未命中时调用 nvcc -cubin 编译加载
    DispatchRuntime::launch(runtime, args, stream);             // 3. 配置共享内存与 PDL/cooperative 属性并启动
```

3. **运行期 JIT 如何将动态参数转为编译期常量**：`generate` 并非动态生成算法代码，而是把包含对应 `.cuh` 头文件（按 `num_scaleout_ranks == 1` 选用 `dispatch.cuh` 或 `hybrid_dispatch.cuh`）与 15–16 个运行期参数（是否 NVLink、是否复用槽位、SM/warp 数、域大小、hidden 字节数、专家与 top-k、QP 数、超时周期等）的模板实例化语句拼成一段极短的 `.cu` 源码，通过对模板函数取地址迫使 NVCC 在 CUBIN 中生成并保留该 kernel 符号。`build`（`csrc/jit/compiler.hpp`）以源码与编译选项哈希为键做内存与磁盘缓存，命中即直接复用。

这种 JIT 设计一方面避免了安装期对海量模型配置做组合编译，另一方面把循环边界、warp 分工以及关键路径开关（例如纯 NVLink 模式下裁掉 RDMA 代码、缓存模式下裁掉原子取槽）全部交给 `if constexpr` 在编译期裁定，运行时零分支开销。至此 Host 侧的准备工作全部完成，下一节进入 GPU 内核内部，拆解 `dispatch_impl` 如何把动态布局计算与高吞吐搬运融进同一执行流。

### 2.4 内核期：`dispatch_impl` 的三个阶段

上一节通过 JIT 将运行期配置固化为模板实参并启动了内核，本节进入 GPU 设备侧，回答一个最核心的架构问题：面对逐 token 变化且各 rank 不均衡的路由表，内核如何在**不依赖 Host 预先排布、也不让发送端串行等待全局统计**的前提下，完成动态布局计算与高吞吐搬运？读完本节应能把握三个要点：接收缓冲区的分段设计、两类 warp 的并发分工，以及「主内核 + 收尾内核」的两阶段落位流水线。

核心入口是 `dispatch_impl`（`deep_ep/include/deep_ep/impls/dispatch.cuh`），与之配对的是负责输出整理的 `dispatch_copy_epilogue_impl`（`deep_ep/include/deep_ep/impls/dispatch_copy_epilogue.cuh`）。理解整个内核的关键，在于看清它为什么能把「算全局布局」和「发 token 数据」解耦并行：

![dispatch_impl 并发流水线与两阶段落位]({{ '/assets/images/notes/deepep-source-study/deepep-dispatch-pipeline.jpg' | relative_url }})

上图揭示了 DeepEP dispatch 设计的精髓：**两阶段落位**。如果接收缓冲区是一个全局紧凑数组，发送方必须先等所有 rank 汇总完计数、算出前缀和，才能知道自己该往哪个地址写，通信和统计就会串行等待。DeepEP 的解法是在接收端按**源 rank** 预先切出定长分段（`layout::BufferLayout`，定义于 `deep_ep/include/deep_ep/common/layout.cuh`）：每段预留 `num_max_tokens_per_rank` 个等长槽位（slot），单个槽位内打包存放 hidden、FP8 缩放因子（SF）、top-k 索引/权重以及源 token 元数据。由于每个源 rank 发送的 token 数绝不会超过 `num_max_tokens_per_rank`，发送方只需为每个目标 rank 维护一个本地原子计数器，发送前用 `atomicAdd` 领取一个不重复的段内槽位号，就能立即算出目标接收地址并开始发送，完全不必等待全局前缀和。

基于这套缓冲区布局，`dispatch_impl` 内部划分为三个逻辑阶段与收尾同步。下表汇总各阶段的职责、参与 warp 与产物，其中控制面（第 1、2 阶段）与数据面（第 3 阶段）在内核内并发执行：

| 阶段 | 参与的 warp | 核心职责 | 主要产物 |
|------|------------|---------|---------|
| 1. 计数与通知 | `notify warps`（每 block 前 4 个） | 统计各 expert 与去重后的 rank 发送量，全 SM 归约后由 SM 0 与对端交换 | 各 rank 与本地各 expert 的接收计数 |
| 2. 前缀和定位 | SM 0 的 warp 0 / 1 | 对接收计数做对齐与前缀和，必要时写回 mapped host workspace | `psum_num_recv_tokens_per_*` |
| 3. 逐 token 搬运 | `dispatch warps`（其余 warp） | TMA 装入共享内存、原子申请槽位、按可达性分流发送 | 写入对端接收缓冲区对应槽位的 token |
| 收尾与交接 | 全体 | `gpu_barrier` 保证跨卡数据到达，通过 PDL 触发 copy epilogue | 整理完成的用户输出张量与元数据 |

下面按三个逻辑阶段概括关键设计点：

**第 1 阶段：动态计数与控制面交换。** 每个 block 划分出少量 `notify warps` 专司统计与同步（相比 V1 占用整颗 SM 做 notify，V2 将控制面压缩到 warp 粒度，把更多 SM 留给搬运）。它们并行扫描 `topk_idx`，在共享内存中累加发往每个 expert 与每个 rank 的数量——需要注意，同一个 token 的多个 top-k 专家可能落在同一个目标 rank 上，因此 expert 计数直接累加，而 rank 计数必须先在 warp 内对目标 rank 去重，否则同一份 token 会向同一 rank 重复发送并多占槽位。所有 SM 将本地计数归约到 workspace 后，由 SM 0 通过 `NCCLGin` 将计数发给对端（rank 计数与 NVLink 域内 expert 计数走 `put_value` 轻量写，跨机 expert 计数走 `gin.put` 批量写），同时等待并收集对端发来的计数。随后 SM 0 将每个本地专家的接收数量向上对齐到 `kExpertAlignment`（便于后续分组 GEMM 访存对齐）；若启用了 `kDoCPUSync`，还会把计数写入 mapped host workspace 供 CPU 侧获知实际接收大小。

**第 2 阶段：前缀和定位。** SM 0 的两个 warp 分别在 warp 内对 rank 接收量做包含式前缀和（最后一项即总接收 token 数，写入 `psum_num_recv_tokens_per_scaleup_rank`）、对对齐后的 expert 接收量做排他式前缀和（标记每个专家输出段的起始偏移，写入 `psum_num_recv_tokens_per_expert`）。这两份前缀和在内核末尾与接收缓冲区一并交给后续的 copy epilogue，用于从分散的源 rank 分段中定位有效数据。

**第 3 阶段：逐 token 搬运与路径分流。** 与控制面并行的 `dispatch warps` 负责实际搬运，每个 warp 视作一个独立通道，初始化各自的 `NCCLGin` 句柄后循环处理分配给自己的 token：

1. **异步装载与打包**：用 TMA（`tma_load_1d` + mbarrier）将 token 的 hidden 向量异步载入共享内存（FP8 的 SF 走 `cp.async`），同时读取 top-k 索引与权重，并把「源 rank 与源 token 编号」写入槽位元数据区，供后续 combine 反向寻址。
2. **槽位分配与缓存复用**：对当前 token 的目标 rank 去重后，对目标 rank 对应的本地发送计数器执行 `atomicAdd` 取得段内槽位号，并将「源 rank 段偏移 + 段内槽位」编码记录到 `dst_buffer_slot_idx`。若本次调用传入了缓存的 `EPHandle`（编译期模板参数 `kReuseSlotIndices == true`），则直接读取上次记录的槽位号，跳过原子分配，同时保证两轮写入位置完全确定。
3. **拓扑选路发送**：根据 `gin.get_sym_ptr` 判断目标 rank 是否处于同一 NVLink 可达域，决定走内存语义直写还是消息语义 RDMA。以下保留 `deep_ep/include/deep_ep/impls/dispatch.cuh:371-393` 的核心分流骨架，它直接对应引言中划分的两类通信语义：

```cpp
// 中文注释为笔记所加（以「笔记：」开头）；以下为 deep_ep/include/deep_ep/impls/dispatch.cuh:371-393 原文
            // Issue TMA NVLink stores
            EP_STATIC_ASSERT(kNumTopk <= 32, "Invalid top-k selection");
            // 笔记：同 NVLink 域内返回映射后的对端窗口指针，跨节点返回 nullptr
            const auto dst_ptr = stored_dst_slot_idx >= 0 ?
                gin.get_sym_ptr<team_t>(recv_buffer.get_token_buffer(stored_dst_slot_idx).get_base_ptr(), stored_dst_rank_idx) :
                nullptr;
            if (dst_ptr != nullptr)
                // 笔记：内存语义路径——直接通过 TMA 异步写入对端显存窗口
                ptx::tma_store_1d(dst_ptr, tma_buffer.get_base_ptr(), tma_buffer.get_num_bytes<false>());
            ptx::tma_store_commit();
            __syncwarp();

            // Issue RDMA put
            // 笔记：编译期分支，纯 NVLink 场景下整个 RDMA 路径会被裁掉
            if constexpr (not kIsScaleupNVLink) {
                ptx::tma_store_wait<1>();
                __syncwarp();

                if (stored_dst_slot_idx >= 0 and dst_ptr == nullptr) {
                    // 笔记：消息语义路径——数据已先落入本地 send_buffer，由 GIN put 经网卡发往对端窗口
                    gin.put<team_t>(recv_buffer.get_token_buffer(stored_dst_slot_idx).get_base_ptr(),
                                    send_buffer_ptr, tma_buffer.get_num_bytes<false>(), stored_dst_rank_idx);
                }
                __syncwarp();
            }
```

主内核最后执行一次全体 `comm::gpu_barrier`，确保所有 NVLink 直写与 RDMA 写入均已在对端落定，随后调用 `cudaTriggerProgrammaticLaunchCompletion()`（PDL，Programmatic Dependent Launch）提前触发后续的 `dispatch_copy_epilogue_impl`，并清零本轮发送计数器。

**收尾整理与跨机 hybrid 扩展。** `dispatch_copy_epilogue_impl` 在 `cudaGridDependencySynchronize()` 处等待主内核数据可见后，依据 `psum` 前缀和遍历各源 rank 分段的有效槽位，将数据紧凑写出为接收张量（在展开模式 `kDoExpand` 下，还会按专家前缀和将同一 token 展开拷贝到其命中的每个本地专家段中，并把展开后的位置写回 `recv_src_metadata` 供 combine 回收）。对于跨机多节点场景，DeepEP 使用对称结构的 `hybrid_dispatch_impl`（`deep_ep/include/deep_ep/impls/hybrid_dispatch.cuh`）：它将数据面进一步拆为 `scaleout warps` 与 `forward warps`，token 先沿同 rail 跨机发往目标节点的代理 rank（每个目标节点只传一次，避免同一 token 经跨机链路重复发送给同节点的多张卡），再由目标节点内的 `forward warps` 经高速 NVLink 转发至最终 GPU。

至此，`dispatch` 如何将动态计数、槽位分配、路径分流与输出整理串成流水线已经清晰。代码中反复出现的 `NCCLGin` 究竟如何判定可达性、管理 QP 共享并完成全 GPU 同步？下一节展开这层设备侧封装。

### 2.5 设备侧 GIN 封装：Team 判定与两条数据路径

上一节在搬运路径中调用了 `NCCLGin::get_sym_ptr`、`put`、`put_value` 与 `comm::gpu_barrier`。本节聚焦这层薄而关键的设备侧封装（`deep_ep/include/deep_ep/common/handle.cuh` 与 `common/comm.cuh`），回答三个核心问题：NCCL 的三类 Team 如何映射物理拓扑并缩减跨机连接数？`NCCLGin` 如何对外屏蔽 LSA 内存语义与 GIN 消息语义的差异？以及多个 warp 如何共享有限的 QP 并在无 CPU 介入的情况下完成全局 barrier？

**1. 三类 Team 视图与 Rail-Optimized 拓扑映射**

NCCL 在 `ncclDevComm_t` 中预定义了三个通信子集（Team），分别对应三种物理范围：

- **World Team**：通信组内的全体 rank。
- **LSA Team**：同一 P2P / NVLink 可达域内的 rank 集合（通常对应单台节点内的多张 GPU）。
- **Rail Team**：从每个 LSA 域中取出相同 local rank 编号组成的跨节点集合，与 LSA Team 逻辑正交，stride 等于 LSA 域大小。

以「2 个节点 × 每节点 8 卡」为例：LSA 域是 `{0..7}` 与 `{8..15}`，而 Rail 0 是 `{0, 8}`、Rail 1 是 `{1, 9}`，依此类推。这正对应大规模智算集群常见的 **Rail-Optimized** 组网——每个节点的第 `i` 号 GPU 连接同一平面的 Leaf 交换机，同号 GPU 跨节点通信只需单跳 Leaf，避免穿越顶层 Spine。正因如此，DeepEP 在 hybrid 模式下将 GIN 连接类型设为 `RAIL`（见 2.2 节），跨机建链数从「对每个远端 GPU 各建一条」缩减为「对每个远端节点仅建一条」，大幅降低了大规模 EP 集群的 QP 与内存开销。

**2. `NCCLGin`：统一寻址基准与双路径自动分流**

`NCCLGin` 在内核线程构造时缓存三类 Team、底层 `ncclGin` 句柄以及本 rank 的窗口映射基址 `lsa_base_ptr`（`handle.cuh`）。它本身不实现网络协议，而是为上层内核提供一套「优先走内存语义，不可达时自动回退到 GIN 消息语义」的统一接口：

- **可达性判定与 LSA 指针换算**：`is_nvlink_accessible` 按模板传入的 Team 类型做编译期/轻量区间判定（LSA Team 恒为可达；World Team 判断目标是否落在本节点区间内；Rail Team 仅自身可达）。当目标可达时，`get_sym_ptr` 利用相对 `lsa_base_ptr` 的偏移调用 `ncclGetLsaPointer` 算出对端窗口在**本进程虚拟地址空间**中的映射指针。此后 GPU 发起的 TMA store 或原子指令，由硬件地址转换与 NVLink 控制器直接完成对端显存读写，全程不经过网卡、WQE 或 doorbell。
- **GIN 消息路径回退**：当目标跨节点（`get_sym_ptr` 返回 `nullptr`）时，调用统一转为 `ncclGin` 的消息语义接口，参数不再是裸指针，而是「窗口句柄 + 相对 `lsa_base_ptr` 的字节偏移 + 目标 rank」。

下表汇总 `NCCLGin` 核心封装方法在两种路径下的底层映射：

| 封装方法 | 面向场景 | 同 NVLink 域（内存语义） | 跨节点（GIN 消息语义） |
|---------|---------|------------------------|----------------------|
| `get_sym_ptr` | 地址查询与选路 | 返回对端 LSA 窗口指针 | 返回 `nullptr`，触发上层走 RDMA |
| `put` / `get` | 大块数据搬运（token、Engram 表） | 上层直接用 TMA 读写，不调用此项 | `ncclGin::put` / `get`（窗口 + 偏移） |
| `put_value` | 轻量标量同步（notify 计数） | `ptx::st_relaxed_sys` 直接写对端 | `ncclGin::putValue` 经网卡写入 |
| `red_add_rel` | 跨卡原子累加信号 | `ptx::red_add_rel_gpu/sys` | `ncclGin::signal` 远端信号累加 |
| `flush` / `signal` / `wait` | 同步与在途刷空 | — | 直接映射 `ncclGin` 同名方法 |

**3. QP 池解耦共享与无 CPU 参与的 `gpu_barrier`**

为了同时支撑大量并发 warp 与受限的硬件网卡 QP 配额，DeepEP 通过 `comm::get_qp_mode`（`deep_ep/include/deep_ep/common/comm.cuh`）将 warp 通道与 QP 解耦：

- **控制面隔离**：`notify warp` 固定独占或使用 QP 0，避免控制面计数与数据面大包争抢队列。
- **数据面按比例弹性分配**：若当前启动的 SM 数不超过剩余可用 QP 数，则每颗 SM 独享若干 QP（采用 CTA 级共享，减少跨 SM 锁竞争）；若 SM 数大于可用 QP 数，则所有 SM 轮询共享整个可用 QP 池（采用 GPU 级共享）。

内核前后的跨卡同步同样完全在设备侧完成，不依赖 CPU 介入。`comm::gpu_barrier`（`comm.cuh`）根据通信域组合执行四步操作：

1. **刷空在途传输**：先提交并等待本地在途 TMA store 完成，再由各 warp 并行 `flush` 全部活跃 QP；若处于混合 NVLink 与 RDMA 的 World 域，额外执行一次系统级内存屏障（`fence_acq_rel_sys`），确保此前 NVLink 写操作对所有设备可见。
2. **跨 SM 汇合**：通过 cooperative grid sync 确保本卡所有 SM 均已完成发送与刷空。
3. **跨卡发信号与轮询**：NVLink 域内通过向各 peer 信号位执行系统级原子加并按相位轮询完成同步；跨节点 GIN 域则由 SM 0 向各 peer 发送 `ncclGin_SignalInc` 信号，随后以 `acquire` 语义轮询本地信号表直至达到期望计数（带超时防挂死检查，见 3.4 节）。在同时存在 scaleup 与 scaleout 的 hybrid 模式下，SM 0 负责 scaleup barrier，其余 SM 并行执行 scaleout barrier，进一步压缩同步耗时。
4. **退出前二次汇合**：确保所有 SM 在确认全网数据就绪后再进入下一阶段。

至此，设备侧的选路、QP 调度与跨卡同步机制已全部厘清。dispatch 顺利把 token 送达目标专家并留下了布局元数据，下一步专家计算完成后，如何把结果准确送回源 rank 并做归约？下一节拆解 combine 与 `EPHandle`。

### 2.6 combine 与 `EPHandle`：布局信息如何跨两次调用传递

前两节完成了「token 从源 rank 发散到目标专家」的 dispatch 路径。专家 GEMM 计算完成后，必须执行逆向的 combine：把分散在各卡上的专家输出按原始路由送回各自源 rank，并按 top-k 权重（以及可选 bias）汇总归约。如果让 combine 重新扫描路由表并推导布局，不仅产生重复开销，而且原子分配的非确定性也会导致两次映射对不上。本节回答两个核心问题：`EPHandle` 如何将 dispatch 的动态布局固化并传递给 combine？combine 内核又如何在单机与跨机场景下压缩回传带宽？

**1. `EPHandle`：与通信资源解耦的布局快照**

`EPHandle`（定义于 `deep_ep/buffers/elastic.py`）由 `dispatch` 构造并返回，随后作为必填参数传给 `combine`。它在设计上有一个清晰的边界：**只保存单次路由产生的布局与元数据快照，不持有任何通信资源句柄**（`dev_comm` 与 `window` 始终归属 `ElasticBuffer` 复用），因此可以安全地在多次调用间传递甚至缓存。下表列出 `EPHandle` 的核心字段及其在 combine 中的作用：

| 核心字段 | 含义 | 在 combine / 缓存 dispatch 中的作用 |
|---------|------|-----------------------------------|
| `topk_idx` | dispatch 时的 top-k 专家路由副本 | 确定回传目标 rank 与接收端归约掩码 |
| `recv_src_metadata` | 每条接收 token 对应的「源 token 全局编号、源 rank/槽位及展开后位置」 | combine 反向寻址的核心映射表 |
| `psum_num_recv_tokens_per_scaleup_rank` | 各源 rank 接收量的前缀和（末项为总接收 token 数） | 在无 CPU 同步模式下，供 combine 直接从 GPU 读取实际 token 数 |
| `dst_buffer_slot_idx` | dispatch 分配的目标槽位编码 | 作为缓存 handle 传回下一次 dispatch 时直接复用槽位，跳过原子分配 |
| `num_sms` | dispatch 使用的 SM 数 | combine 默认沿用相同 SM 配置 |
| `token_metadata_at_forward` / `channel_linked_list` | hybrid 模式记录的跨机转发链表 | 供 `hybrid_combine` 按原转发通道逆向汇聚 |

**2. combine 的两阶段对称结构与局部预归约**

与 dispatch 的「主内核 + copy epilogue」对称，combine 在设备侧同样拆为两步，并通过 PDL 衔接：

- **主内核 `combine_impl`（`deep_ep/include/deep_ep/impls/combine.cuh`）**：各 warp 均分本卡的接收 token，从 `recv_src_metadata` 中还原出该 token 的源 rank 与源位置。这里包含一项关键的流量优化：在展开布局（每个命中的本地专家各持有一份输出）且允许提前归约（`kAllowMultipleReduction`）时，如果同一个 token 在**本 rank 命中了多个本地专家**，warp 会先在共享内存中将这几份本地专家输出**局部预归约成一份向量**再发回源 rank，直接省去重复传输；若不允许提前归约（例如需要逐专家保留未归约输出），则按展开模式逐路回传。发送路径依然复用 `NCCLGin::is_nvlink_accessible` 分流——同 NVLink 域直接 TMA 写入源 rank 接收缓冲区，跨节点则先落本地 send buffer 再调 `gin.put` 经 RDMA 回传。
- **收尾内核 `combine_reduce_epilogue_impl`（`deep_ep/include/deep_ep/impls/combine_reduce_epilogue.cuh`）**：在主内核末尾 `gpu_barrier` 确认所有回传片段到达后，由 PDL 触发执行。它按 `topk_idx` 从接收缓冲区的对应段中收集同一 token 来自不同 rank（或不同 top-k）的片段，执行最终向量累加归约，同时支持融合叠加两个可选残差项（`bias_0` / `bias_1`），并将归约结果与 top-k 权重写回输出张量。

在跨机多节点的 **hybrid 模式（`deep_ep/include/deep_ep/impls/hybrid_combine.cuh`）** 中，这种“先局部归约、再跨机传输”的思想进一步延伸到了节点边界：内核将 warp 分为 `scaleup warps` 与 `forward warps`，先借助 dispatch 留下的 `channel_linked_list` 在节点内通过高带宽 NVLink 将各卡专家输出汇聚到对应 rail 槽位并做预归约，再由 `forward warps` 沿 rail 跨机发回源节点。这样每个 token 在低带宽的跨机 RDMA 链路上最多只需传输一次，显著降低跨机流量。

**3. 缓存 handle 复用（`cached_mode`）**

将第一次 dispatch 返回的 `EPHandle` 作为 `handle=` 参数再次传给下一次 `dispatch` 时，`ElasticBuffer` 会自动进入缓存模式：直接复用 `handle` 中的 `topk_idx`、前缀和与 `dst_buffer_slot_idx`，强制关闭 `do_cpu_sync`，并在内核侧触发编译期分支 `kReuseSlotIndices`——跳过原子槽位分配与重复布局统计，直接把新数据写到上一轮固定的槽位中。对于推理 decode 阶段或配合确定性排序（`EPHandle.deterministic_sort`）回放固定路由的场景，这一机制能够彻底消除每轮的布局计算与 CPU 同步开销。

至此，dispatch 与 combine 的完整调用链已经闭环。接下来回到 2.2 节第 3 步留下的设计问题：底层承载所有对称通信窗口的 `symmetric::alloc`，为什么需要三种不同的内存实现？

### 2.7 对称内存的三种实现

2.2 节初始化期提到，`NCCLSymmetricMemoryContext` 会调用 `symmetric::alloc` 申请对称内存，再将其整体注册为 `ncclWindow_t`。本节回扣这一伏笔（以及 2.1 节中「启用 CPU 段时强制新建 communicator」的规则），说明为什么单一的显存分配不够用、三种实现各自解决什么问题，以及它们向 NCCL 交付的统一契约。

核心入口在 `csrc/kernels/backend/symmetric.hpp` 的 `symmetric::alloc`，它根据是否配置了 CPU 弹性内存段（`num_cpu_bytes > 0`）以及是否开启 hybrid 模式，在三种实现间自动选择：

| 实现类 | 虚拟地址空间布局（连续且 2 MB 对齐） | 适用场景 |
|-------|-----------------------------------|---------|
| `GPUSymmetricMemory` | 纯 GPU 显存（封装 `ncclMemAlloc`） | 默认路径，全部通信缓冲区驻留 HBM |
| `ElasticSymmetricMemory` | `[GPU 显存段] + [本卡 NUMA 本地 CPU 内存段]` | 显存容量受限或需要挂载只读大表（如 Engram）时的弹性扩容 |
| `HybridElasticSymmetricMemory` | `[GPU 显存段] + [同节点 rank 0..N-1 各自的 CPU 段]` | hybrid 模式下，让同节点各卡均可经统一窗口访问节点内所有 CPU 内存段 |

理解这三种实现需要把握三个关键设计点：

1. **CPU 段的定位是容量扩容，而非热路径传输**：GPU 与网卡同样可以通过注册后的虚拟地址对 NUMA 本地主存发起 DMA 读写，这并不改变「由 GPU 内核发起通信」的执行模型；但由于主机内存带宽远低于 HBM，CPU 段主要用于承载显存放不下的大缓冲区、显存不均衡的 EP 场景或 1.3 节提到的 Engram 只读查找表，而不承载对延迟敏感的热路径 token。
2. **用 CUDA 虚拟内存管理拼接异构物理页**：后两种实现利用 CUDA Driver API 的虚拟内存管理机制（保留一段连续虚拟地址空间 → 分别创建 GPU 显存与 CPU 内存物理句柄并映射至同一 VA 区间 → 开启 GPUDirect RDMA 访问属性），把物理上分离的显存与内存封装成一块对 NCCL 透明的连续地址块。在 `HybridElasticSymmetricMemory` 中，同节点各进程还会将各自 CPU 段导出为 POSIX 文件描述符（`(pid, fd)`），经 Python `all_gather_object` 交换后借助 Linux `pidfd_getfd` 与 `cuMemImportFromShareableHandle` 导入并顺序映射到同一段连续 VA 尾部。
3. **面向 NCCL 的统一契约与隔离策略**：三种实现共同保证产出「连续且 2 MB 对齐」的虚拟地址区间，供 `ncclCommWindowRegister` 一次性注册。需要明确的是，各 rank 本地保留的虚拟基址并不需要彼此相等，跨卡的统一对称 VA 视图是由 NCCL 在窗口注册阶段建立、并由 `ncclGetLsaDevicePointer` / `ncclGetLsaPointer` 按 peer 换算完成的。此外，一旦启用了 CPU 弹性段，DeepEP 会设置 `NCCL_ELASTIC_BUFFER_REGISTER`（必要时调整 `NCCL_WIN_STRIDE`）以告知 NCCL 适配超出单卡显存的窗口注册，同时在 2.1 节中传入 `force_new_comm=True` 强制新建独立 communicator，避免与 PyTorch 默认通信器产生状态干扰。

到这里，V2 基于 NCCL 对称内存与 GIN 的完整架构已全部拆解完毕。作为第二章的收尾，下一节回头对照 V1 的 NVSHMEM 后端，总结两代架构演进的本质区别。

### 2.8 两代后端：从 NVSHMEM 到 NCCL Gin

前面七节完整追踪了 V2 的主路径。本节回扣 1.4 节与 1.5 节的对比，简明梳理 V1（`deep_ep/buffers/legacy.py`、`csrc/legacy/buffer.hpp`、`csrc/kernels/backend/nvshmem.cu`）的底层资源架构，从而更清晰地看到 V2 切换至 NCCL Gin 后在系统复杂度与能力边界上的真实变化。

V1 全程不持有 `ncclComm_t`，而是采用「机内与跨机完全割裂」的双轨资源体系：

- **机内路径（CUDA IPC）**：在 `Buffer.__init__` 期间，各 rank 通过 `torch.distributed` 交换设备 ID 与内存句柄，C++ 侧通过 `cudaIpcOpenMemHandle`（在多节点 NVLink 域 `allow_mnnvl` 下则使用 `CUmemFabricHandle`）把同域对端显存直接映射到本地，用于机内 P2P 搬运。
- **跨机路径（NVSHMEM + IBGDA）**：Python 侧在初始化前通过进程级环境变量（启用 `NVSHMEM_IB_ENABLE_IBGDA=1`、配置每 PE 的 RC QP 数量、队列深度与 team 上限等）驱动 `nvshmem::init` 建立独立的 PE 通信域与对称堆，并在低延迟模式下按机内卡数步长切分跨节点子 team；内核中则直接引入 NVSHMEM 的 `non_abi` 内部头文件手写 WQE 与网卡门铃操作（见 1.5 节）。

V2 彻底移除了 `ElasticBuffer` 路径上对 NVSHMEM 与 CUDA IPC 的独立管理，将机内、跨机与控制面全部收敛到 NCCL 之上。下表总结两代后端的架构变化：

| 维度 | V1（`Buffer`） | V2（`ElasticBuffer`） |
|------|---------------|----------------------|
| 机内（NVLink 域） | CUDA IPC / `CUmemFabricHandle` 共享内存 | NCCL 对称内存窗口 + LSA 指针 + TMA store |
| 跨机（RDMA） | NVSHMEM 对称堆 + IBGDA（仓库内维护设备侧驱动逻辑） | NCCL 对称内存窗口 + GIN 设备 API（`gin.put` / `get`） |
| 进程间控制面 | 独立交换 IPC handles 与 NVSHMEM unique ID | 默认复用 PyTorch 已有 NCCL communicator |
| 资源配置与运维 | 环境变量隐式配置，需单独部署 NVSHMEM / GDRCopy | 结构体声明式申请 `ncclDevComm`，仅依赖 NCCL 2.30.4+ |
| 能力边界取舍 | 支持零 SM 占用的纯 RDMA 低延迟接收 hook | 扩展上限提升至 EP2048，但不再提供零 SM 占用的 RDMA 低延迟 EP |

从架构视角看，V2 的核心收益是**消除了重复的基础设施层**：不再为了 MoE 通信单独维护第二套通信域、第二套内存抽象与易碎的底层网卡门铃代码，而是把这些通用能力下沉给 NCCL，让 DeepEP 自身更纯粹地聚焦于 MoE 路由布局与内核调度。代价则是 V1 中面向推理 decode 的零 SM 占用纯 RDMA 低延迟路径并未在 V2 中等价保留。

至此第二章的全链路拆解闭合：初始化期一次性准备好 communicator、设备上下文、对称内存与窗口；调用期经由 Python 参数整理、C++ 启动器与 JIT 编译进入 GPU 内核，在单一执行流内完成动态计数、双路径分流、反向归约与无 CPU 同步。第三章跳出调用链细节，从系统设计视角提炼 DeepEP 性能优势的来源、各场景取舍以及后续精读源码的路线。

---

## 三、设计要点与源码阅读路径

第二章沿着「初始化 → 调用 → 内核 → 封装 → 后端」走完了完整的代码骨架。本章不再追踪具体调用，而是站在架构设计的高度回答三个问题：DeepEP 在 MoE 通信中究竟省掉了哪些开销？它的核心抽象（定制内核、多粒度重叠、低延迟取舍与工程保障）是如何相互配合的？如果要带着这套框架自己深入仓库源码，应该按什么顺序阅读？

### 3.0 性能来源总账：DeepEP 在 MoE 通信里省掉了什么

DeepEP 的高吞吐与低延迟并非来自某一项孤立的底层技巧，而是源于一条贯穿全栈的设计原则：**尽可能把布局计算、地址分配、路径选择与数据搬运保留在同一条 GPU 执行流内，消除一切不必要的 Host 往返、全局串行等待与跨机重复流量**。下表将第二章拆解出的各项核心机制汇总成一张性能来源总账，列出每一项所消除的开销与对应源码位置：

| 核心机制 | 消除的传统开销 | 关键源码位置 |
|---------|--------------|------------|
| 内核内现算布局（notify warps + 前缀和） | Host 侧统计收发量及每步必须的 CPU-GPU 同步 | `impls/dispatch.cuh` |
| 按源 rank 分段 + 本地原子取槽 | 发送端必须等待全局前缀和算完才能发数据的串行依赖 | `impls/dispatch.cuh`、`common/layout.cuh` |
| 同一内核按拓扑自动分流（LSA vs GIN） | 机内流量绕道网卡，或跨机与机内流量争抢同一路径 | `impls/dispatch.cuh`、`common/handle.cuh` |
| 主内核 + PDL + epilogue 两阶段落位 | 两次内核间的串行排空等待，以及按最大容量搬运空槽位的浪费 | `impls/dispatch.cuh`、`impls/dispatch_copy_epilogue.cuh` |
| 局部预归约与 hybrid 跨机两级转发/归约 | 同一 token 在跨机 RDMA 链路上向同节点多卡重复传输 | `impls/hybrid_dispatch.cuh`、`impls/combine.cuh`、`impls/hybrid_combine.cuh` |
| `EPHandle` 缓存复用（`cached_mode`） | 固定路由或 decode 场景下每轮重复的原子分配、布局统计与 CPU 同步 | `buffers/elastic.py`、`impls/dispatch.cuh` |

需要特别指出的是，上述机制彼此协同依赖，单看其中任意一项都无法发挥全部效果。例如，单纯把 token 路由统计搬到 GPU 上（notify warps）并不足以提速——如果发送端仍要等待统计汇总后才能获取目标地址，通信就会被阻塞在统计之后；正是因为接收缓冲区按源 rank 预留了定长分段，dispatch warps 才能通过本地原子取槽直接拿到最终写入地址，从而与 notify warps 并发执行，让「路由解析 → 取槽 → TMA / GIN 发送」在无中间表落地的条件下一次走通。下面四节分别拆解这几条核心设计主线。

### 3.1 面向不规则 all-to-all 的定制内核

总账中最底层的一项决策，是放弃复用 `ncclAlltoAll` 这类等量规整集合操作，转而编写面向 MoE 动态路由的定制内核。这一决策在代码架构上沉淀为三项关键抽象：

1. **布局计算内联化**：由每个 block 内少量的 `notify warps` 在共享内存中完成逐 token 统计与同 rank 去重，通过 GIN 交换计数并产出前缀和（V2 体现为 `psum_num_recv_tokens_per_*`，V1 体现为 `rank_prefix_matrix` / `channel_prefix_matrix`），彻底消除 Host 侧预排表。
2. **Warp 级通道化并行**：相比 V1 以整颗 SM/block 绑定通信通道，V2 将调度粒度细化到 warp（每个 dispatch warp 作为独立通道并按 `get_qp_mode` 共享 QP 池），既允许控制面 notify 与数据面搬运在同一 SM 内并行，也让通道数与 SM/QP 数量彻底解耦。
3. **数据与布局解耦**：接收缓冲区采用定长分段槽位承载原始数据，源 token 映射单独记入 `recv_src_metadata` 并封装进 `EPHandle`，使得主搬运逻辑不必关心最终按 expert 展开或归约的张量形态，同时也为 combine 反向寻址与缓存复用打下基础。

正是因为通信逻辑直接进入 GPU 内核且粒度细化到 warp，DeepEP 才得以突破传统集合通信的粗粒度边界，实现多层次的计算-通信重叠。

### 3.2 内核级通信带来的重叠

传统集合通信通常以独立内核或独立流任务的形式存在，计算与通信往往只能在整层算子之间做粗粒度重叠。DeepEP 借助设备侧 GIN 与 CUDA 硬件特性，将重叠能力扩展到了三个逐级放大的层次：

1. **Warp / Token 级微流水线重叠**：在单个 dispatch/combine 内核内部，由于 `gin.put` 由 GPU 线程直接发起且异步执行，省去了「内核结束 → Host 代理线程提交 → 网卡发送」的往返延迟；每个 warp 在为下一个 token 执行 TMA 共享内存装载的同时，前一个 token 的 TMA store 或 RDMA 写已在后台并行推进，最后由纯 GPU 侧的 `gpu_barrier` 统一确认到达。
2. **内核间 PDL 衔接重叠**：主搬运内核与收尾整理内核（`dispatch_copy_epilogue` / `combine_reduce_epilogue`）之间并非硬性串行排空，而是借助 Hopper/Blackwell 支持的 **PDL（Programmatic Dependent Launch）** 机制——主内核末尾触发完成信号后，收尾内核得以提前启动并完成前期准备，在 `cudaGridDependencySynchronize()` 处等待主内核数据可见即可立即开始整理，压缩内核切换空转时间。
3. **流级异步通信-计算重叠**：面向外部 PyTorch 模型，DeepEP 通过 `async_with_compute_stream` 与返回的 `EventOverlap` 对象（`deep_ep/buffers/elastic.py`）将通信内核与专家计算或注意力计算解耦到不同 CUDA Stream；上层只需在真正消费接收张量之前调用 `event.current_stream_wait()`，即可将网络传输时间隐藏在相邻层的计算之后。

不过，高吞吐训练依赖大 batch 来摊薄开销，而推理 decode 阶段的 batch 极小，通信延迟与 SM 占用会立刻暴露为端到端时延瓶颈。下一节看 DeepEP 如何针对推理低延迟场景做出专门取舍。

### 3.3 面向推理的低延迟设计

在推理 decode 阶段，单步处理的 token 数量极少，网络带宽远未打满，真正决定延迟的是内核启动、多层转发、CPU 同步以及 SM 算力抢占带来的固定开销。V1 为此单独提供了 `low_latency_dispatch` / `low_latency_combine` 接口（`deep_ep/buffers/legacy.py`），集中体现了四项面向极低延迟的工程取舍：

- **纯 RDMA 直达，跳过机内转发**：即使在跨机场景下也让所有 rank 直接经 RDMA/IBGDA 互访，不经过 NVLink 二次中转，牺牲部分吞吐换取最低端到端跳数与延迟。
- **固定缓冲 + 零 CPU 同步（兼容 CUDA Graph）**：按最大可能 token 数预先固定分配接收区，全程不向 CPU 回传接收计数，确保整个 decode 通信链路能够被完整捕获进 CUDA Graph。
- **零 SM 占用的接收 hook**：启用 `return_recv_hook=True` 后，发送内核只管向网卡提交 RDMA 请求并立即退出，不滞留 SM 等待对端到达；调用方先执行其他计算，直到真正需要接收数据时再触发轻量 hook 检查到达，实现通信期间零 SM 占用。
- **通信内联量化与慢节点诊断**：支持通信路径内直接启用 FP8 量化压缩传输体积，并提供 `*_wait_recv_cost_stats` 统计各卡等待耗时，便于在线定位网络抖动或慢节点。

V2 为了简化生态与维护成本，将高吞吐与低延迟接口统一收敛为 `ElasticBuffer`，通过 `async_with_compute_stream`、`do_cpu_sync=False` 与缓存 `EPHandle` 来满足大部分低延迟与异步重叠诉求。但在选型时必须明确一个架构边界：**V2 不再提供 V1 那种零 SM 占用的纯 RDMA 低延迟 EP 路径**（`README.md`）。对 decode 阶段极致尾延迟与零 SM 占用有强诉求的场景，仍需参考 V1 的低延迟内核实现（`csrc/kernels/legacy/internode_ll.cu`）。

除了针对不同场景的路径取舍，仓库中还有几项贯穿全库、提升大规模集群可用性的共性工程设计，下一节做集中归纳。

### 3.4 工程细节

在把算法落地到千卡级生产集群时，有四项相对独立但直接影响稳定性与端到端性能的工程机制贯穿于 V1/V2 之中：

- **布局缓存复用**：通过将首次 dispatch 产出的 `EPHandle` 传回后续调用（`buffers/elastic.py`），内核走 `kReuseSlotIndices` 编译期路径跳过原子取槽、重算布局与 CPU 同步，适合推理 decode 与确定性回放。
- **专家粒度对齐（`expert_alignment`）**：在 notify 归约阶段将每个本地专家的接收 token 数向上对齐到指定倍数（如 16/64/128），使展开后的接收张量天然满足后续分组 GEMM（Grouped GEMM）的硬件分块与访存对齐要求，避免额外拷贝补齐。
- **在线 rank 动态屏蔽**：V1 低延迟路径提供 `low_latency_update_mask_buffer`（`buffers/legacy.py`），允许在不重建整个通信域的前提下动态屏蔽故障 rank，服务于在线推理的快速故障隔离。
- **设备侧超时自检与防挂死**：分布式设备侧内核一旦某张卡掉队极易静默挂死且极难排查。DeepEP 将超时时长（默认 `num_gpu_timeout_secs=100`）经 Host 换算为 GPU 时钟周期数并作为编译期模板参数 `kNumTimeoutCycles` 传入内核；所有关键轮询等待（notify 汇合、计数接收、`gpu_barrier`）均统一经 `comm::timeout_while`（`common/comm.cuh`）包裹，超时后打印 rank、当前状态与期望值等诊断现场，随后触发 `ptx::trap()` 主动中止内核，避免整群任务无日志卡死。

至此，DeepEP 从问题背景、完整调用链到核心设计取舍的全景图已经构建完成。最后一节给出按模块递进的源码阅读路线，方便读者按需回到仓库自行深入细节。

### 3.5 建议的源码阅读路径

带着本文建立的架构框架回到 `DeepEP` 仓库自行探索具体实现时，建议按照第二章的调用链顺序由外向内逐层推进——先走通 V2 主路径，最后再按需对照 V1。下表给出七步推荐阅读顺序与每一步的核心关注点：

| 顺序 | 建议阅读文件 | 核心关注点 |
|------|------------|-----------|
| 1 | `tests/elastic/test_ep.py`、`deep_ep/buffers/elastic.py` | 上层调用范式、`ElasticBuffer` 参数整理与 `EPHandle` 字段定义 |
| 2 | `deep_ep/utils/comm.py`、`csrc/kernels/backend/nccl.cu` | communicator 复用/自建分支、`NCCLSymmetricMemoryContext` 初始化四步 |
| 3 | `csrc/kernels/backend/symmetric.hpp` | `symmetric::alloc` 如何用纯显存或 CUDA 虚拟内存管理构造统一对称窗口 |
| 4 | `csrc/elastic/buffer.hpp`、`csrc/kernels/elastic/dispatch.hpp`、`csrc/jit/compiler.hpp` | Host 启动器如何组装 `Args` 并执行 JIT 的 generate / build / launch |
| 5 | `deep_ep/include/deep_ep/common/handle.cuh`、`comm.cuh`、`layout.cuh` | `NCCLGin` 选路封装、Team 判定、QP 分配、`gpu_barrier` 与缓冲区槽位布局 |
| 6 | `deep_ep/include/deep_ep/impls/dispatch.cuh`、`dispatch_copy_epilogue.cuh`、`combine.cuh`（及 `hybrid_*.cuh`） | 两阶段落位、warp 并发分工、NVLink/RDMA 分流与 hybrid 跨机两级转发/归约 |
| 7 | `deep_ep/buffers/legacy.py`、`csrc/legacy/buffer.hpp`、`csrc/kernels/legacy/internode_ll.cu` | V1 的 CUDA IPC + NVSHMEM 初始化，以及零 SM 占用的低延迟内核实现（对照用） |

如果时间有限，只想快速抓住最核心的通信实现，可以直接聚焦第 2、5、6 步：它们分别对应「NCCL 底层能力接入」「设备侧抽象封装」与「MoE 定制内核主体」。

---

## 参考资料

- DeepEP 官方源码仓库：[github.com/deepseek-ai/DeepEP](https://github.com/deepseek-ai/DeepEP)（本笔记基于 v2.1.0）
- DeepEP V1 legacy 文档：官方仓库 `docs/legacy.md`（NVSHMEM 时代的接口、性能数据与示例）
- NCCL 官方源码仓库：[github.com/NVIDIA/nccl](https://github.com/NVIDIA/nccl)（本笔记对照 master 分支；device API 声明见 `src/nccl.h.in`、`src/include/nccl_device/core.h`、`src/include/nccl_device/gin.h`）
- NCCL 设备 API 用户文档：`docs/userguide/source/usage/deviceapi.rst`（GIN、LSA、Team 定义）、`docs/userguide/source/api/device_setup.rst`（`ncclDevCommRequirements_t` 各字段）
- NCCL 对称内存与 GIN 设计文档：`docs/contrib/GIN/NCCL_Gin_and_Symmetric_Memory/NCCL_Gin_and_Symmetric_Memory.md`（LSA 定义、窗口注册与统一 VA 视图）
- [《NCCL 源码学习笔记》](/notes/nccl-source-study/)：communicator 初始化、设备侧 context、GIN 后端与 QP 参数传递

---

*声明：本文是作者学习 DeepEP 源码过程中的整理笔记，内容基于 DeepEP v2.1.0 与 NCCL master 分支源码核实。如发现表述不准确或遗漏之处，欢迎通过邮件联系指正。*
