---
title: "【未完成】DeepEP 源码学习笔记"
permalink: /notes/deepep-source-study/
date: 2026-12-30
category: "集合通信"
tags: ["DeepEP", "MoE", "Expert Parallel", "NCCL", "GIN", "对称内存", "NVSHMEM", "源码分析"]
description: "DeepEP 源码学习笔记（初稿）：从 MoE 的通信特征出发，沿 Python 入口、C++ runtime、JIT 编译到 GPU 内核逐级拆解调用链，说明 DeepEP 如何复用 NCCL 的通信器、对称内存与 GIN 后端完成不规则 all-to-all。"
published: true
---

本文是《[NCCL 源码学习笔记](/notes/nccl-source-study/)》的姊妹篇。NCCL 笔记讲的是通用集合通信库如何建网、如何调度、以及 GIN 与对称内存这些底层能力的机制；本文讲的是**一个上层库如何把这些能力当作接口使用**，去解决 NCCL 的集合操作本身不擅长的问题。前者回答「能力从哪来」，后者回答「能力被谁用、怎么用」，两篇合起来才是一条完整的链路。

承接这个视角往下看：读完 NCCL 笔记，读者应当已经对它如何建立通信域、如何探测拓扑并组织 Channel 与 Connector、如何把一次集合操作调度到设备端有了整体印象，也大致清楚它在整个 AI 软件栈中承担的角色。带着这份认知进入 DeepEP 的源码，门槛会低很多：它的代码体量与结构复杂度都远小于 NCCL，几乎不需要再补新的基础概念。但体量小并不意味着可以略读——正因为大量底层工作已经由 NCCL 承担，DeepEP 剩下的代码才更集中地暴露了它的设计选择，即如何用这些底层能力处理 MoE 场景下不规则、数据相关的通信。因此在阅读时不妨把节奏放慢：不必再为理解机制本身耗费精力，而是多问一句，这里为什么这样调用 NCCL、换一种组织方式会付出什么代价。

DeepEP 是 DeepSeek 开源的专家并行（Expert Parallelism, EP）通信库，全名 DeepEveryParallel（`README.md:3`）。它面向 MoE（Mixture of Experts，混合专家）模型训练与推理中的 token 分发与回收，提供高吞吐、低延迟的 all-to-all GPU 内核；all-to-all 指每个 rank 都向其余 rank 发送数据、同时从其余 rank 接收数据的通信模式，`README.md:3` 还说明该库另外提供 PP、CP、Engram 的实验性原语。

在真正进入 DeepEP 之前，有几个基础概念值得先重新温习一遍。最先要明确的是一个区分：一次通信是用普通访存指令完成的，还是作为一次网络传输提交给网卡完成的。NCCL 的设备侧能力正按这条界线分成两类。同一 P2P 可达域内的设备之间，取到对端地址后就能用普通的 load/store 指令读写，NCCL 把这类设备称为 LSA（Load/Store Accessible，`docs/userguide/source/usage/deviceapi.rst:13`）；跨节点的 RDMA 网络则必须由网卡转发，调用方提交的是一次传输请求而不是一条访存指令，这类能力称为 GIN（GPU-Initiated Networking，`docs/userguide/source/usage/deviceapi.rst:20`），指由 GPU 内核线程直接发起网络传输的设备侧 API。NCCL 的 GIN 设计文档把这条界线写得很直接：对称内存把分布式系统中的对端内存抽象进平坦虚拟地址空间，但「通信路径本身仍需要不同的语义」——NVLink/PCIe 点对点用普通内存语义即可，RDMA 横向扩展网络则需要 GIN 在设备侧发起「消息语义（message-semantic）」的网络传输。

内存语义（memory semantics，也称访存语义）的表现形式是一条 load 或 store 指令，没有独立的「提交」与「完成」步骤。地址本身就是目的地的标识；写入的可见性与先后顺序由指令的内存序（memory order）决定，而 PTX 的内存序通常由「语义」与「作用域」两个独立标注组合而成。DeepEP 发布计数时用的 `st.relaxed.sys` 就是这样一个组合。`relaxed` 是语义标注，表示这次存储不附带任何跨线程的排序约束，只保证写入本身是原子的：其他线程读到的要么是旧值、要么是新值，不会读到写了一半的中间态；如果要求「先把数据写好、再更新计数」这类先后关系，就必须额外插入 fence（内存屏障指令），或改用带 `release` 语义的存储。`sys` 是作用域标注，限定这次写入要让哪些观察者看到：`cta` 只覆盖同一线程块，`gpu` 覆盖同一张卡上的全部线程，`sys` 则覆盖整台机器，包括主机 CPU 与同一 NVLink/PCIe 互联域内的其他 GPU。因此「只保证对系统内可见、不提供排序」的准确含义是：这次写最终会被系统内任意设备观察到，但它不会顺带保证此前对其他地址的写入也已按程序顺序可见。至于这条 store 能否使用，只取决于两端是否处于同一 P2P 可达域——NCCL 以 `nvidia-smi topo -p2p p` 报告的 P2P 连通性判定，涵盖 NVLink 互连与部分 PCIe P2P 互连的设备（`docs/userguide/source/usage/deviceapi.rst:13-17`）。它的局限也来自这里：目标一旦在另一台机器，其显存并不在本进程地址空间内，load/store 无从表达。

消息语义（message semantics）的表现形式是「提交请求 → 网卡执行 → 完成通知」三段。调用方描述的是「把哪段本地数据写到对端窗口的哪个偏移、写到哪个 rank」，请求进入网卡的发送队列后由网卡异步执行，完成情况通过完成队列或信号回告。NCCL 的 GIN 设计文档在讲 put 实现时给出的正是这个过程：在 QP 的发送队列里分配一个 WQE 槽位、按 IB/RoCE 规范填好（`opcode=RDMA_WRITE`、远端地址、rkey/lkey、SGL）、最后写 doorbell 通知网卡取走（`docs/contrib/GIN/NCCL_Gin_and_Symmetric_Memory/NCCL_Gin_and_Symmetric_Memory.md:1113-1121`；这些填充内容属 GDAKI/DOCA 后端的实现细节，此处只取其操作模型）。因此消息语义的接口需要窗口句柄、窗口内偏移与目标 rank 三项信息（对应 2.5 节 `handle.cuh:183-196` 的 `gin.put`），而不是一个裸指针；它不受访存域限制，代价是请求队列与完成通知带来的额外延迟。

下表把两类语义的差别归纳成五行，读表时关注「目的地如何标识」与「完成如何得知」两行，它们决定了两套接口的参数形态。

| 维度 | 内存语义（LSA） | 消息语义（GIN） |
|------|----------------|----------------|
| 通信的表现形式 | 一条 load/store 指令 | 一次提交给网卡的传输请求 |
| 目的地如何标识 | 虚拟地址 | 窗口句柄 + 窗口内偏移 + 目标 rank |
| 适用范围 | 同 P2P 可达域（NVLink、部分 PCIe） | 跨节点 RDMA 网络 |
| 完成如何得知 | 由指令内存序与硬件一致性保证 | 完成队列或 signal 通知，需显式 flush 与等待 |
| DeepEP 中的体现 | `put_value` 直写、`get_sym_ptr` 直写（`handle.cuh:200-206`、`:64-92`） | `gin.put` / `gin.get`（`handle.cuh:183-196`、`:127-144`） |

DeepEP 在同一份内核里按目标 rank 是否可达选择其一，2.4 节 `dst_ptr != nullptr` 的分流与 2.5 节 `put_value` 的两条分支都由这张表决定。

全文分三章，下表列出各章关注的问题与读完应掌握的内容。

| 章节 | 关注的问题 | 读完应掌握 |
|------|-----------|-----------|
| 一、问题背景 | MoE 的通信与常规集合通信差在哪里、V1/V2 有什么区别 | 为什么 NCCL 的等量集合操作无法直接表达 MoE 通信；DeepEP 划分的三类场景及各自优化目标；V1 与 V2 在依赖和实现上的差异，以及本文以 V2 为主路径的原因 |
| 二、代码骨架 | 一次 `dispatch` 从 Python 调用到 GPU 内核经过了哪些层 | 一次调用经过的每一层及其职责：Python 参数整理、C++ 启动准备、JIT 生成与启动、内核三阶段、`EPHandle`；初始化期与调用期分别产出什么、被谁复用 |
| 三、设计要点 | 这些实现解决了什么工程问题 | 定制 all-to-all 内核如何应对动态布局；内核级 GIN 把通信与计算的重叠细化到什么粒度；低延迟路径做了哪些取舍；按调用链顺序阅读源码的路线 |

前置知识：第二章会反复使用 NCCL 的 `ncclDevComm`、`ncclWindow_t` 以及 Team、QP、TMA、SM 等概念，本文不解释其定义与内部机制，统一见《[NCCL 源码学习笔记](/notes/nccl-source-study/)》第四章。继续阅读前可以用这几个概念做一次自检：设备侧上下文、窗口注册、Team 的 rank 划分、warp 与 QP 的关系是否都能说清；有不熟悉的项，先回读该章再进入第二章。

---

## 一、问题背景：MoE 为什么需要专门的通信库

本章不进入代码，先说明三件事：MoE 的通信与稠密模型差在哪里，DeepEP 用什么思路处理这些差异，以及仓库中两代实现应当如何区分。第二章的调用链与第三章的设计取舍都以这三件事为前提。

### 1.1 稠密模型与 MoE 的通信差异

要理解 DeepEP 为什么存在，先看它处理的通信形态与稠密模型差在哪里。稠密模型训练里最有代表性的通信操作是 AllReduce：每个 GPU（对应一个 rank，即通信组内的进程编号）算一部分梯度，再做一次全局归约。这类数据流是对称且规整的：每个 rank 发出与接收的字节数相同，通信对象覆盖全体 rank，消息形状在初始化时就能确定。NCCL 的 Ring/Tree 算法、channel 切分与带宽模型，都是围绕这种规整模式设计的。

MoE 改变了通信的发起方式。MoE 层里每个 token（一个输入向量）由路由结果决定交给哪几个专家（如 top-2，即取权重最高的 2 个专家），专家分布在不同 GPU 上，于是产生两个阶段：

- **Dispatch（分发）**：本地这批 token 按各自的路由结果发往不同的目标 rank。token A 去 rank 1 的专家 3，token B 去 rank 5 的专家 7，去向逐 token 不同。
- **Combine（回收）**：专家算完后，结果送回 token 原来的 rank 做加权求和，是 dispatch 的逆向路由。

两类负载的差别可以按四个维度对照：

| 维度 | 稠密层（AllReduce） | MoE 层（dispatch/combine） |
|------|---------------------|----------------------------|
| 通信对象 | 全体 rank，模式固定 | 由每个 token 的 top-k 路由决定，目标逐 token 不同 |
| 单次数据量 | 各 rank 收发字节数相同 | 各 rank、各专家不均衡，随本步路由变化 |
| 形状何时可知 | 初始化或编译期 | 运行期，且每步都可能变化 |
| 优化目标 | 大消息下的带宽利用率 | 带宽与延迟并重，还要与专家 GEMM 重叠 |

前三个维度带来三个工程性质，也是通用集合操作难以处理的部分：

1. **数据量不均衡**：各 rank 发出的 token 数、各专家收到的 token 数随每步路由变化，可能相差数十倍。
2. **数据相关且稀疏**：谁发给谁、发多少取决于本步的 `topk_idx`，无法在初始化时固定。
3. **需要与计算深度重叠**：专家 GEMM（通用矩阵乘）很贵，通信必须尽量与它并行，否则直接拉低吞吐。

NCCL 确实提供 `ncclAlltoAll`，但它是等量规整的。头文件注释写明「每个设备向所有其他设备发送 `count` 个值，发往 rank j 的数据取自 `sendbuff+j*count`，从 rank i 收到的数据放在 `recvbuff+i*count`」（`src/nccl.h.in:534-541`，函数声明在 `:542-543`）。每个 (rank, peer) 对的量固定为 `count`、偏移固定为 `j*count`，无法表达 MoE 这种逐 token 变化、各对不等量的发送布局。DeepEP 因此没有复用集合操作，而是自己实现 all-to-all 内核。

### 1.2 DeepEP 的总体思路

在进入代码之前，先确定 DeepEP 的定位：它是一个**库**，不是新的通信运行时。它不自己实现网络协议，也不重写集合通信，而是把 MoE 的路由语义（逐 token、不均衡、动态）翻译成通信原语，补上 NCCL 集合操作无法表达的部分。理解这一点，后面所有分层才有依据。

从算法角度看，DeepEP 真正自研的部分只回答三个问题：**发给谁、发多少、放在哪**（布局），**用哪条路径搬**（选路），**什么时候算搬完**（到达保证）。这三件事都在 GPU 内核里完成。其余部分是把这套算法接到已有的传输与资源体系上：V2 接 NCCL 的 communicator、对称内存窗口与 GIN，V1 接 CUDA IPC 与 NVSHMEM。也就是说，DeepEP 依赖的并不是「NCCL 这个库」本身，而是「设备侧可编程的网络与内存访问能力」，这项能力由哪个库提供属于版本层面的选择（1.5 节）。

按这个分工，本节把 DeepEP 的代码分成三层。下表给出三层各自的位置与职责，读表时注意「实现位置」一列，它标出了哪些代码属于 DeepEP 自己：

| 层次 | 实现位置 | 负责什么 |
|------|---------|---------|
| 布局与调度 | `deep_ep/include/deep_ep/impls/*.cuh` 的自研内核 | 逐 token 路由、计数、前缀和、slot 分配、搬运、到达保证 |
| 传输原语 | NCCL 设备侧 API（V2）或 NVSHMEM（V1） | LSA 直写、GIN put/get、signal，以及按拓扑选路 |
| 资源与生命周期 | Python 接口、C++ runtime、NCCL 的 Host 侧 | communicator、对称内存窗口、devComm、QP 与 signal 配额 |

读表结论：只有第一层是 DeepEP 独有的算法，后两层是把它接到现有生态上的接口与资源管理。这三层不是「核心加兼容」的关系，而是语义层、传输层、资源层的分工，任何一层缺失都无法完成一次 dispatch。下面逐层说明。

第一层是布局与调度，全部在内核里完成。dispatch 与 combine 不调用 NCCL 的集合 API，而是把「每个 token 去哪个 rank、每个 rank 收多少」的计算放进内核——布局不由 Host 预先算好再传进来，而由 GPU 线程在搬运前现场统计。执行统计的是 **notify warp**：CUDA 以 warp 为调度单位，一个 warp 是 32 个线程，同一个 SM 上一起执行；dispatch 内核把每个 block 的 warp 分成两类角色，`warp_idx < kNumNotifyWarps` 的那几个（数量是 4，`csrc/kernels/elastic/dispatch.hpp:130`）叫 notify warp，只做计数、等待与通知，其余 warp 叫 dispatch warp，只做数据搬运（角色划分见 `deep_ep/include/deep_ep/impls/dispatch.cuh:79`、`:259`）。notify warp 用共享内存原子加逐 token 统计 rank 与 expert 计数，再经前缀和算出各段起始偏移（`dispatch.cuh:92-115`、`:232-257`），布局计算与数据搬运因此在同一内核内完成（2.4 节）。

第二层是传输原语。这一层把内核算出的「发给谁、发多少」变成实际的内存写或网络操作，V2 通过 NCCL 的设备侧 API 完成：`ncclGin` 的 put/get 接收「窗口句柄 + 偏移 + 目标 rank」三个参数（`deep_ep/include/deep_ep/common/handle.cuh:183-196`），不限定发送布局，正好适配逐 token 路由。communicator 与窗口的创建发生在第三层，这一层只负责使用它们。

传输原语有两条路径。目标 rank 与自己在同一 NVLink 域内时，对称内存窗口会为每个 peer 映射出一个本地可直接使用的地址，NCCL 文档称之为 **LSA 指针**。LSA 即 Load/Store Accessible，表示这段地址可以用普通的 load/store 指令访问，不必经过网卡；这些指针由 `ncclGetLsaDevicePointer` 取得（`csrc/kernels/backend/nccl.cu:141`、`:145-147`），Host 侧缓存在 `nvl_window_ptrs`，设备侧由 `get_sym_ptr` 按 peer 换算（`handle.cuh:64-92`）。

拿到这个指针后，内核用 **TMA store** 把数据写进对端窗口。TMA 是 Tensor Memory Accelerator，TMA store 指 `cp.async.bulk.global.shared::cta` 这条指令：把 shared memory 里已准备好的整块数据异步写到 global memory，这里的目标就是对端显存，封装在 `ptx::tma_store_1d`（`ptx.cuh:138-148`）。它是异步的，发出后要用 `tma_store_commit` 归成一组、再用 `tma_store_wait` 等待完成（`ptx.cuh:150-152`、`:114-117`）。

目标在另一台机器时改走 `gin.put`，由网卡转发（`dispatch.cuh:389-390`、`handle.cuh:183-196`）。两条路径由 `get_sym_ptr` 的返回值判定，2.4 与 2.5 节展开。

**第三层是资源与生命周期。** 这一层位于 Host 侧，只在初始化期执行一次。V2 在这里取得或新建 communicator（`deep_ep/utils/comm.py:42-75`），创建 `ncclDevComm`（`csrc/kernels/backend/nccl.cu:82-108`），注册对称内存窗口并取得 LSA 指针（`:134-147`），GIN 的 QP、signal 与连接也按 `reqs` 在这一步分配（`src/include/nccl_device/core.h:98-104`）。资源就绪后由内核反复复用，每次 `dispatch` 不再触碰控制面（2.2、2.3 节）。V1 的对应物是 CUDA IPC 与 NVSHMEM 的初始化、对称堆和 team（2.8 节）。

**Python 与 C/C++、CUDA 各自负责什么。** DeepEP 的策略参数几乎都来自模型配置——hidden 大小、专家数、top-k、SM 与 QP 数、是否 FP8——用 Python 表达最直接，也能与 PyTorch 的 tensor、流和事件配合。`ElasticBuffer` 承担的就是这层翻译：把路由语义整理成内核参数（`deep_ep/buffers/elastic.py:855-1033`），算出 SM 与 QP（`:928-929`），管理 `EPHandle` 的生命周期与缓存（2.6 节）。性能关键的部分下沉到 C/C++ 与 CUDA：C++ runtime（`csrc/elastic/buffer.hpp`）负责缓冲区校验、Host workspace 清理与内核启动，CUDA 代码负责实际搬运。仓库里保留 `.cu` 有三个原因：V1 的内核与 IBGDA 适配必须在安装期编译（`setup.py:100`、`:112`）；pybind 绑定与后端适配（`csrc/python_api.cpp`、`csrc/kernels/backend/nccl.cu`、`nvshmem.cu`、`cuda_driver.cu`）是编译产物；V2 的内核虽然改为运行期 JIT，仍以 `.cuh` 形式随包分发（`setup.py:201-205`），JIT 只是把编译推迟，并没有取消 CUDA 代码。因此 DeepEP 管理的对象可以归为四类：布局、资源、调度、数据格式。

**Host 与 Device 的分工。** 容易混淆的是执行位置。NCCL 两侧都有代码：Host 侧负责建链、注册内存、创建 devComm 并分配 QP 与 signal（`src/gin/gin_host.cc`，`src/dev_runtime.cc:1060-1067` 的 dump 输出可以看到连接数、signal 数与上下文数）；Device 侧以头文件形式提供内联 API（`nccl_device.h`、`src/include/nccl_device/gin.h`），`ncclGin` 的 put/get/signal 都在其中。DeepEP 的 `handle.cuh:3-4` 直接 include 这两个头文件，所以 GIN 的设备侧函数是被 DeepEP 内核内联调用的库函数，不是独立内核，NCCL 也不会替 DeepEP 启动内核。

内核由 DeepEP 自己启动。V1 在安装期编译好内核，运行时用 `csrc/kernels/legacy/launch.cuh` 的 `SETUP_LAUNCH_CONFIG` 与 `LAUNCH_KERNEL` 启动（例如 `intranode.cu:620-621`）；V2 由 `DispatchRuntime::launch` 经 `LaunchRuntime::launch`（`csrc/jit/launch_runtime.hpp:49-71`）调用 `jit::launch_kernel`，最终走 `cudaLaunchKernelExC` 或 Driver API 的 `cuLaunchKernelEx`（`csrc/jit/handle.hpp:80`、`:161`），cooperative、cluster、PDL 这些启动属性也在这一层设置（2.3 节）。

这三层之外还有两个贯穿全局的设计：通信由 GPU 内核线程直接发起，不必经过 Host 代理线程提交，重叠粒度因此能细到 warp 与 token（3.2 节）；对外只保留 `ElasticBuffer` 一个接口，SM 与 QP 数量由公式计算而非人工配置（`get_theoretical_num_sms` 定义在 `elastic.py:729-834`，`get_theoretical_num_qps` 在 `:836` 起，调用见 `:928-929`）。三种层次的分工与这两个全局设计构成 DeepEP 的实现框架，1.3 节接着看这个框架要处理的三类场景。

### 1.3 DeepEP 面向的三类场景

同样是不规则 all-to-all，不同部署形态的优化目标并不相同。DeepEP 按数据路径把问题分成三类，这一划分也决定了后续内核的分流方式。V1 的 `Buffer` 类在 docstring 里直接列出这三类（`deep_ep/buffers/legacy.py:15-19`，三条列表项在 `:17-19`）：

| 场景 | 数据路径 | 优化目标 |
|------|---------|---------|
| 高吞吐节点内（intranode） | NVLink | 充分利用机内带宽 |
| 高吞吐节点间（internode） | RDMA 走跨机 + NVLink 走机内 | 两级带宽叠加、吞吐优先 |
| 低延迟（low-latency） | 纯 RDMA | 推理 decode 阶段的延迟优先 |

前两类面向训练与 prefill，追求带宽；第三类面向推理 decode，追求延迟。`docs/legacy.md:9-11` 补充了这两条路线：`docs/legacy.md:9` 的高吞吐内核针对 NVLink 域到 RDMA 域的非对称带宽转发做了优化，`docs/legacy.md:11` 的低延迟内核用纯 RDMA 并采用 hook 式的通信-计算重叠，不占用 SM。

V2 把三者收进统一的 `ElasticBuffer` 接口，底层仍按拓扑分流：2.4、2.5 节会看到 `is_nvlink_accessible` 决定机内直写还是走 GIN put，这是同一套分流逻辑在新架构里的延续。

这三类场景都属于 EP 的 all-to-all，而 `ElasticBuffer` 还承载另一类实验性原语，其中 Engram 的数据方向与 EP 相反。接口注释把它写作「remote KV cache fetch」（`deep_ep/buffers/elastic.py:199`），`README.md:3` 把它归为 remote memory access（远程内存访问）原语，`README.md:23` 称其为「0 SM Engram (with RDMA)」。它不参与 token 路由，而是按索引把远端的一张表取回本地。

它处理的是一张按条目编号的表，形状 `[num_entries, hidden]`，每一行是一个条目（一个 hidden 维向量），FP8 模式下另有按 128 通道分组的缩放因子表（`elastic.py:569-581`）。访问方式是「按编号取行」：调用方给出 `indices`，形状 `[num_tokens, num_entries_per_token]`，每个 token 固定命中若干条（`elastic.py:584-604`）；这些编号由上层模型产生，DeepEP 只负责按编号取回，不判断该命中谁。测试的默认规模是每 rank 存 524288 条、每 token 取 24 条、`hidden` 为 128、编号全局随机（`tests/elastic/test_engram.py:108-111`、`:56-57`），可以看出它的形态是「表远大于单卡显存、每 token 只访问固定少数条目」。表写一次、读多次，因此放在 CPU 内存段（`csrc/elastic/buffer.hpp:229-236`），不会被每步更新。

这种形态在真实模型里有四类对应场景。第一类是查找式记忆层：模型把一部分知识从 FFN 权重搬到一张可训练的只读大表，每个 token 用哈希或路由算出一组编号，命中固定条数后取回向量参与计算；表能到几十 GB，只能按条目切到多卡。第二类是超大 embedding 或词表，以及推荐系统的特征表：查询是按 ID 取若干行，分布长尾、单次命中很少，表大到单卡放不下时按行切分。第三类是长上下文推理的 KV cache：它同样会超过单卡显存、按层或头分散在多机，但访问是顺序的、按位置块读取，DeepEP 为它单独提供了 CP 原语（`README.md:25` 的 0 SM CP），Engram 并不承担这一类。第四类是「记忆专家」：把条目当作一种稀疏专家按条目切分，形态与 MoE 相似，只是通信方向相反——MoE 把 token 推给专家，Engram 把条目拉回本地。

这四类的共同点是「参数按条目编号切分」，与 TP、CP 的切分维度不同。TP 切张量维（头、hidden），每张卡持有自己那部分的 K/V，靠 all-reduce 合并，不需要跨卡取表；CP 切序列，访问是顺序块，靠交换 K/V 完成。MoE 虽然也是参数分片加稀疏访问，但它把 token 推给专家，而 Engram 把条目拉回本地：条目小（hidden 128）、每 token 只取 24 条，拉回比推送更省，owner rank 也不必运行内核。

没有 Engram 时，这类需求有三条传统实现，各有明显代价：全量复制，把整张表 `all_gather` 到每张卡再本地切片（测试的参考实现正是这种，`tests/elastic/test_engram.py:61-63`），显存随 rank 数放大；请求-应答，把索引发给 owner、对方查表回传，两跳通信且 owner 要起内核；Host 中转，表放 CPU、由 Host 拷贝到 GPU，延迟高且占 CPU。Engram 把三条合并成一次远程读，owner 不参与、索引也不必提前在 rank 之间交换。这也是它与 EP dispatch 最实质的区别：dispatch 的接收方必须参与布局计算与整理，Engram 的拥有方只是被动提供内存。

它是实验性功能（`README.md:31`），且只解决「按索引取数」这一段：索引如何产生、命中率如何保证，由调用方的模型负责，不在本仓库范围内。它适合只读或写一次读多次的表，不适合每步都更新的缓存。

### 1.4 V1 与 V2：两代实现的区别

读代码前需要先分清两代实现，否则会把两套初始化路径混在一起。当前源码是 v2.1.0（`deep_ep/__init__.py:97`），两代接口并存：`deep_ep/buffers/legacy.py` 的 `Buffer` 是 V1，`deep_ep/buffers/elastic.py` 的 `ElasticBuffer` 是 V2。两代在初始化方式、内存来源与资源管理上差别很大，混读会得到相反的结论。本节只保留影响使用方式与核心机制的差异，逐项实现放在 2.8 与 3.3 节。

| 维度 | V1（`Buffer`） | V2（`ElasticBuffer`） |
|------|----------------|----------------------|
| 跨节点后端 | NVSHMEM + IBGDA | NCCL Gin |
| 机内通信 | CUDA IPC 共享内存（`csrc/legacy/buffer.hpp:49,132-136`） | NCCL 对称内存窗口 + LSA 指针 |
| NCCL communicator | 不使用 | 默认复用 PyTorch 的 `comm`，旧版或需要 CPU 段时自建（`deep_ep/utils/comm.py:42-75`） |
| 收发内存 | `nvshmem_align` + CUDA IPC | `ncclMemAlloc` 或 GPU/CPU 混合的弹性内存 |
| API 形态 | 高吞吐 `dispatch`/`combine` 与低延迟 `low_latency_*` 分开，需手工设 SM 与 chunk 配置 | 统一为 `ElasticBuffer`，SM 与 QP 按公式计算 |
| 内核交付 | 安装期编译 | 运行期 JIT（`README.md:13`） |
| 资源单位 | 一个 channel 独占两个 block，SM 数静态给定 | warp 级共享 SM，通道数与 SM 数解耦 |

核心机制上，V1 把通信建立在自己的两套资源上：机内用 CUDA IPC 映射对端显存，跨节点用 NVSHMEM 的 unique ID 与对称堆，低延迟模式下还会按节点内位置切出子 team（`csrc/kernels/backend/nvshmem.cu:49-76`、`csrc/legacy/buffer.hpp:255-285`）。V2 把两者都换成 NCCL 的对称内存窗口：同一段窗口既供机内的 LSA 直写，也供跨机的 GIN put/get 使用（`nccl.cu:134-147`）。相比 V1，V2 少了一套 NVSHMEM 初始化状态、一套独立的内存体系，以及一套 QP 与连接管理，后者交给 communicator 的 transport 层（`src/gin/gin_host.cc:141-155`）。legacy 接口仍然依赖 NVSHMEM（`README.md:83-84`，安装时仍会链接），V2 只是不再在通信路径上初始化它。

使用上的差别集中在三处。第一，V2 默认复用 PyTorch 的 communicator，只在旧版 PyTorch 不暴露 `_comm_ptr` 或启用 CPU 弹性内存段时自建；V1 全程不持有 `ncclComm_t`（`legacy.py:33-136` 交换的是设备 ID、CUDA IPC handles 与 NVSHMEM unique ID）。第二，V2 的 SM 与 QP 默认由公式算出，V1 需要用 `set_num_sms` 与 `get_*_config` 手工配置（`legacy.py:154-163`、`:233-257`）。第三，V2 不再提供零 SM 占用的 RDMA 低延迟路径（`README.md:30`），依赖该能力的推理场景仍需参考 V1 的实现（3.3 节）。

内核交付方式也变了：V1 在安装期编译（`setup.py:100`），V2 改为运行期 JIT，按模板参数生成特化内核；首次使用某个形状要付一次编译开销，之后命中磁盘缓存（`README.md:347`）。

V2 对 NCCL 的依赖从「无」变成「贯穿初始化与内核」，因此本文以 V2 为主路径；V1 的初始化与后端细节在 2.8 节说明。两代之间还有一处需要单独澄清：V1 的 IBGDA 同样是由 GPU 发起网络，换成 GIN 并不是因为发起方式有问题，下一节说明真正的差别在哪几层。

### 1.5 从 IBGDA 到 GIN：同样由 GPU 发起，差别在哪几层

上一节把后端切换概括为「更轻量」，但没有回答一个自然的疑问：V1 的 IBGDA 已经让 GPU 直接触发网卡，这个方向本身没有问题，为什么要换掉它？本节回答三件事：两种方案在发起方式上是否相同、真正的差别分布在哪几层、换掉之后得到了什么又失去了什么。读完应能判断：再遇到「GPU 发起网络」这类说法时，需要继续追问的是资源由谁管理，而不是由谁发起。

先确认相同点。IBGDA 是 InfiniBand GPU Direct Async 的缩写，让 GPU 线程直接向网卡提交请求，V1 通过环境变量启用它（`NVSHMEM_IB_ENABLE_IBGDA=1`，`deep_ep/buffers/legacy.py:109`）。V2 的 GIN 同样由内核线程发起，`NCCLGin` 构造时创建的 `ncclGin` 对象就是设备侧句柄（`deep_ep/include/deep_ep/common/handle.cuh:31`）。两者都不经过 Host 代理线程，所以「GIN 也是 GPU 发起通信」这个判断成立；性能上 V1 也没有明显短板，`docs/legacy.md:21-26` 的 internode 测试在 EP16 到 EP64 上达到 43–58 GB/s。差别不在发起方式，而在下面四层。

**差别一：设备侧实现由谁维护。** V1 为了让内核直接发 RDMA，实际把 NVSHMEM 的设备侧 IBGDA 代码复制进了仓库：`csrc/kernels/legacy/ibgda_device.cuh:5-7` 的注释写明它改自 `nvshmem/src/include/non_abi/device/pt-to-pt/ibgda_device.cuh`，`:12-13` 还 include 了 `non_abi/` 下的内部头文件。这份代码要自己填 WQE、写门铃、加发送锁、按批提交请求（`ibgda_write_rdma_write_inl_wqe`、`ibgda_ring_db`、`ibgda_post_send`、`ibgda_submit_requests`，见 `:120-168`、`:170-203`）。下面这段是门铃写入，重点看它把索引直接写到网卡寄存器地址：

```cpp
// 中文注释为笔记所加（以「笔记：」开头）；以下为 csrc/kernels/legacy/ibgda_device.cuh:120-126 原文，未省略
__device__ static __forceinline__ void ibgda_ring_db(nvshmemi_ibgda_device_qp_t* qp, uint16_t prod_idx) {
    // 笔记：tx_wq.bf 是网卡的门铃（BlueFlame）寄存器地址，GPU 往这里写索引即可触发发送
    auto bf_ptr = reinterpret_cast<uint64_t*>(qp->tx_wq.bf);
    // 笔记：把生产者索引与 QPN 打包成 8 字节控制段
    ibgda_ctrl_seg_t ctrl_seg = {.opmod_idx_opcode = HtoBE32(prod_idx << 8), .qpn_ds = HtoBE32(qp->qpn << 8)};

    EP_STATIC_ASSERT(sizeof(decltype(&ctrl_seg)) == sizeof(uint64_t), "");
    // 笔记：以 release 语义写到 BAR，通知网卡取走已填好的 WQE
    st_na_release(bf_ptr, *(reinterpret_cast<uint64_t*>(&ctrl_seg)));
}
```

读码结论：V1 的内核自己维护 QP 的生产者索引并直接写网卡门铃，这层代码与 NVSHMEM 的内部头文件绑定；`non_abi` 这个路径名意味着接口不承诺 ABI 稳定，NVSHMEM 升级时兼容性没有保证。V2 不再碰 WQE：内核只调 `gin.put(...)`（`handle.cuh:183-196`），WQE 分配与门铃写入由 NCCL 设备侧的 `ncclGin` 对象在同一条 GPU 线程上完成（GIN 设计文档 `:1113-1121` 的三步都发生在 device 函数内部，doorbell 是一次对网卡 BAR 的 PTX 写）。这里转移的是这段代码的维护责任，不是执行位置。`st_na_release` 最终是一条带 release 语义的 PTX store（`st.release.sys.global.*`），目标是网卡通过 PCIe BAR 暴露的门铃寄存器；门铃必须单条、定序、直达 BAR，所以不能用普通 C++ 赋值代替。

> 辨析：「交给 NCCL」不会把任务转给 Host。执行者是 NCCL 的设备侧对象 `ncclGin`（`handle.cuh:31` 在 `__device__` 构造函数里创建），与 DeepEP 内核运行在同一条 GPU 线程上；Host 只在初始化期参与建链、内存注册与资源分配，那是一次性成本（2.2 节）。真正决定热路径有没有 Host 参与的是 GIN 的后端类型：GDAKI 下分配 WQE、填 WQE、写 doorbell 三步都在 device 函数内完成（GIN 设计文档 `:1113-1121`）；PROXY 下设备侧只把 128 字节描述符写进 pinned queue（`:1126-1144`），再由 Host 的 proxy progress 线程轮询并代为提交（`:1154-1164`），这条路径才引入 Host 往返。NCCL 源码保留了 `needsProxyProgress` 开关表示某类操作需要 proxy 推进（`src/include/gin/gin_host.h:36-37`）。DeepEP 只要求 GIN 能力存在、不指定类型（`csrc/kernels/backend/nccl.cu:86-90`），实际类型由网卡、驱动与插件决定（`src/transport/net_ib/gin.cc:58-62`、`src/plugin/gin.cc:163`）。

**差别二：内存模型。** V1 的远程访问基于 NVSHMEM 的对称堆，地址来自 `nvshmem_align` 或 `nvshmem::alloc`（`csrc/legacy/buffer.hpp:255-285`）；机内访问另用一套 CUDA IPC 映射（`:49`、`:132-136`）。机内与跨机因此是两种内存对象、两套地址换算。V2 只有一段 NCCL 对称内存窗口（`ncclCommWindowRegister`，`csrc/kernels/backend/nccl.cu:140`），同一窗口既提供 LSA 指针供机内 load/store，也作为 GIN 的寻址基准（窗口句柄 + 偏移 + 目标 rank），这就是 1.2 节所说的「共用同一套地址换算」。

**差别三：通信域与连接。** V1 的通信域由 NVSHMEM 初始化时建立的 PE 集合定义，与 NCCL 无关。PE 指 Processing Element，在 DeepEP 的用法里与 rank 一一对应（`nvshmem_my_pe()` 返回本 PE 编号，`csrc/kernels/backend/nvshmem.cu:75`），所以 PE 集合就是参与 NVSHMEM 通信的 rank 集合。集合范围随模式变化：普通模式下 world 只含每个节点的一个代表 rank（`csrc/legacy/buffer.hpp:262-265` 传入 `rdma_rank` 与 `num_rdma_ranks`，不切子 team），低延迟模式下扩到全部 rank，并按 `LEGACY_NUM_MAX_NVL_PEERS`（8，`csrc/kernels/legacy/compiled.cuh:5`）切出子 team，成员是各节点内编号相同的 GPU（起始 `rank % 8`、步长 8，`nvshmem.cu:63-69`）。这套划分由 DeepEP 自己维护。V2 直接用 NCCL communicator 与三个预定义 Team（World、Lsa、Rail，`src/include/nccl_device/core.h:45-57`），连接范围还可以在 `FULL` 与 `RAIL` 之间选：前者与所有 rank 建链，后者只与同 rail 的 GPU 建链（`nccl.cu:98`、`src/gin/gin_host.cc:141-155`）。Rail 模式在大规模下显著减少连接与 QP 数量；V1 在低延迟模式下用 NVSHMEM 的 team 切分、在普通模式下用按节点代表 rank 组织的连接来模拟同样的划分，V2 则把它变成 communicator 的一项属性。

**差别四：资源申请方式。** 这一层的差别不只是「环境变量」与「结构体」两种写法，而是申请发生的时机、作用域与可观测性都不同。

V1 的申请发生在 NVSHMEM 初始化之前，靠环境变量完成。Python 侧 `Buffer.__init__` 在调用 `runtime.sync` 之前设置一组变量（`deep_ep/buffers/legacy.py:106-126`）：`NVSHMEM_IB_ENABLE_IBGDA=1` 启用 IBGDA，`NVSHMEM_IBGDA_NUM_RC_PER_PE` 指定每 PE 的 RC 队列数，`NVSHMEM_QP_DEPTH` 指定队列深度（`:113-114`），另有 `NVSHMEM_MAX_TEAMS`、`NVSHMEM_CUMEM_GRANULARITY` 等控制 team 数量与内存粒度。C++ 侧 `nvshmem::init`（`csrc/kernels/backend/nvshmem.cu:49-76`）在 `nvshmemx_init_attr` 时读取这些变量，由库内部一次性建立 PE、QP 与连接；随后 `nvshmem::alloc` 从对称堆分配缓冲区（`csrc/legacy/buffer.hpp:268`）。这条路径是进程级、隐式、初始化后不可更改：DeepEP 侧没有回读接口，只能假定库按设定值分配。

V2 的申请发生在创建 devComm 时，靠结构体显式声明。构造函数先填 `ncclDevCommRequirements_t reqs`（`csrc/kernels/backend/nccl.cu:85-98`）：`ginContextCount` 取自 `num_allocated_qps`，`ginQueueDepth` 取 `kGinQPDepth`，`ginSignalCount` 取 `num_ranks + 2 * 2`，`ginConnectionType` 按模式选 RAIL 或 FULL，另有 `ginExclusiveContexts` 与 `ginTrafficClass`。随后 `ncclDevCommCreate(comm, &reqs, ...)`（`:108`）由 NCCL 据此分配 QP、signal/counter 表与连接，并把结果写进 `dev_comm`。这条路径是声明式、可查询、随 devComm 生命周期管理：内核可以直接读 `dev_comm` 中的 context 数与 signal 表（`comm.cuh:169-173` 用 `getSignalShadowPtr` 与 `signals_table.buffer` 做 barrier），释放由 `ncclDevCommDestroy` 完成（`nccl.cu:161`）。`num_allocated_qps` 本身由 Python 侧按模式算出 17 / 65 / 129（`elastic.py:328-335`），再经 `csrc/elastic/buffer.hpp:87,114` 传入。

两者的区别可以归为四点。配置方式上，V1 是进程环境变量、V2 是结构体参数。作用域上，V1 是 PE 级全局配置、V2 是 per-devComm 配额，每个 `ElasticBuffer` 持有一个 devComm、各占一份配额（两者的关系在 2.1 节说明）。可观测性上，V1 侧没有回读接口，只能依赖 NVSHMEM 自身输出与 C++ 侧打印；V2 的 `dev_comm` 携带实际资源信息（`src/dev_runtime.cc:1060-1067` 的 dump 可见连接数、signal 数与上下文数）。生命周期上，V1 随 NVSHMEM 的全局 init/finalize，V2 随 devComm 的创建与销毁。此外 V2 还能在内核里按 GPU、CTA、THREAD 三种粒度共享 QP（`src/include/nccl_device/gin/gin_device_common.h:56-60`，`comm.cuh:56-86`），这是 V1 的环境变量配置没有提供的控制维度。

还有一处更隐蔽的差别：资源以什么形式交给 DeepEP。V1 的 QP 数组留在 NVSHMEM 的设备侧全局状态里，DeepEP 没有拿到句柄，而是按 PE 编号与 QP 编号直接算数组下标（`ibgda_get_rc`，`csrc/kernels/legacy/ibgda_device.cuh:77-86` 从 `nvshmemi_ibgda_device_state_d` 的 `globalmem.rcs` 取值），连每 PE 的 RC 数也是从这个内部结构读出的。V2 则把资源封装进 `ncclDevComm_t`，作为 kernel 参数按值传入（`dispatch.cuh:42`），设备侧构造 `ncclGin` 时用 `connectionId`、`contextId` 索引到具体 QP 与 signal 表（`src/include/nccl_device/gin.h:125-129` 的 `ncclGin_C` 字段），DeepEP 不需要知道 QP 数组的内存布局。因此更准确的说法是：V1 是「隐式全局状态 + 内部结构索引」，V2 是「显式上下文 + 公开 API 解析」，而不是简单的「自己申请」与「别人申请」。

把四层差别合起来看，换后端得到的收益有六项，都能在源码或文档里对上：

1. 复用已有 communicator，不必为同一组 rank 再建一套连接与 QP（`README.md:16`、`deep_ep/utils/comm.py:60-64`）。
2. 机内与跨机统一到一段对称内存窗口，LSA 与 GIN 共用寻址基准（`nccl.cu:137-147`）。
3. Team 语义可直接用于选路，`is_nvlink_accessible` 按 Team 判断可达性（`handle.cuh:37-54`）。
4. 连接范围可配（RAIL / FULL），大规模下减少连接数（`nccl.cu:98`、`gin_host.cc:141-155`）。
5. 资源声明式申请与三种共享粒度，QP 可以与 SM 解耦（`nccl.cu:92-98`、`comm.cuh:56-86`）。
6. 部署与规模：不再需要独立安装 NVSHMEM 或配置驱动、GDRCopy（`docs/nvshmem.md:32-61`），只需 NCCL 2.30.4 及以上（`README.md:70`）；README 给出的规模上限提升到 EP2048（`README.md:19`）与这次后端切换属于同一批改动。

代价与边界有三条。零 SM 占用的 RDMA 低延迟 EP 不再支持（`README.md:30`），原因不在 GIN，而在 V2 的低延迟路径改成了内核内发起。必须与 PyTorch 使用同一个 libnccl，`check_nccl_so` 会对运行时库做二进制比对（`deep_ep/__init__.py:46-68`）。旧接口仍在，legacy 方法继续依赖 NVSHMEM（`README.md:82-84`），所以仓库安装时仍会链接它。

因此，后端切换改变的是资源与抽象的归属：对称内存、通信域、连接与 QP 从 NVSHMEM 转到 NCCL 的 communicator 与窗口，I/O 的发起者仍然是 GPU 内核线程。这条判断可以直接用于读后面的代码——2.1 节看 communicator 从哪里来，2.2 节看窗口怎么建，2.5 节看设备侧封装怎么调用。至此第一章说明了通信形态、总体思路、三类场景与两代差异，第二章接着回答一次调用具体怎么跑起来。

---

## 二、从 Python 调用到 GPU 内核：完整代码骨架

这是全文核心章节。上一章说明了「为什么需要专门的库」，本章回答「一次调用具体怎么跑起来」，并按初始化期与调用期两个时机把代码分层。读完本章应能回答：一次 `dispatch` 从 Python 到 GPU 内核经过哪几层、每层消费哪一类 NCCL 能力、哪些步骤只在构造时做一次。DeepEP 对 NCCL 的使用方式与直觉不同：它**不调用 NCCL 的集合通信 API**，而是复用 NCCL 提供的四项底层能力——communicator 句柄、`ncclDevComm` 设备上下文、对称内存窗口与 LSA 指针、GIN 设备侧 API，分别在 2.1、2.2 与 2.5 展开。行文顺序是先用 2.0 给出全链路总览，再按初始化期（2.1、2.2）与调用期（2.3 至 2.6）展开。

### 2.0 全链路总览：PyTorch 调用 DeepEP 完成一次 MoE 通信

在拆解初始化与内核之前，先看官方测试用例 `tests/elastic/test_ep.py`。它不依赖任何模型代码，把一次 MoE 通信压缩成几十行调用，是理解接口边界最短的路径；这段代码同时界定了三方分工：上层提供进程组、路由结果与专家计算，DeepEP 提供缓冲区与两次搬运，GPU 内核承担布局计算与实际收发。

`test_dispatch_combine` 的主干是六步，括号内是 DeepEP 在这一步必须提供的接口：

1. 建进程组。`init_dist`（`deep_ep/utils/envs.py:73-115`）用 `torch.distributed` 建 NCCL 组并绑定当前 GPU。DeepEP 不自己建组，构造时直接把 `ProcessGroup` 传进来（2.1）。
2. 构造 `ElasticBuffer`。这是一次性的资源注册：取 NCCL communicator、申请对称内存、注册窗口、创建 `ncclDevComm` 并配好 QP 与 signal，同时按 `num_max_tokens_per_rank`、`hidden`、`num_experts`、`num_topk` 算出缓冲区大小并固定各区域的地址偏移（2.1、2.2、2.7）。之后所有调用复用这份资源。
3. 调 `dispatch`。传入本 rank 的 `x`、`topk_idx`、`topk_weights`，拿回本 rank 应收的 `recv_x`、`recv_topk_idx`、`recv_topk_weights`，以及 `EPHandle` 与 `EventOverlap`。参数分三类：数据与路由（`x`、`topk_idx`、`topk_weights`）、布局控制（`num_experts`、`expert_alignment`、`do_expand`）、执行控制（`num_sms`、`num_qps`、`async_with_compute_stream`、`handle`），完整签名见 `elastic.py:855-923`（2.3、2.4）。
4. 本地 expert 计算。这一步 DeepEP 不参与，测试里用 `generate_pre_combine_data` 按 token 身份造数据代替。
5. 调 `combine`。把 expert 输出与同一个 `handle` 传回，DeepEP 按 dispatch 记录的源 token、槽位与前缀和反向寻址，送回原 rank 并按 top-k 权重归约，可选叠加 bias（2.5、2.6）。
6. 调 `destroy`。构造时 `explicitly_destroy=True`，资源由显式调用释放，而不是等析构。

调用顺序可以压成四行（省略参数，`expert_forward` 是上层自己的计算，不是 DeepEP 的接口）：

```python
buffer = deep_ep.ElasticBuffer(group, num_max_tokens_per_rank=..., hidden=..., num_topk=..., num_experts=...)
recv_x, recv_topk_idx, recv_topk_weights, handle, event = buffer.dispatch(x, topk_idx, topk_weights)
y = expert_forward(recv_x)                      # 上层自己的专家计算，DeepEP 不参与
combined_x, combined_topk_weights, event = buffer.combine(y, handle, topk_weights=recv_topk_weights)
```

`handle` 是这条链路的枢纽：它记录本次接收布局（源 token 编号、槽位索引、rank 与 expert 前缀和、各专家计数），combine 必须用它反向寻址；把它作为 `handle=` 参数传回下一次 dispatch，则可以跳过布局重算与 CPU 同步（`:906-908`），这是推理 decode 的常用形态。

### 2.0.1 从调用反推：库内部要实现哪几块功能

六步调用对应六块彼此独立的实现，本章后续小节正好逐块展开。读后面的源码时，可以先回到这张表确认当前在看哪一块。

| 功能块 | 上层看到的形式 | 内部要解决的问题 | 章节 |
|--------|----------------|------------------|------|
| 资源注册 | `ElasticBuffer(...)` 构造 | 取 communicator、申请对称内存、注册窗口、创建 devComm 与 QP，并固定缓冲区布局 | 2.1、2.2、2.7 |
| 路由搬运 | `dispatch(...)` | 统计各 rank/expert 接收量、算前缀和、分配槽位、按 NVLink 或 RDMA 分流 | 2.3、2.4 |
| 反向归约 | `combine(...)` | 用 `recv_src_metadata` 反解源 token、两级归约、叠加 bias | 2.6 |
| 布局载体 | `EPHandle` | 跨两次调用保存布局，支持缓存复用 | 2.6 |
| 内核生成 | 首次调用时的编译 | 按运行期参数特化模板、编译成 CUBIN、缓存并启动 | 2.3 |
| Python 接口 | `deep_ep/buffers/elastic.py` | 参数校验、SM/QP 估算、与 PyTorch 的 tensor、流和事件对接 | 2.1、2.3 |

这张表也解释了为什么 DeepEP 不是一个普通的通信算子：上层只调用两次搬运，库却必须自己完成资源注册、布局计算与内核生成，否则无法把逐 token 的路由映射成固定偏移的收发。

训练与推理的调用序列不同。训练 forward 是「路由 → dispatch → 专家 → combine」，反向时两者对调：dispatch 的反向是 combine，combine 的反向是 dispatch（`README.md:207-252`）。推理 decode 用缓存 handle 复用上次布局、跳过 CPU 同步，序列是「dispatch（带 cached handle）→ 专家 → combine」（`README.md:289-328`）。测试用例里 `test_dispatch_combine`（`tests/elastic/test_ep.py`）把这些参数组合成可运行的矩阵，是核对调用方式最直接的入口。

接入方式是显式的，没有 hook。DeepEP 不是 `nn.Module`，也没有注册在模块或张量上的回调（`register_forward_hook`、`tensor.register_hook` 等），因为它是计算层之外的通信层，没有可供挂载的 forward。上层模型的做法是 import、构造 buffer、在前向里调用 dispatch 与 combine；gate 与专家计算仍由模型自己完成。分工可以概括为：模型负责算路由、算专家、管理训练或推理的调度，DeepEP 负责按路由搬运 token，并在 combine 时按原路由回收归约。

### 2.0.2 代码地图：四类文件与三种执行位置

在展开实现层的调用链之前，先给出一张代码地图。V2 的代码分布在四个位置：Python 包负责接口与策略；`deep_ep/include/deep_ep/` 下随包分发的设备侧头文件负责布局计算与数据搬运，是真正发起通信的地方；`csrc/` 负责构造资源、拼源码与启动内核；`tests/` 提供可运行的最小示例。下表按这四类列出关键文件与职责，读表时注意「设备侧头文件」一行：其余位置都在为它准备资源或启动它。

| 位置 | 关键文件 | 职责 |
|------|---------|------|
| Python 接口 | `deep_ep/buffers/elastic.py` | `ElasticBuffer` 与 `EPHandle`：参数整理、SM/QP 计算、handle 生命周期（2.1、2.3、2.6） |
| | `deep_ep/utils/comm.py` | 取得、复用或自建 NCCL communicator（2.1） |
| | `deep_ep/utils/event.py`、`math.py`、`gate.py`、`refs.py` | 流事件、FP8 转换、测试路由与参考实现，不参与通信 |
| 设备侧头文件 | `deep_ep/include/deep_ep/common/handle.cuh` | `NCCLGin` 封装：Team 判定、LSA 指针、put/get/signal（2.5） |
| | `common/comm.cuh` | `gpu_barrier` 与 `get_qp_mode`：到达保证、QP 分配（2.5） |
| | `common/layout.cuh`、`common/ptx.cuh` | 缓冲区布局与 slot 地址、TMA 与 PTX 指令封装（2.4） |
| | `impls/dispatch.cuh`、`impls/combine.cuh` | dispatch 与 combine 内核：计数、前缀和、搬运、反向路由（2.4、2.6） |
| | `impls/hybrid_*.cuh`、`impls/*_epilogue.cuh` | hybrid 模式的混合路径与 copy/reduce 收尾 |
| 宿主侧 runtime | `csrc/elastic/buffer.hpp` | `ElasticBuffer` runtime：构造四步、参数校验、启动内核（2.2、2.3） |
| | `csrc/kernels/backend/nccl.cu` | `NCCLSymmetricMemoryContext`：devComm、窗口、LSA 指针（2.2） |
| | `csrc/kernels/backend/symmetric.hpp` | 三种对称内存实现（2.7） |
| JIT | `csrc/kernels/elastic/*.hpp` | 每个内核对一个 `*Runtime`：拼源码、build、launch（2.3） |
| | `csrc/jit/compiler.hpp`、`handle.hpp`、`launch_runtime.hpp` | 缓存、nvcc 编译、CUBIN 加载与启动（2.3） |
| 测试 | `tests/elastic/test_ep.py` 等 | 可运行的最小调用与正确性校验 |
| V1（不展开） | `csrc/legacy/`、`csrc/kernels/legacy/`、`deep_ep/buffers/legacy.py` | 仅在 2.8 节作为对照出现 |

读表结论：与通信直接相关的是设备侧头文件中的两处——`common/handle.cuh` 把 NCCL 的设备侧 API 包成「按目标 rank 自动选路」的接口，`impls/dispatch.cuh` 与 `impls/combine.cuh` 负责布局计算与实际搬运；`csrc/` 与 Python 层都不参与数据搬运。初读时把注意力放在这两处即可。

目录里同时存在 `.py`、`.hpp`/`.cu`、`.cuh` 三类文件，它们大体对应三个不同的执行位置。`.py` 运行在 Python 解释器，负责用户接口与策略：参数整理、SM 与 QP 计算、`EPHandle`、与 PyTorch 的 tensor、流和事件对接。`.hpp` 与 `.cu` 是宿主侧 C++，由 `setup.py` 编译进 `deep_ep._C`（`setup.py:100-127` 列出来源，`:207` 创建 `CUDAExtension`）：pybind 绑定、`ElasticBuffer` runtime、JIT 编译器、NCCL 与 NVSHMEM 适配都在这里，运行在 CPU，负责构造资源、校验参数、拼源码与启动内核。

`.cuh` 则是另一类：它是 CUDA 头文件，本身不是编译单元，只能被 `#include` 进 `.cu` 或 `.cpp` 后参与编译。V2 把它随包分发（`setup.py:201-205` 的 `package_data`），由 JIT 生成的 `.cu` 在运行期包含它、经 nvcc 编译成 CUBIN，因此内核能按运行期配置特化，而不是在安装期定型。这批头文件多数只含在设备上编译与执行的实体（`__global__` 内核、`__device__` 函数、PTX 内联）：`__global__` 函数由 host 启动，但函数体只生成设备机器码，host 侧只提交启动请求（2.3 节的 `cudaLaunchKernelExC`、`cuLaunchKernel`）；`__device__` 函数更严格，只能被设备代码调用。但 `layout.cuh` 是反例：它的布局结构与偏移计算带 `__host__ __device__` 限定（`deep_ep/include/deep_ep/common/layout.cuh:252-311`、`:202-209`），宿主侧 `csrc/elastic/buffer.hpp:9` 也包含它来算缓冲区大小（`:586-601`）。所以「设备侧」由函数限定符和编译阶段决定，不能从 `.cuh` 后缀推出。

三者构成一条单向调用链：Python 经 pybind 进入 C++ runtime；runtime 让 `*Runtime::generate` 拼出一段包含 `.cuh` 的源码；`jit::compiler` 用 nvcc 把它编译成 CUBIN；`jit::launch_kernel` 启动内核；内核在 GPU 上执行，并直接调用 NCCL 的设备侧 API。这样分层不是为了语言多样，而是三件事各自只能在对应位置完成：Python 不能直接写 CUDA 或调用 CUDA Driver API；C++ 宿主代码不能做 GPU 并行计算；CUDA 设备代码不能管理 Python 对象与资源生命周期。另一个原因是 V2 需要按运行期配置特化内核，设备代码必须以源码形式保留，安装期不能预先编译成 `.so`，这正是 `.cuh` 与 V1 的 `.cu` 分开存放的原因。

`deep_ep._C` 不是一个以 `.C` 结尾的源文件，而是 Python 的扩展模块名：`deep_ep` 是包名，`._C` 是包内的子模块，安装后对应一个共享库 `_C.cpython-3xx-x86_64-linux-gnu.so`（Linux）或 `.pyd`（Windows）。`_C` 这个命名是 Python 扩展的惯例，表示「底层实现」，PyTorch 自己的 `torch._C` 也是同一命名方式；`CUDAExtension(name='deep_ep._C', ...)`（`setup.py:207`）只是让 setuptools 把编译产物装成这个名字，`comm.py:8` 的 `import deep_ep._C as _C` 就是导入它。

它承载的是三类文件中的宿主侧部分，内容全部运行在 CPU：pybind 绑定、`ElasticBuffer` runtime、JIT 启动器与编译器、NCCL 与 NVSHMEM 适配。它不含 dispatch 与 combine 内核，那些内核在运行期由 `.cuh` 编译成 CUBIN，再由 `_C` 里的启动器加载执行。

### 2.0.3 阅读顺序与调用链时机

前面从上层视角看了调用顺序，这里转到源码：先给一条按文件展开的阅读顺序，再用一张表把调用链按「初始化期」与「调用期」拆开。

如果不想从头读到尾，可以按下面六步建立框架，每一步都能独立验证：

1. 先跑 `tests/elastic/test_ep.py`，看 `test_dispatch_combine`（`:59`）如何构造 buffer、生成路由、调用 `dispatch`/`combine` 并校验结果（`:65-76`），先建立「输入什么、输出什么」的直觉。
2. 读 `deep_ep/buffers/elastic.py` 的 `__init__` 与 `dispatch`，看 Python 层如何取 communicator（`:301`）、算 SM 与 QP、构造并返回 `EPHandle`（2.1、2.3）。
3. 读 `csrc/elastic/buffer.hpp` 的构造函数与 `csrc/kernels/backend/nccl.cu`，看构造期四步如何产出 `dev_comm` 与 `window`（2.2）。
4. 读 `csrc/kernels/elastic/dispatch.hpp`，看 `generate → build → launch` 如何把模板参数变成一次内核启动（2.3）。
5. 进入 `deep_ep/include/deep_ep/impls/dispatch.cuh`，按计数、前缀和、搬运三个阶段读内核（2.4）。
6. 回到 `common/handle.cuh` 与 `common/comm.cuh`，确认内核里的 `gin.put`、`get_sym_ptr`、`gpu_barrier` 各自映射到哪个 NCCL API（2.5），最后用 `combine.cuh` 与 `EPHandle` 收尾（2.6）。

这条路径与本章节序一致：2.1 → 2.2 → 2.3 → 2.4 → 2.5 → 2.6。只关心「数据怎么发出去」时，第 5、6 步是重点；只关心「资源怎么准备好」时，第 2、3 步足够。

下面这张表以 `dispatch` 为样本列出调用链，回答「哪些步骤属于哪个时机」这一阅读主线，其中「时机」一列区分初始化期与每次调用期，这是避免把不同阶段的调用误读成连续流程的关键。`combine` 复用第 1、2 步的同一批产物，第 3 至 6 步是结构对称的另一条分支：入口换成 `ElasticBuffer.combine`、内核换成 `combine.cuh`，差异集中在 2.6 节。

| 步骤 | 时机 | 入口 | 产物 |
|------|------|------|------|
| 1. 取得 NCCL communicator | `ElasticBuffer` 构造 | `get_nccl_comm_handle`（`deep_ep/utils/comm.py:42`） | `NCCLCommHandle` |
| 2. 建设备上下文、对称内存、窗口 | `ElasticBuffer` 构造 | `NCCLSymmetricMemoryContext`（`csrc/kernels/backend/nccl.cu:62`） | `dev_comm` / `window` / `nvl_window_ptrs` |
| 3. Python 层参数整理 | 每次 `dispatch` | `ElasticBuffer.dispatch`（`deep_ep/buffers/elastic.py:855`） | `runtime.dispatch` 的入参 |
| 4. C++ 层启动准备 | 每次 `dispatch` | `ElasticBuffer::dispatch` → `launch_dispatch`（`csrc/elastic/buffer.hpp:702`、`csrc/kernels/elastic/dispatch.hpp:141`） | `DispatchRuntime::Args` |
| 5. JIT 生成、编译、启动 | 每次 `dispatch` | `generate` → `build` → `launch`（`dispatch.hpp:227-229`） | 特化后的 CUDA 内核 |
| 6. GPU 内核执行 | 每次 `dispatch` | `dispatch_impl`（`deep_ep/include/deep_ep/impls/dispatch.cuh:32`） | 接收缓冲区 + `EPHandle` |

第 1、2 步只在 `ElasticBuffer` 构造时执行一次，产物被后续所有调用复用；第 3 至 6 步每次 `dispatch` 或 `combine` 都重复，其中第 5 步有编译缓存，并非每次都真的重新编译。下表之后的调用链按层级展开，箭头表示调用关系而非时间上的连续执行，读图时重点看第 1、2 步的产物（`dev_comm`、`window`）如何在第 4、6 步被当作参数传入。

```
ElasticBuffer.dispatch()                     deep_ep/buffers/elastic.py:855
  → self.runtime.dispatch(...)              :976  （pybind 绑定见 csrc/elastic/buffer.hpp:1364）
    → ElasticBuffer::dispatch()             csrc/elastic/buffer.hpp:702
      → launch_dispatch(...)                :980 → csrc/kernels/elastic/dispatch.hpp:141
        → DispatchRuntime::generate(args)   :227  生成模板实例化源码
        → jit::compiler->build("dispatch")  :228  NVCC 编译生成 CUBIN 并加载
        → DispatchRuntime::launch(...)      :229  启动内核
          → dispatch_impl<...>()            deep_ep/include/deep_ep/impls/dispatch.cuh:32
            → handle::NCCLGin::put / put_value / get_sym_ptr
              → ncclGin::put（NCCL 设备侧 GIN API）
```

Python 与 C++ 两层只做参数整理与启动准备，真正的通信动作全部发生在 GPU 内核里；Host 侧不再参与单次通信的数据搬运。下面按时机分节，先看初始化期。

### 2.1 初始化期：取得 NCCL communicator

上一节总览的第 1 步是取得 communicator，本节回答「DeepEP 手里为什么要有 `ncclComm_t`、它从哪里来」。这个问题从 1.4 节「V1 完全没有 `ncclComm_t`、V2 却重度依赖」的对比引出，1.4 节还说明了复用为什么是默认路径，本节给出三条分支的判断细节：`ncclComm_t` 是 NCCL communicator 的句柄类型，也是后续 `ncclDevCommCreate`、`ncclCommWindowRegister` 等底层 API 的必需参数，而不是用来发起 `ncclAllReduce` 之类集合操作的。读完本小节应能回答：三条获取分支的触发条件、复用与自建在生命周期上的差别、以及哪些情况会强制自建。

在进入第一步之前，先交代 `ElasticBuffer` 这个对象，因为它与 communicator、devComm 的对应关系容易被误解。`ElasticBuffer` 不是单纯的缓冲区，而是 Python 侧对「一份通信资源 + 一套 MoE 通信接口」的封装：构造时取 communicator（`elastic.py:301`）、按配置算出缓冲区大小、分配对称内存（纯 GPU，或 GPU 与 CPU 混合的弹性内存，后者是名字中 elastic 的由来，见 2.7 节）、注册窗口、创建 devComm（`csrc/elastic/buffer.hpp:107-114` → `nccl.cu:108`），之后通过 `dispatch` / `combine` 使用（`elastic.py:855`、`:1046`）。一个 `ElasticBuffer` 持有一个 `ncclDevComm_t`；同一个 communicator 上可以建多个 buffer（例如不同 hidden 或 topk 的配置），它们共享 communicator，但各自拥有 devComm、窗口与对称内存，QP 与 signal 配额也各算一份。释放时 `finalize` 先注销窗口再销毁 devComm（`nccl.cu:155-163`）。README 的示例通常全局只建一个并按需复用（`README.md:140-146`），这也是 `README.md:29` 提示 V2 缓冲区占用比 V1 更大的原因之一：一份 buffer 对应一整套设备侧资源。

实际使用中，一个 EP 通信组通常只建一个 `ElasticBuffer`：README 的示例全局维护一个 `_buffer`，按 group 与所需大小复用（`README.md:140-146`）。出现多个 buffer 的情况有两类。第一类是通信域本身被切开，例如模型同时有多个 EP 组，或 PP、CP 使用不同的 process group，这时每个 group 各有一个 communicator 与一个 buffer，彼此在通信域上独立。第二类是同一个 group 下需要不同的缓冲区配置，例如不同 hidden 或 topk 的层共用一组 rank，或额外申请一块 Engram 用的内存，这时多个 buffer 共享同一个 communicator（`get_nccl_comm_handle` 命中缓存，`deep_ep/utils/comm.py:55-58`），但各自创建 devComm、窗口与对称内存。第二类并不等于「互不相干」：`ncclDevCommCreate` 内部是集合操作（`src/dev_runtime.cc:1520-1546` 的 group start / join / end），要求 communicator 内所有 rank 以相同顺序创建相同数量的 devComm；每个 buffer 又各占一份 QP 与 signal 配额，这也是多 buffer 会成倍增加资源占用的原因。

把这些对象按归属列出来，层级会更清楚。PyTorch 的 `ProcessGroup` 在最上层；每个 group 对应一个 NCCL communicator，由 `get_nccl_comm_handle` 取得或创建（`deep_ep/utils/comm.py:42-75`），同一 group 的多个 buffer 共享它；communicator 之下是 `ElasticBuffer`，每个 buffer 有自己的 C++ runtime 与 `NCCLSymmetricMemoryContext`（`csrc/elastic/buffer.hpp:107-114`）；devComm、窗口与对称内存都挂在这个 context 上，属于 buffer 级资源而不是 communicator 级资源。两个通信组之间没有任何共享。下图以两个 group 为例，同组内画了一个可选的第二个 buffer：

```
Group A（PyTorch ProcessGroup）
└── communicator A  ncclComm_t              ← 每个 group 一个，同组多个 buffer 共享
    ├── ElasticBuffer A1
    │   └── _C.ElasticBuffer（C++ runtime）
    │       └── NCCLSymmetricMemoryContext
    │           ├── ncclDevComm_t  dev_comm  ← ncclDevCommCreate（nccl.cu:108）
    │           ├── ncclWindow_t   window    ← ncclCommWindowRegister（nccl.cu:140）
    │           └── SymmetricMemory          ← GPU 或 GPU + CPU
    └── ElasticBuffer A2（可选，同组不同配置）
        └── …（复用 communicator A，另建一份 devComm / window / 内存）

Group B（PyTorch ProcessGroup）
└── communicator B  ncclComm_t
    └── ElasticBuffer B1
        └── …（与 Group A 完全独立）
```

读图结论：判断一份资源属于谁，看它挂在哪一层——communicator 跟 group 走，devComm、窗口与对称内存跟 buffer 走。因此同一 group 再加一个 buffer，会多出一份 devComm 与窗口以及相应的 QP、signal 配额，但不会新建 communicator；换一个 group，则连 communicator 也是新的。生命周期同样按层划分：communicator 由 `NCCLCommHandle` 管理，复用时 `managed=False` 表示不负责销毁（`comm.py:11-37`）；buffer 的资源由 `NCCLSymmetricMemoryContext::finalize` 释放，先注销窗口、再销毁 devComm、最后释放对称内存（`nccl.cu:155-163`）；`explicitly_destroy` 决定是否在 Python 侧显式调用 `destroy()`（`elastic.py:344-345`）。

V2 的获取逻辑集中在 `get_nccl_comm_handle`（`deep_ep/utils/comm.py:42-75`），有三条分支。下面这段代码要重点看 `:57`、`:62` 与 `:66-74` 三个判断点：`comm.py` 的参数 `group` 是 PyTorch 的 `ProcessGroup`（`torch.distributed` 中一组 rank 的通信组）。`group._get_backend(torch.device('cuda'))`（`:61`）取到该组的 NCCL 后端对象，`backend._comm_ptr()`（`:63`）则是这个对象上的一个 **getter**：getter 指只读取对象内部状态、不改变状态的访问器方法，这里它把后端内部保存的 `ncclComm_t` 转成 Python 整数返回，调用一次只是取一个地址，不建链、不分配资源，也不增加引用计数。返回「裸指针」有两层含义：一是它是整型地址而非封装对象，没有所有权语义，communicator 仍归 `ProcessGroup` 所有，所以 `comm.py:63` 构造 `NCCLCommHandle(..., managed=False)`，表示 DeepEP 不负责销毁它，一旦 `ProcessGroup` 先析构，这个地址就失效；二是方法名带下划线，属于 PyTorch 的私有接口，不承诺跨版本稳定，因此 `comm.py:62` 先用 `hasattr` 探测，缺失时退回自建分支。

```python
# 中文注释为笔记所加（以「笔记：」开头）；以下为 deep_ep/utils/comm.py:55-75 原文，未省略
    # Check cache hit
    global _storage
    if not force_new_comm and group in _storage:
        # 笔记：分支 1，同一 ProcessGroup 已建过句柄时直接复用，_storage 定义于 comm.py:39
        return _storage[group]

    # New PyTorch has such API
    backend = group._get_backend(torch.device('cuda'))
    if not force_new_comm and hasattr(backend, '_comm_ptr') and int(os.getenv('EP_REUSE_NCCL_COMM', '1')):
        # 笔记：分支 2，复用 PyTorch 已建好的 communicator；managed=False 表示不交由 DeepEP 销毁
        _storage[group] = NCCLCommHandle(backend._comm_ptr(), False)
        return _storage[group]

    # For old PyTorch, we have to recreate a NCCL comm
    # 笔记：分支 3，各 rank 用 all_gather_object 汇集 rank 0 生成的 unique ID，再各自 ncclCommInitRank
    nccl_unique_ids = [None, ] * group.size()
    dist.all_gather_object(nccl_unique_ids, _C.get_local_nccl_unique_id(), group)
    root_unique_id = nccl_unique_ids[0]

    # Create a new communicator
    # 笔记：强制新建时改用时间戳作缓存键，避免覆盖已有的 group 缓存
    key = time.time_ns() if force_new_comm else group
    _storage[key] = NCCLCommHandle(
        _C.create_nccl_comm(root_unique_id, group.size(), group.rank()), True)
    return _storage[key]
```

分支 2 是主路径，`managed=False` 表示 DeepEP 不负责销毁；分支 3 才调用 `csrc/kernels/backend/nccl.cu:20-41` 的 `get_local_unique_id`（内部 `ncclGetUniqueId`，`:22`）与 `create_nccl_comm`（内部 `ncclCommInitRank`，`:37`），`managed=True` 表示由 `NCCLCommHandle.__del__` 负责销毁。生命周期的差别写在 `comm.py:11-37`：`NCCLCommHandle.__init__`（`:21-24`）把 `self.destroy` 绑定到 `_C.destroy_nccl_comm`，`__del__`（`:26-28`）仅在 `managed` 为真时调用它，最终落到 `nccl.cu:43-47` 的 `ncclCommAbort`。另外 `EP_REUSE_NCCL_COMM` 默认值是 `'1'`（`:62`），即默认开启复用。

触发分支 3 有两种情况：PyTorch 没暴露 `_comm_ptr` 或 `EP_REUSE_NCCL_COMM=0`；以及 `ElasticBuffer.__init__` 传入 `force_new_comm=num_cpu_bytes > 0`（`deep_ep/buffers/elastic.py:301`），即启用了 CPU 弹性内存段时必须新建通信器，该参数的语义在 2.7 节回扣。

至此初始化期的第一项资源就绪；下一步要用这个句柄向 NCCL 申请设备侧资源，2.2 节接着说明。

### 2.2 初始化期：设备上下文、对称内存与窗口注册

上一节拿到 communicator，本节回答「有了句柄之后还要准备哪些资源、按什么顺序准备」。它从 2.1 节的结论引出：communicator 只是控制面句柄，GPU 内核还不能直接用它发 RDMA。读完本小节应能回答：构造 `NCCLSymmetricMemoryContext` 的四步各自依赖什么、每步产出的字段被谁消费、以及 GIN 需求参数从哪里来。1.4 节说明了 V2 为何只需一个已有的 communicator，GIN 需求参数的来源就在第 1 步展开。

**先补三个前置问题。** 2.1 节说 communicator 只是控制面句柄，这句话需要展开。

第一，`ncclComm` 里存的是什么。这个结构（`src/include/comm.h:523-797`）包含 rank 与总 rank 数、节点与本地 rank 映射、拓扑（`topo`）、channel 规划（`channels`）、每个 peer 的连接载体、proxy 连接（`gproxyConn`）、网络插件上下文（`netContext`/`ginContext`）以及通信域标识（`magic`、`commHash`）。这些都是 Host 进程内的 C++ 对象，指针只在 Host 地址空间有效。**QP 不是它的公开字段**：NCCL 把 QP 交给网络 transport/插件按连接创建和管理，`ncclComm` 只通过 channel/peer 间接引用这些资源；DeepEP 真正要用的 GIN 上下文（QP 挂在这些 context 上）是在第 1 步用 `reqs.ginContextCount` 向 `ncclDevCommCreate` 申请的（`nccl.cu:92`）。

第二，为什么 Host 侧信息不够。三个限制：其一，内核运行在 GPU 上，只能读 device 可见的地址，Host 结构体的地址对它无效；其二，MoE 要把 token 写进对端缓冲区，而各进程用 `cudaMalloc` 得到的虚拟地址通常互不相同，网卡也不能访问未注册的内存，必须让各 rank 分配同布局的内存并注册，内核才能用「窗口基址 + 偏移」或对端 LSA 指针算出目标地址；其三，这次调用有多少 token、每个 token 去哪个 rank，要等 `topk_idx` 进入内核才知道，Host 预先算不出。于是「资源句柄」在构造期做成 device 可读的形式，「布局」留到内核里现算（2.4）。

第三，这几步各自产出什么。`ncclDevCommCreate`（`src/dev_runtime.cc:1502`）把 Host 侧资源投影成 `ncclDevComm_t`：rank/nRanks、LSA 域大小、窗口表、GIN 句柄与 signal 表、barrier handle 等（`src/include/nccl_device/impl/comm__types.h:27-66`），内核按值拿到它（`dispatch.cuh:42`），里面全是 device 指针与计数。对称内存保证同一偏移在各 rank 上是同一逻辑位置（`csrc/kernels/backend/symmetric.hpp`）。窗口注册（`ncclCommWindowRegister`，`src/dev_runtime.cc:1333`）把这段内存登记给 NCCL，返回 `ncclWindow_t`；随后用 `ncclGetLsaDevicePointer` 逐 peer 取出 LSA 指针（`nccl.cu:141-147`）。此后 `gin.put` 只需窗口、偏移与目标 rank，NVLink 路径则直接用 LSA 指针做 TMA store（2.5）。

补充一点调用语义：**这一步不是两边同时初始化**。是 DeepEP 调用 NCCL 的集合 API，NCCL 在调用内部完成资源分配与跨 rank 协商，DeepEP 同步等它返回；DeepEP 侧没有后台线程参与这件事。NCCL 内部的结构是「登记需求、之后统一执行」，链条分三步：

1. `ncclDevCommCreate`（`src/dev_runtime.cc:1502`）只做参数校验，把深拷贝后的 `reqs` 放进 `comm->devrState.commCreateTaskQueue`（`src/include/dev_runtime.h:73`），然后走 `ncclGroupEndInternal`。
2. group 结束时，`ncclCommGroupRegisterSymmetric`（`src/group.cc:255-278`）从队列取出任务，调用 `ncclDevrCommCreateInternal`（`src/dev_runtime.cc:1078`）真正分配 GIN 上下文、signal 表并填 `ncclDevComm_t`。
3. `asyncJobLaunch`（`src/group.cc:469-505`）在单任务时直接同步执行，多任务时起线程并 join，所以 `ncclDevCommCreate` 返回时资源已经就绪。

「等待」发生在与对端同步的地方，而不是等 DeepEP 再补信息：`ncclGinConnectOnce`（`src/gin/gin_host.cc:80`）用 `bootstrapAllGather` 交换每个 rank 的 GIN 设备数与连接句柄（`:131`、`:165`）；窗口注册同样是集合调用、内部带 barrier（`nccl.cu:136-137` 的注释即此意）。所以所有 rank 必须以相同顺序、相同参数调用这些接口，否则会卡在集合点——这也是 `ElasticBuffer` 构造必须在所有 rank 上以相同配置执行的原因。

拿到 communicator 后，`ElasticBuffer.__init__` 构造 C++ runtime（`deep_ep/buffers/elastic.py:346-354`），后者在 `csrc/elastic/buffer.hpp:107-114`（创建语句在 `:111-114`）创建 `NCCLSymmetricMemoryContext`。这个构造函数（`csrc/kernels/backend/nccl.cu:62-148`）是 DeepEP 与 NCCL 衔接最密集的一段，按真实执行顺序分四步。之所以必须分成四步，是因为存在一条时序依赖链：设备上下文要靠 communicator 查询能力后才能声明；通信域划分排在 `ncclDevCommCreate` 之后执行，但查询本身用的是 Host 侧 communicator（`ncclTeamLsa(comm)`，`nccl.cu:111`），并不依赖设备上下文；内存分配要按域的大小决定形态；窗口注册又必须等内存就绪并让全体 rank 同步，最后才能逐 peer 取 LSA 指针。下表给出这条依赖链的总览，读表时关注「依赖」一列，它解释了为什么不能把四步合并成一次调用。

| 步骤 | 依赖 | 主要产物 |
|------|------|---------|
| 1. 查询能力、声明 GIN 需求 | `comm` 句柄 | `reqs` → `dev_comm` |
| 2. 划分物理域与逻辑域 | 时序上排在 `dev_comm` 之后，查询用 `comm` | `num_scaleout_ranks` / `num_scaleup_ranks` / `is_scaleup_nvlink` |
| 3. 分配对称内存 | 逻辑域大小、CPU 段字节数 | `symmetric_memory->ptr` |
| 4. 注册窗口并取 LSA 指针 | 对称内存、全体 rank 同步 | `window` / `mapped_window_ptr` / `nvl_window_ptrs` |

四步是单向依赖的构造过程，前一步的产物恰好是后一步的输入；因此它们只在 `ElasticBuffer` 构造时执行一次，2.3 节开始的每次 `dispatch` 直接消费第 1、4 步产出的句柄。

**第 1 步：查询能力并声明 GIN 需求。** 第 1 步先确认当前 NCCL 是否具备 GIN 能力，再把 DeepEP 需要的 QP、signal、连接类型等参数写进 `reqs`。下面这段代码要重点看 `:86` 的开关条件、`:92-98` 的六项需求字段，以及末尾 `:108` 的 `ncclDevCommCreate`。

```cpp
// 中文注释为笔记所加（以「笔记：」开头）；以下为 csrc/kernels/backend/nccl.cu:82-108 原文，未省略
    // Initialize NCCL device communicator
    // 笔记：两个 INITIALIZER 宏来自 NCCL core.h:161-166 与 :118-141，用于把结构体清零并填入 magic/version/默认值
    ncclCommProperties props = NCCL_COMM_PROPERTIES_INITIALIZER;
    NCCL_CHECK(ncclCommQueryProperties(comm, &props));
    ncclDevCommRequirements_t reqs = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
    // 笔记：仅多 rank 且未设 EP_DISABLE_GIN 时申请 GIN 资源；NCCL_CHECK 定义于 common/exception.cuh:84-94
    if (num_ranks > 1 and get_env("EP_DISABLE_GIN", 0) == 0) {
        EP_HOST_ASSERT(
            // 笔记：hybrid 模式查 railedGinType（RAIL 连接能力），direct 模式查 ginType（FULL 连接能力）
            (allow_hybrid_mode ? props.railedGinType : props.ginType) != NCCL_GIN_TYPE_NONE and
            "NCCL GIN is unavailable. This is usually due to a network configuration issue, "
            "such as `allow_hybrid_mode=0` (disable direct RDMA kernels) in multi-plane network.");

        reqs.ginContextCount = num_allocated_qps;
        reqs.ginExclusiveContexts = true;
        reqs.ginQueueDepth = kGinQPDepth;
        reqs.ginTrafficClass = sl_idx;
        // Customized RDMA barrier needs extra signals
        // 笔记：信号数按 num_ranks + 4 申请，其中前 num_ranks 个给 barrier，后 4 个给 PP，详见 2.5 节
        reqs.ginSignalCount = num_ranks + 2 * 2;
        reqs.ginConnectionType = allow_hybrid_mode ? NCCL_GIN_CONNECTION_RAIL: NCCL_GIN_CONNECTION_FULL;
    }
// 笔记：:100-106 是条件编译，按 NCCL 版本决定按运行时结构体大小还是按编译期大小分配 dev_comm
#if NCCL_VERSION_CODE >= NCCL_VERSION(2, 31, 0)
    reqs.useRuntimeVersion = true;
    dev_comm.ptr = malloc(props.devCommRuntimeVersionSize);
#else
    EP_HOST_ASSERT(NCCL_VERSION_CODE == nccl_runtime_version and "Prior to NCCL 2.31, NCCL compile-time and runtime versions must be the same. Please re-compile DeepEP.");
    dev_comm.ptr = malloc(sizeof(ncclDevComm_t));
#endif
    EP_HOST_ASSERT(dev_comm.ptr != nullptr);
    // 笔记：把 reqs 交给 NCCL 建立设备侧上下文；声明见 src/include/nccl_device/core.h:195-196
    NCCL_CHECK(ncclDevCommCreate(comm, &reqs, static_cast<ncclDevComm_t*>(dev_comm.ptr)));
```

这一步不搬运任何数据，只把「需要多少个 GIN 上下文、多少 signal、多深的队列、什么连接类型」告诉 NCCL，由 `ncclDevCommCreate` 生成内核可用的 `dev_comm`。

其中几处写法需要展开。`NCCL_CHECK` 是 DeepEP 自己定义的宏（`deep_ep/include/deep_ep/common/exception.cuh:84-94`）：执行 NCCL 调用，返回值不是 `ncclSuccess` 时把错误码与 `ncclGetLastError` 文本包装成 `EPException` 抛出，不要与 NCCL 自带的 `NCCLCHECK`（`src/include/checks.h:148-156`）混淆。两个 `INITIALIZER` 宏（NCCL `src/include/nccl_device/core.h:118-141`、`:161-166`）除清零外还写入 `NCCL_API_MAGIC` 与版本号，NCCL 在 `src/dev_runtime.cc:1466-1509` 校验 magic，因此不能手写结构体初始化。`#if NCCL_VERSION_CODE >= NCCL_VERSION(2, 31, 0)` 是编译期条件：2.31 之前要求编译期与运行时 NCCL 版本严格一致，之后可按 `props.devCommRuntimeVersionSize` 分配，`reqs.useRuntimeVersion = true` 告诉 NCCL 采用运行时布局。`ginSignalCount` 的注释「Guaranteed to start at id=0」见 `core.h:99`，`ginContextCount` 的「This is a hint, the actual context count in the devcomm may not match」见 `core.h:98`，各字段的官方说明另见 `docs/userguide/source/api/device_setup.rst:94-132`。

关键参数的来源也需要交代，避免把它们当成凭空出现的常量：`num_allocated_qps` 是 `ElasticBuffer.__init__` 的参数（`deep_ep/buffers/elastic.py:244` 默认 0 表示自动），在 `:328-335` 按 `allow_hybrid_mode` 与网卡是否支持 fast RDMA atomic 取 65 / 129 / 17，再经 `csrc/elastic/buffer.hpp:87,114` 传入构造函数；`kGinQPDepth = 1024` 是编译期常量（`deep_ep/include/deep_ep/common/compiled.cuh:84`）；`sl_idx` 是 RDMA service level 索引（`elastic.py:243` 默认 3，`:322-324` 可被 `EP_OVERRIDE_RDMA_SL` 覆盖）；`allow_hybrid_mode`（`elastic.py:240` 默认 True）决定 `ginConnectionType` 取 `RAIL` 还是 `FULL`。这两条分支在 NCCL `src/gin/gin_host.cc:141-155` 落实为建链范围：`FULL` 时 `nGinRanks = comm->nRanks`（连接全体 rank，`:141-146`），否则取 `ncclTeamRail(comm)` 并用 `ncclTeamRankToWorld` 换算同 rail 的 rank（`:147-154`）。

**第 2 步：划分物理域与逻辑域。** 第 1 步只声明了资源需求，还没回答「哪些 rank 之间是 NVLink、哪些要走 RDMA」，因此第 2 步用 `ncclTeamLsa(comm)` 查询。`nccl.cu:110-125` 先取 `lsaTeam.nRanks`（`:111-113`）得到物理 NVLink 域大小，再按 `allow_hybrid_mode` 决定逻辑域：hybrid 模式下 `num_scaleout_ranks = num_rdma_ranks`、`num_scaleup_ranks = num_nvl_ranks`（`:118-120`），direct 模式下把全体 rank 视作一个 scaleup 域、`num_scaleout_ranks = 1`（`:121-124`）；`:125` 的 `is_scaleup_nvlink` 标记 scaleup 域是否恰好等于 NVLink 域。这一划分直接决定 2.3 节选择 `dispatch.cuh` 还是 `hybrid_dispatch.cuh`。

**第 3 步：分配对称内存。** 域划分完成后，内存形态才能确定：CPU 段是否存在、hybrid 模式下要映射几个 rank 的 CPU 段，都依赖第 2 步的 `num_scaleup_ranks`。`nccl.cu:127-132` 调用 `symmetric::alloc`（`csrc/kernels/backend/symmetric.hpp:291-317`），按 CPU 段字节数选择三种实现之一（详见 2.7）。最基础的实现直接包一层 NCCL 的 `ncclMemAlloc`，下面这段代码重点看两处对齐断言与 `:128` 的分配调用。

```cpp
// 中文注释为笔记所加（以「笔记：」开头）；以下为 csrc/kernels/backend/symmetric.hpp:123-132 节选，省略 :134-140 的析构函数
// Wraps ncclMemAlloc/ncclMemFree (pure GPU, current default)
class GPUSymmetricMemory final : public SymmetricMemory {
public:
    explicit GPUSymmetricMemory(const int64_t& num_bytes) {
        // 笔记：kNumAlignmentBytes = 2097152（2 MB），定义于 symmetric.hpp:16
        EP_HOST_ASSERT(num_bytes > 0 and num_bytes % kNumAlignmentBytes == 0);
        // 笔记：ncclMemAlloc 声明于 src/nccl.h.in:156，由 NCCL 分配并保证对称语义
        NCCL_CHECK(ncclMemAlloc(&ptr, num_bytes));
        // 笔记：分配后再校验返回地址本身也满足 2 MB 对齐
        EP_HOST_ASSERT(reinterpret_cast<uint64_t>(ptr) % kNumAlignmentBytes == 0);
        this->num_bytes = num_bytes;
        this->num_gpu_bytes = num_bytes;
    }
```

`2097152 = 2 × 1024 × 1024` 字节，`num_bytes % kNumAlignmentBytes == 0` 要求请求大小是它的整数倍；这是后续窗口注册与各 rank 统一地址换算的前提，而不只是分配器的偏好。

**第 4 步：注册窗口并取 LSA 指针。** 内存就绪后还差最后一步：让 NCCL 把这段内存纳入所有 rank 共享的窗口，并取回本进程可直接使用的地址。下面这段代码重点看 `:140` 的注册调用与 `:141,145-147` 两次 `ncclGetLsaDevicePointer` 的差别。

```cpp
// 中文注释为笔记所加（以「笔记：」开头）；以下为 csrc/kernels/backend/nccl.cu:134-147 原文，未省略
    // Create window
    // NOTES: `ncclCommWindowRegister` is collective: it internally calls bootstrapBarrier
    // across all ranks, so no explicit barrier is needed after this call.
    // 笔记：注册是集合操作，内部已做跨 rank 同步，因此调用后无需再写显式 barrier
    raw_window_ptr = this->symmetric_memory->ptr;
    this->num_gpu_bytes = this->symmetric_memory->num_gpu_bytes;
    this->num_cpu_bytes = this->symmetric_memory->num_cpu_bytes;
    // 笔记：NCCL_WIN_STRICT_ORDERING 是 #define 宏（src/nccl.h.in:66），值为 0x02，要求严格顺序
    NCCL_CHECK(ncclCommWindowRegister(comm, raw_window_ptr, this->symmetric_memory->num_bytes, &window, NCCL_WIN_STRICT_ORDERING));
    // 笔记：先取本 rank 在 LSA 域内该窗口的映射地址，作为后续偏移计算的基准
    NCCL_CHECK(ncclGetLsaDevicePointer(window, 0, nvl_rank_idx, &mapped_window_ptr));

    // Get LSA pointers for all LSA peers
    // TODO: check whether this is correct for network with RDMA
    // 笔记：再为每个 LSA peer 各取一次，循环变量 i 是 NVLink 域内 rank 编号
    nvl_window_ptrs.resize(num_nvl_ranks);
    for (int i = 0; i < num_nvl_ranks; ++ i)
        NCCL_CHECK(ncclGetLsaDevicePointer(window, 0, i, &nvl_window_ptrs[i]));
```

`mapped_window_ptr` 用于把窗口内任一指针换算成相对偏移（`nccl.cu:150-153` 的 `get_sym_ptr`），`nvl_window_ptrs[i]` 则是逐个 peer 的窗口基址表，两者都与 `nvl_rank_idx` 一样来自 `ncclTeamLsa`（`:111-112`）。注意窗口注册标志 `NCCL_WIN_STRICT_ORDERING` 不是枚举，而是 `src/nccl.h.in:63-66` 里的 `#define`，同组还有 `NCCL_WIN_DEFAULT 0x00` 与 `NCCL_WIN_COLL_SYMMETRIC 0x01`。

两个 NCCL API 的作用不同，下表回答「注册与取指针各自做什么」，读表时关注「作用」一列。

| API | 声明位置 | 作用 |
|-----|---------|------|
| `ncclCommWindowRegister` | `src/nccl.h.in:350-351` | 把对称内存注册为 window；内部跨所有 rank 做 bootstrapBarrier，是集合操作 |
| `ncclGetLsaDevicePointer` | `src/include/nccl_device/core.h:202-203` | 返回本进程 VA 空间中指向 LSA 域内第 i 个 GPU 该窗口的指针 |

注册是一次集合操作，负责建立全局视图；取指针是逐 peer 的本地查询，负责把视图变成可参与地址算术的具体地址。

LSA 的定义见 `docs/userguide/source/usage/deviceapi.rst:13`（Load/Store Accessible），GIN 设计文档 `docs/contrib/GIN/NCCL_Gin_and_Symmetric_Memory/NCCL_Gin_and_Symmetric_Memory.md:94` 写作 Load/Store Access，指同节点内对其他 GPU 内存的直接 load/store 访问能力。窗口注册后由 NCCL 建立统一的对称 VA 视图（`docs/contrib/GIN/NCCL_Gin_and_Symmetric_Memory/NCCL_Gin_and_Symmetric_Memory.md:306-309`），把各 peer 的物理段映射进本进程的 VA（`NCCL_Gin_and_Symmetric_Memory.md:232`、`:243`、`:265-266`），设备侧访问 peer 的窗口因此只需 `lsaFlatBase + peer*stride + offset` 这样的地址算术（`NCCL_Gin_and_Symmetric_Memory.md:289-290`），无需 CPU 参与。`nvl_window_ptrs[i]` 就是这张地址表在 Host 侧的缓存。

到这四步结束，初始化期完成：设备侧拿到了 `dev_comm`、`window`、以及机内各 peer 的窗口基址。后面每次 `dispatch` 都复用这些资源，2.3 节接着进入调用期。

### 2.3 调用期：从 `dispatch()` 到内核启动

上一节把初始化期资源准备完毕，本节回答「每次调用时 Host 侧做了什么、内核是怎么被编译出来的」。它从 2.2 节的结论引出：控制面只需一次，调用期只做参数整理与启动。读完本小节应能回答：Python 层整理哪些参数、C++ 启动器如何填 `Args`、JIT 三步各自由哪个文件实现、以及运行期才知道的信息如何变成编译期常量。1.4 节说明了改成 JIT 的动机与代价，本节把这条链路从头走到尾。

现在进入每次调用的路径。Python 侧 `ElasticBuffer.dispatch`（`deep_ep/buffers/elastic.py:855-1033`）先做参数整理：自动推断 SM 与 QP 数（`:926-930`，未指定时调用 `get_theoretical_num_sms` / `get_theoretical_num_qps`，并断言 `num_qps <= self.num_allocated_qps`）、解包 FP8 的 `(x, sf)`（`:932-933`，FP8 是 8 位浮点格式，输入为「数据张量 + SF 缩放因子张量」的二元组）、复用已有 `handle` 中的缓存布局（`:937-956`），然后把一长串参数交给 C++ runtime（`:976`）。下面这段代码重点看 `:964-976` 的返回值解包与 `:976` 的调用入口。

```python
# 中文注释为笔记所加（以「笔记：」开头）；以下为 deep_ep/buffers/elastic.py:963-976 节选，省略 :977-996 的 cached 参数与调用期选项
        # Do dispatch
        # 笔记：左侧元组是 C++ runtime 一次返回的全部产物，前四个是接收张量，其余是布局与元数据
        (recv_x, recv_sf,
         recv_topk_idx, recv_topk_weights,
         cloned_topk_idx,
         num_recv_tokens, num_expanded_tokens,
         num_recv_tokens_per_expert_list,
         psum_num_recv_tokens_per_scaleup_rank,
         psum_num_recv_tokens_per_expert,
         num_unaligned_recv_tokens_per_expert,
         recv_src_metadata,
         dst_buffer_slot_idx,
         token_metadata_at_forward,
         channel_linked_list,
         event) = self.runtime.dispatch(x, sf, topk_idx, topk_weights,
                                        cumulative_local_expert_recv_stats,
```

Python 层不改变算法，只是把「本步的张量、上一步的缓存布局、SM/QP 数、事件与同步选项」整理成一次调用；`:977-987` 继续传入 10 个 `cached_*` 参数，`:988-996` 传入 `num_max_tokens_per_rank`、`num_experts`、`num_sms`、`num_qps` 与 `do_cpu_sync` 等，这些字段的来源见 2.6 节的 `EPHandle`。

pybind 把 `runtime.dispatch` 绑定到 C++ 的 `ElasticBuffer::dispatch`（`csrc/elastic/buffer.hpp:1364`）。后者（`buffer.hpp:702` 起）负责校验缓冲区大小（`:962-966`）、清理 Host workspace（`:968-976`，把接收计数清零并以 `std::atomic_thread_fence` 发布），再把 `nccl_context->dev_comm`、`window`、各类布局指针一起传给 `launch_dispatch`（`:980-1003`）。注意这里传的是 2.2 节初始化好的句柄，说明单次调用不再触碰 NCCL 的控制面。

`launch_dispatch`（`csrc/kernels/elastic/dispatch.hpp:141-230`）是 Host 侧启动器，做三件事：按共享内存容量算出 warp 分工（`:170-196`）、填充 `DispatchRuntime::Args`（`:199-226`）、执行 JIT 三步。下面这三行是全章的关键衔接，重点看 `generate` / `build` / `launch` 各自接收什么。

```cpp
// 中文注释为笔记所加（以「笔记：」开头）；以下为 csrc/kernels/elastic/dispatch.hpp:227-229 原文，未省略
    // 笔记：generate 由基类 LaunchRuntime::generate 提供（csrc/jit/launch_runtime.hpp:33-46），内部调用派生类 generate_impl
    const auto code = DispatchRuntime::generate(args);
    // 笔记：build 查缓存、必要时调用 NVCC 生成 CUBIN 并加载（csrc/jit/compiler.hpp:111-160）
    const auto runtime = jit::compiler->build("dispatch", code);
    // 笔记：launch 由 LaunchRuntime::launch 构造启动配置后调用派生类 launch_impl（launch_runtime.hpp:49-71）
    DispatchRuntime::launch(runtime, args, stream);
```

运行期才知道的参数先被拼成源码，再交给编译器生成可加载内核，最后才启动；这三步分别落在 `csrc/jit/launch_runtime.hpp`、`csrc/jit/compiler.hpp` 与 `dispatch.hpp:91-127`。

V2 的内核是**运行期 JIT 编译**的（`README.md:13`），包级初始化 `deep_ep/__init__.py:71-84` 的 `init_jit` 会把 CUDA/NCCL 根路径传给 C++ 编译器对象。`generate` 并非凭空生成算法，而是把运行期才知道的模板参数拼成一段仅用于实例化的源码（`dispatch.hpp:51-89` 的 `generate_impl`）。下面这段代码要重点看三处：`R"(` 原始字符串、`{}` 与 `{{}}` 的区别、以及 `reinterpret_cast<void*>(&{})` 取地址。

{% raw %}
```cpp
// 中文注释为笔记所加（以「笔记：」开头）；以下为 csrc/kernels/elastic/dispatch.hpp:80-88 原文，未省略
return fmt::format(R"(
#include <deep_ep/impls/{}.cuh>

using namespace deep_ep::elastic;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&{});
}}
)", header_name, func_name);
```
{% endraw %}

这段源码没有任何算法语句，唯一作用是让 NVCC 实例化 `func_name` 指定的模板特化，并在 CUBIN 里留下该 kernel 的符号。

几个语法点分开看。`R"( ... )"` 是 C++11 的原始字符串字面量：括号之间的内容按字面保留，引号、反斜杠与换行都不需要转义。这里要生成的正是一段含 `#include`、引号和换行的 CUDA 源码，若用普通字符串字面量，就得写成一行并逐处插入 `\n` 与 `\"`，可读性差且容易漏转义。`{}` 是 `fmt::format` 的占位符，按实参顺序替换为 `header_name` 与 `func_name`；`{{` 与 `}}` 是 fmt 的转义，输出单个字面量花括号，用来构造 `static void __instantiate_kernel() { ... }` 的函数体。`&{}` 对模板特化取地址，`static` 让这个仅用于实例化的函数只在本翻译单元可见。

变量来源与语法无关，单独说明。`header_name` 按 `num_scaleout_ranks == 1` 选择：单机（direct 模式）取 `dispatch`，跨机（hybrid 模式）取 `hybrid_dispatch`（`dispatch.hpp:53-54`、`:67`）。`func_name` 是模板特化的完整字符串，`dispatch_impl<...>` 由 15 个实参拼成、`hybrid_dispatch_impl<...>` 由 16 个实参拼成（`:55-77`），实参涵盖是否 NVLink、是否 CPU 同步、是否复用槽位、SM 与 warp 数、域大小、token 布局、专家与 top-k、QP 数与超时周期，具体顺序对照 `dispatch.cuh:17-30` 的模板参数即可。`num_timeout_cycles` 是其中之一，来源链是 `elastic.py:245` 的 `num_gpu_timeout_secs` 经 `buffer.hpp:121-123` 乘以 GPU 时钟率变成周期数，再由 `dispatch.hpp:210` 填入 `Args`。

`reinterpret_cast<void*>(&func_name)` 单独看也有必要：`csrc/jit/kernel_runtime.hpp:31-55` 用 `cuobjdump -symbols` 从 CUBIN 中找出唯一的 kernel 符号，而单纯 `#include` 模板定义不会产生任何 kernel；取地址迫使编译器实例化并保留该符号。

`generate` 与 `build` 的实现如下。`generate` 是基类 `jit::LaunchRuntime::generate`（`csrc/jit/launch_runtime.hpp:33-46`），先调用派生类 `DispatchRuntime::generate_impl`（`:34`），再把 include 部分的哈希写到源码首行（`:37-42`）。`build`（`csrc/jit/compiler.hpp:111-160`）按 `name$$signature$$flags$$code` 计算缓存键（`:112-113`），命中 `kernel_runtime_cache` 就直接返回（`:115-117`）；未命中时把源码写入临时目录，调用 `NVCCCompiler::compile`（`:222-262`）执行 `nvcc ... -cubin -o ...`（`:232-233`），随后 `fsync_dir`（`:141`）并以 `std::filesystem::rename` 原子重命名整个缓存目录（`:143-154`），最后在 `KernelRuntime` 构造时加载 CUBIN（`csrc/jit/handle.hpp:36` 的 `cudaLibraryLoadFromFile`，或 Driver API 路径 `:97` 的 `lazy_cuModuleLoad`）。默认编译器对象就是 `NVCCCompiler`（`compiler.hpp:265-267`），可用 `EP_JIT_NVCC_COMPILER` 覆盖（`README.md:347`）。

这样既避免了安装期编译，又让内核里的循环边界、warp 数量都是编译期常量。配合 `if constexpr` 使用效果更明显：`dispatch.cuh:338` 的 `if constexpr (kReuseSlotIndices)` 与 `:382` 的 `if constexpr (not kIsScaleupNVLink)` 都在编译期裁掉不成立的分支，运行期不留判断指令；`reuse_slot_indices` 来自 `dispatch.hpp:176` 的 `cached_mode`，`is_scaleup_nvlink` 来自 `nccl.cu:125`，两者都在 2.4、2.6 节出现。至此调用期的 Host 侧工作结束，下一节进入内核内部。

### 2.4 内核期：`dispatch_impl` 的三个阶段

上一节把模板特化编译并启动，本节回答「内核拿到逐 token 的路由后怎样算出接收布局并搬运数据」。它从 2.3 节的结论引出：既然 `topk_idx` 只在运行期可知、布局又必须精确，内核就必须自己计算，而不能依赖 Host 预先排好。读完本小节应能回答：三个阶段各自解决什么、哪些 warp 参与、产物被谁使用、以及机内与跨机两条数据路径如何分流。1.4 节提到 V2 把资源单位从 block 换成 warp，本节的第 1 阶段正是这种分工的落点。

`dispatch_impl`（`deep_ep/include/deep_ep/impls/dispatch.cuh:17-45`，模板参数在 `:17-30`、`__global__` 函数声明在 `:31-45`、函数体至 `:409`）的模板参数就是上一节 JIT 拼进去的那些，内核签名接收 `x`、`topk_idx`、workspace、缓冲区以及 `ncclDevComm_t` / `ncclWindow_t`。内核内部按 warp 角色分三段，这样分段的动机是一条数据依赖：不知道各 rank 收多少 token，就无法确定接收区的分段；没有分段偏移，就无法给 token 分配目标 slot；slot 未定，数据搬运就不能开始；搬运完成还需要一个全体 rank 的到达保证。下表给出各段的职责与产物，读表时关注「产物」一列，它串起了后面的 `EPHandle` 与 combine。

| 阶段 | 参与的 warp | 职责 | 产物 |
|------|------------|------|------|
| 1. 计数与通知 | `warp_idx < kNumNotifyWarps` | 统计每个 token 的目标 rank/expert，全 SM 归约，把计数发给各 rank | `rank_count` / `expert_count` |
| 2. 前缀和 | SM 0 的 warp 0/1 | 由计数算接收布局的起始偏移 | `psum_num_recv_tokens_per_*` |
| 3. 数据搬运 | 其余 dispatch warps | TMA 装入共享内存、分配目标 slot、按路径发出数据 | 接收缓冲区中的 token |
| 收尾 | 全体 | `gpu_barrier` 确认数据到达 | 可安全读取的接收区 |

第 1 阶段产生「量」，第 2 阶段把「量」变成「位置」，第 3 阶段按「位置」搬运，收尾阶段保证搬运已完成。另外只有 SM 0 的 notify warps 继续执行等待、对齐、前缀和与写 Host workspace，其他 SM 的 notify warps 在 `:79-115` 的规约后即结束，`kNumNotifyWarps = 4` 定义在 `dispatch.hpp:130`。

这里有两处容易误解。其一，两组 warp 是**并行**的，不是先后阶段：notify warps 与 dispatch warps 在同一内核里各自循环，唯一的共同同步点是内核入口的 `gpu_barrier`（`:74-76`，tag 为 `kDispatchTag0`），之后互不等待；dispatch warp 也会自己读 `topk_idx`（`:318-320`），因为搬运时必须知道当前 token 的目标，notify 的统计结果并不是它的输入。其二，计数的用途在接收端而非发送端：dispatch warp 分配 slot 用的是 workspace 中按目标 rank 索引的原子计数器（`:344-345`），只需保证「同一目标 rank 的 slot 不重复」；而接收端每段实际用了多少槽位、输出张量按 expert 分组时各段起止在哪，必须由全体发送方的发送量汇总得到，所以计数只能由 notify warps 跨 block、跨 rank 汇总（`:110-178`），再用前缀和变成偏移（`:232-257`）。

这里先把 slot 交代清楚，后文的搬运、copy epilogue、`EPHandle` 与 combine 都会用到它。接收缓冲区是一块按源 rank 分段的定长数组，不是按到达顺序追加的队列：`layout::BufferLayout`（`deep_ep/include/deep_ep/common/layout.cuh:252-311`）把它分为 `num_ranks` 段，每段对应一个源 rank，段内是 `num_max_tokens_per_rank` 个等长槽位，槽位字节数由 `TokenLayout` 决定，hidden、SF、top-k 索引与权重、源元数据都随槽位存放（`layout.cuh:202-209` 的 `get_num_bytes`）。所以「某源 rank 发来的 token」在接收端的地址由两项固定偏移相加得到：段偏移来自 `get_rank_buffer`（`layout.cuh:289-293`，步长为「段内槽位数 × 单槽字节数」），段内偏移来自 `get_token_buffer`（`layout.cuh:306-311`，步长为一个槽位的字节数）。段容量够用的依据在 Host 侧断言 `num_tokens <= num_max_tokens_per_rank`（`csrc/elastic/buffer.hpp:756`）：一个源 rank 最多发这么多 token，恰好填满自己那一段。

槽位号在搬运前由发送方分配（`dispatch.cuh:336-351`）：先用 `ptx::deduplicate` 去掉「同一 token 的多个 top-k 选择落在同一 rank」造成的重复，再对 `workspace_layout.get_scaleup_atomic_sender_counter() + 目标 rank` 做一次 `atomicAdd`（`:344-345`），返回值即段内槽位号。计数器按目标 rank 分格（`layout.cuh:111-114`），不同目标 rank 的分配互不影响；段内只要号不重复就不会互相覆盖，取号覆盖 `0..该源 rank 的 token 数-1` 是「每个 token 恰好取一次号」的自然结果，不需要额外维护。非缓存模式下收尾处的 `:405-408` 把计数器清零，下一轮重新从 0 开始。

写回 `dst_buffer_slot_idx` 的值不是段内槽位号，而是「发送方 rank × 段长 + 段内槽位」（`:346-349`），读回时再减去同一个乘积还原（`:341-342`）。这样单个整数同时表达了「落在哪一段」与「段内第几个」，因为接收端地址正是这两部分之和。缓存 handle 场景下这个编码被直接复用：`if constexpr (kReuseSlotIndices)` 分支（`:338-342`）跳过原子分配、沿用上一轮的槽号，既省掉一次原子操作，也让两轮把同一 token 放在同一位置——原子计数按到达顺序发号，本身不保证可重复。

要区分两点：槽位号只保证位置不重叠，不保证顺序稳定。非缓存模式下接收端的 token 顺序就是原子到达顺序，而 copy epilogue 是按「先段、再段内槽位」遍历的（`dispatch_copy_epilogue.cuh:68-81`），两者不一致，所以 `deterministic_sort`（2.6 节）要以 `recv_src_metadata` 第一列的源 token 编号为键重排输出与元数据（`elastic.py:122-133`、`:149-154`）；缓存模式下位置已由上一轮固定，展开模式的 copy epilogue 直接从 `recv_src_metadata` 的第 `2 + lane` 列读出目标位置（`dispatch_copy_epilogue.cuh:117-119`），非展开模式的目标位置则仍是接收序号 `i`（`:116`）。

**notify warp 做什么，为什么单独设。** 这一组 warp 不碰数据，只做统计与通知，职责横跨逐 token 统计、跨 block 与跨 rank 汇总、等待对端后求和对齐、以及前缀和与 Host 回传（下面按阶段展开）。名字里的 notify 指它的核心动作：把本 rank 的接收量写给各对端，同时读回对端写给自己的计数。把它单独交给每个 block 的 4 个 warp（`kNumNotifyWarps`，`csrc/kernels/elastic/dispatch.hpp:130`）而不是让所有 warp 分摊，原因是计数是全局依赖、搬运只需要本地依赖：分开之后，dispatch warp 不必等统计完成就能取槽位、发数据；相比 V1 用专用 SM 承担同一职责，V2 把它压到 warp 粒度，省下的 SM 可以给搬运或计算。

**第 1 阶段：运行时动态计数**（`dispatch.cuh:79-115`）。参与统计的是上一段所说的 notify warps（1.2 节定义的角色）。它们逐 token 读 `topk_idx`，用共享内存原子加统计「每个 expert 收到几个 token」和「每个 rank 收到几个 token」，后者对同一 token 的多个专家做去重。下面这段代码要重点看 `:98-99` 的 lane 分工、`:101` 的专家计数与 `:105-106` 的去重计数。

```cpp
// 中文注释为笔记所加（以「笔记：」开头）；以下为 deep_ep/include/deep_ep/impls/dispatch.cuh:98-106 原文，未省略
            // Expert choice can not be redundant
            // NOTES: no assertions here as they are expensive
            // 笔记：一个 warp 有 32 个 lane，kNumTopk <= 32（:93 断言），每个 lane 负责该 token 的一个 top-k 专家
            const auto dst_expert_idx = lane_idx < kNumTopk ?
                static_cast<int>(__ldg(topk_idx + i * kNumTopk + lane_idx)) : -1;
            // 笔记：atomicAdd_block 是 block 作用域原子加，这里作用于共享内存中的 expert_count
            if (dst_expert_idx >= 0)
                atomicAdd_block(expert_count + dst_expert_idx, 1);

            // Rank choice should do deduplication here
            // 笔记：kNumExpertsPerRank = kNumExperts / kNumRanks（:46），把专家编号换算成目标 rank
            const auto dst_rank_idx = dst_expert_idx >= 0 ? dst_expert_idx / kNumExpertsPerRank : -1;
            if (ptx::deduplicate(dst_rank_idx, lane_idx) and dst_rank_idx >= 0)
                atomicAdd_block(rank_count + dst_rank_idx, 1);
```

每个 top-k 选择都给对应 expert 计数加 1，但一个 token 的多个专家可能落在同一 rank，因此 rank 计数必须先去重再加，否则接收端会多算一个 slot。

这里两个 CUDA 内建与一个库函数需要展开。`__ldg` 是只读数据缓存加载（等价 PTX `ld.global.nc`，库内封装见 `deep_ep/include/deep_ep/common/ptx.cuh:244-246`），适用于 `topk_idx` 这种内核期间不会被修改的全局输入；`atomicAdd_block` 是 block 作用域的原子加，本工程中作用于动态共享内存（`dispatch.cuh:59` 的 `extern __shared__`、`:86` 把 `rank_count` / `expert_count` 指向该区域），不涉及全局内存。`ptx::deduplicate` 的实现是 `ptx.cuh:419-421`：先用 `__match_any_sync(0xffffffff, value)`（`:394-396`）得到「与本 lane 取值相同的所有 lane」的 32 位掩码，再用 `bfind.u32`（`:412-417`，等价 `31 - __clz(mask)`）取掩码中最高置位的 lane 编号，只有该 lane 返回 `true`。代入一个具体例子：若 lane 0..3 的 `dst_rank_idx` 依次是 `1, 1, 3, -1`，则 `match(1) = 0b0011`、最高置位 lane 为 1，`match(3) = 0b0100`、最高置位 lane 为 2，其余 lane 对 `-1` 的掩码最高位为 31；因此只有 lane 1 与 lane 2 通过，配合 `dst_rank_idx >= 0` 过滤，rank 1 与 rank 3 各被计一次。

计数随后要发给各对端，这里按数据形态分成两类：`dispatch.cuh:151-158` 用 `gin.put_value<team_t>` 把 rank 计数逐个写到各 peer 的 workspace（`:157` 另传 `ncclGinOptFlagsAggregateRequests`），`:161-170` 在 NVLink 可达时同样用 `put_value` 逐元素写 expert 计数，而 `:171-177` 的 RDMA 分支改用 `gin.put<team_t>` 把整段计数值批量拷到对端（`:176`）——两段合起来才是 `:151-178` 的完整通知过程，不能笼统说成「全部用 put_value」。这就是**用 GIN 完成控制信息的交换**。SM 0 还负责等待对端计数、对齐 expert 数量、写 Host workspace（`:183-230`）：`:215` 的 `expert_count[i] = math::align(sum, kExpertAlignment)` 把每个专家的 token 数对齐到 `kExpertAlignment` 的倍数，`:224` 的 `if constexpr (kDoCPUSync)` 决定要不要把计数写进 mapped host workspace 供 CPU 读取。

**第 2 阶段：前缀和定位**（`dispatch.cuh:232-257`）。第 1 阶段得到的是「各段有多少个 token」，本阶段把它换算成「各段从哪里开始」。`do_psum`（`:234-250`）用 `ptx::warp_inclusive_sum` 做 warp 内前缀和，warp 0 对 rank 计数做包含式前缀和写入 `psum_num_recv_tokens_per_scaleup_rank`（`:251-253`），warp 1 对 expert 计数做排他式前缀和写入 `psum_num_recv_tokens_per_expert`（`:254-256`）。这两个数组的语义写在 `EPHandle` 的 docstring（`deep_ep/buffers/elastic.py:38-48`）：前者最后一项等于接收 token 总数，且同一 token 的多个专家落在同一 rank 时只计一次；后者按 `expert_alignment` 填充。它们是后面 copy epilogue 内核与用户侧 `EPHandle` 判断「某 rank 的 token 放在接收缓冲区哪一段」的依据，也是不规则布局得以精确定位的关键。

由此可以回答一个时序问题：dispatch warps 开始搬运时，前缀和可能还没算完，为什么不会写错位置。原因是数据分两阶段落位。dispatch 阶段只把 token 写进目标 rank 接收缓冲区的空闲 slot，slot 由原子计数器分配，地址是布局中的固定偏移（`:266-268`、`:373-374`），不依赖 `psum`；`psum` 供随后的 copy epilogue 使用，它由 `:403` 的 Programmatic Dependent Launch 启动，负责把接收缓冲区按 `psum` 整理成用户张量（`csrc/kernels/elastic/dispatch.hpp:232-340`）。所以搬运可以先于布局完成，但内核结束必须等齐：`:397-400` 的 `gpu_barrier` 要求全体 warp 参与，notify 的计数交换与前缀和在此之前完成。若对端计数迟迟不到，notify 会卡在 `:183-201` 的等待（带超时诊断），dispatch warps 仍可继续搬运，代价是内核收尾被拖住。

**第 3 阶段：逐 token 搬运与路径分流**（`dispatch.cuh:259-395`）。偏移确定后，dispatch warps 才能开始搬运。每个 warp 先按 `comm::get_qp_mode` 取自己的 QP 与共享模式，构造 `NCCLGin`（`:67-71`，这层封装在 2.5 节展开）；随后循环处理 token：用 TMA 把 hidden 与 SF 搬入共享内存（`:283-312`，`tma_load_1d` 封装在 `ptx.cuh:124-136`，用 mbarrier 的完成字节数通知；SF 部分走 `cp_async`）、读 top-k 索引（`:314-326`）、用原子计数分配目标 slot（`:336-351`）。`atomicAdd` 作用于 workspace 中的发送计数器（`:345`），`if constexpr (kReuseSlotIndices)`（`:338-342`）则在传入缓存 handle 时直接读取上次的 `dst_buffer_slot_idx`，跳过重新计数。

搬运的最后按目标 rank 是否在 NVLink 域内分两条路。下面这段代码要重点看 `:373-375` 的 `get_sym_ptr` 判定、`:376-378` 的 TMA 直写与 `:381-393` 的 RDMA 分支。

```cpp
// 中文注释为笔记所加（以「笔记：」开头）；以下为 deep_ep/include/deep_ep/impls/dispatch.cuh:371-393 原文，未省略
            // Issue TMA NVLink stores
            EP_STATIC_ASSERT(kNumTopk <= 32, "Invalid top-k selection");
            // 笔记：get_sym_ptr 返回非空表示目标 rank 可用对称指针直达，否则走 RDMA
            const auto dst_ptr = stored_dst_slot_idx >= 0 ?
                gin.get_sym_ptr<team_t>(recv_buffer.get_token_buffer(stored_dst_slot_idx).get_base_ptr(), stored_dst_rank_idx) :
                nullptr;
            if (dst_ptr != nullptr)
                // 笔记：tma_store_1d 对应 cp.async.bulk.global.shared::cta（ptx.cuh:138-148），异步写对端窗口
                ptx::tma_store_1d(dst_ptr, tma_buffer.get_base_ptr(), tma_buffer.get_num_bytes<false>());
            // 笔记：commit 把已发出的 store 封成一个 bulk_group，供后续 wait 追踪（ptx.cuh:150-152）
            ptx::tma_store_commit();
            __syncwarp();

            // Issue RDMA put
            // 笔记：if constexpr 是编译期分支，纯 NVLink 模式下这一段被整体裁掉
            if constexpr (not kIsScaleupNVLink) {
                // Wait the send buffer store to arrive
                // 笔记：<1> 表示等到只剩 1 个未完成 group（ptx.cuh:114-117），即先让 send buffer 那批 store 落定
                ptx::tma_store_wait<1>();
                __syncwarp();

                // NOTES: we should skip the NVLink accessible ranks
                if (stored_dst_slot_idx >= 0 and dst_ptr == nullptr) {
                    // 笔记：数据先由 :362-369 落到本地 send buffer，再由 GIN put 经 RDMA 写到对端窗口
                    gin.put<team_t>(recv_buffer.get_token_buffer(stored_dst_slot_idx).get_base_ptr(),
                                    send_buffer_ptr, tma_buffer.get_num_bytes<false>(), stored_dst_rank_idx);
                }
                __syncwarp();
            }
```

`get_sym_ptr` 返回非空表示目标在同 NVLink 域内，直接用 TMA store 写对端窗口；返回空则把数据先落到本地 send buffer（`:362-369`），再由 `gin.put` 经网卡 RDMA 写过去。两条路径互斥，`dst_ptr == nullptr` 就是 RDMA 分支的判定条件。这正是 1.3 节所说「V2 底层仍按拓扑分流」的落点，其判定依据来自 `NCCLGin` 封装，2.5 节展开。

最后 `comm::gpu_barrier`（`dispatch.cuh:397-400`，用 `comm::kDispatchTag1`）确认所有 rank 的数据到达；`:403` 的 `cudaTriggerProgrammaticLaunchCompletion()` 用于 Programmatic Dependent Launch，通知 CUDA 后续的 copy epilogue 内核可以提前启动（该内核的 JIT 运行时见 `csrc/kernels/elastic/dispatch.hpp:232-340`），`:405-408` 清理本轮的原子计数器。至此内核产出接收缓冲区与布局信息，下一节展开它依赖的 `NCCLGin` 封装。

### 2.5 设备侧 GIN 封装：Team 判定与两条数据路径

上一节出现了 `NCCLGin::put` / `get_sym_ptr` / `put_value`，也留下了「分流判定依据」这个未闭合点；1.3 节末同样预告过 `is_nvlink_accessible` 的作用，本节一并回答：DeepEP 如何把 NCCL 设备侧 GIN API 包装成「按目标 rank 自动选路」的接口。1.4 节把这次后端切换概括为「更轻量」，轻量之后的实现代价就集中在这一层封装上。读完本小节应能回答：三个 Team 各自的 rank 集合、对称指针何时可用、各封装方法映射到哪个 NCCL API、以及 QP 与 warp 的对应关系。代码在 `deep_ep/include/deep_ep/common/handle.cuh`。

先交代术语。Team 是 communicator 内的 rank 子集（`src/include/nccl_device/core.h:45-47` 的 `ncclTeam { nRanks, rank, stride; }`），NCCL 预定义 World（全体 rank）、Lsa（同 NVLink 域）、Rail 三个，`core.h:55-57` 定义对应的 tag 类型 `ncclTeamTagWorld` / `ncclTeamTagLsa` / `ncclTeamTagRail`。rail 的定义是「在各 LSA 域内编号相同的 peer 集合」（`docs/userguide/source/usage/deviceapi.rst:221-222`）：它从每个 LSA 域（通常是一个节点内的 NVLink 域）中挑出 local rank 为 n 的 GPU 组成一个 team，因此 rail team 与 LSA team 正交，stride 等于 LSA 域大小而不是 1（同文件 `:224-226`）。

两节点各 8 卡的例子：LSA 是 {0..7} 与 {8..15} 两个域，rail 0 是 {0, 8}、rail 1 是 {1, 9}，其余类推，每个 rail 的 stride 为 8。物理上这对应常见的 rail-optimized 布线：每个节点的第 n 块 GPU 接第 n 个网卡与 leaf 交换机平面，跨节点同编号 GPU 之间只经过一层交换，不同编号之间要过 spine。NCCL 文档把这一点写成假设——「本地 LSA 域内的 rank n 与所有远端 LSA 域的对应 rank n 有直接网络连通」（`:226-228`）。

这也是 DeepEP 在 hybrid 模式下把 GIN 连接类型设为 RAIL 的原因（`nccl.cu:98`）：只与同 rail 的 peer 建链，跨机连接数从「每个远端 rank 一条」降到「每个远端节点一条」，建链与句柄数量随之下降（`src/gin/gin_host.cc:147-154` 用 `ncclTeamRail` 与 `ncclTeamRankToWorld` 换算）。需要注意，rail 是 NCCL 按 local rank 对齐得出的**逻辑**集合，是否真的落在同一交换平面取决于实际布线与拓扑发现；文档给出的是常见部署的假设，不是强制保证。单节点时 rail 退化，只有跨节点才有意义。

构造时（`handle.cuh:11-35`）保存 `ncclDevComm_t` 与 `ncclWindow_t`，用 `qp_idx` 构造 NCCL 提供的 `ncclGin` 对象，并一次性取好三个 Team 与本 rank 的 LSA 窗口基址。下面这段代码重点看初始化列表里三个 Team 的取得方式与 `:34` 的 `lsa_base_ptr`。

```cpp
// 中文注释为笔记所加（以「笔记：」开头）；以下为 deep_ep/include/deep_ep/common/handle.cuh:26-35 原文，未省略
    __device__ __forceinline__
    // 笔记：qp_idx 来自 comm::get_qp_mode；resource_sharing_mode 默认 NCCL_GIN_RESOURCE_SHARING_GPU（GPU 级共享）
    NCCLGin(const ncclDevComm_t& nccl_dev_comm, const ncclWindow_t& nccl_window,
            const int& qp_idx = 0,
            const ncclGinResourceSharingMode& resource_sharing_mode = NCCL_GIN_RESOURCE_SHARING_GPU):
        nccl_dev_comm(nccl_dev_comm), nccl_window(nccl_window),
        // 笔记：ncclGin 是 NCCL 设备侧 GIN 句柄（src/include/nccl_device/gin.h:120 的类型别名）
        gin(ncclGin(nccl_dev_comm, qp_idx, resource_sharing_mode)),
        team_world(ncclTeamWorld(nccl_dev_comm)), team_lsa(ncclTeamLsa(nccl_dev_comm)), team_rail(ncclTeamRail(nccl_dev_comm)) {
        // TODO: what if we only have 1 NVLink rank
        // 笔记：LSA 窗口基址，配合 get_sym_offset（:59-61）把本地指针换算成窗口内相对偏移
        lsa_base_ptr = reinterpret_cast<uint64_t>(ncclGetLsaPointer(nccl_window, 0, team_lsa.rank));
    }
```

构造一次就把设备上下文、三个 Team 与本 rank 窗口基址固定下来，后续每个方法都靠这几项做地址换算与选路，不需要再向 Host 查询。

`is_nvlink_accessible`（`handle.cuh:37-54`）依据 Team 类型判断目标 rank 是否能用对称指针直达。这里用到了 `handle.cuh:12-17` 定义的一组宏，例如 `IS_TEAM_LSA(code)` 展开为 `if constexpr (std::is_same_v<team_t, ncclTeamTagLsa>) { code }`，是编译期按模板 tag 选择分支，运行期不产生判断；`TEAM_WORLD_RAIL()`（`:17`）则按 tag 在 `team_world` 与 `team_rail` 之间选一个作为 GIN 调用的目标 Team。三种判定分别是：Lsa 恒为可达（`:39-41`）；World 下要求 `team_rail.rank * team_lsa.nRanks <= dst_rank_idx < (team_rail.rank + 1) * team_lsa.nRanks`（`:46-47`），例如 2 个节点各 8 个 GPU 时，节点 1 的 rank 编号是 8..15，只有落在这个区间的目标才与本地同 NVLink 域；Rail 下只有 `team_rail.rank == dst_rank_idx` 可达（`:50-53`）。`get_sym_ptr`（`:64-92`）在可达时用 `ncclGetLsaPointer(nccl_window, get_sym_offset(ptr), dst_nvl_rank_idx)`（`:88-89`）把本地窗口偏移换算成该 peer 的窗口地址，本地 rank 则直接返回原指针（`:84-85`），不可达时返回 `nullptr`。2.4 节里 `dst_ptr != nullptr` 的分支正是以此为依据。

这里需要区分两类机制：`get_sym_ptr` 返回的指针指向的并不是本地 HBM，而是被映射进本地 VA 的 peer 显存。NCCL 把 LSA 域内每个 peer 的物理段映射到 `lsaFlatBase + r*bigSize + bigOffset`（`NCCL_Gin_and_Symmetric_Memory.md:232`、`:279-290`），本地页表项因此指向对端显存。设备侧算出这个地址后就是一次普通 load/store：GPU 的地址转换与 NVLink 控制器把它识别为 peer 访问，自动发出 NVLink 读写事务，由对端显存控制器执行并返回；没有 WQE、doorbell、完成队列，也没有网卡或 CPU 参与。所以 LSA 路径是「直接读写对端显存」，不是「GPU 之间发消息」；跨节点时该地址不在本地 VA 中，`get_sym_ptr` 返回 `nullptr`，才改走 `gin.put` 的消息路径。同步语义也随之不同：LSA 依赖内存序、fence 与 `gpu_barrier` 的到达保证，GIN 依赖网卡与 signal 的完成语义；dispatch 内核末尾的全体 barrier 对两条路径都必要。

其余封装方法把不同形态的远程操作映射到 NCCL 设备侧 API。下表回答「每个方法最终落到哪个 NCCL 调用」，读表时关注「映射」一列；所有方法都遵循同一原则：对称指针可达时直接访存，不可达时才动用 GIN。

| 方法 | 位置 | 映射到的 NCCL API |
|------|------|------------------|
| `put` | `handle.cuh:175-198` | `gin.put`，参数用窗口 + 相对 `lsa_base_ptr` 的偏移（`:187-188`） |
| `get` | `handle.cuh:127-144` | `gin.get`，同样是窗口 + 偏移（`:135-136`） |
| `put_value` | `handle.cuh:200-220` | 可达时 `ptx::st_relaxed_sys` 直写（`:206`），否则 `gin.putValue`（`:209-218`） |
| `wait` / `flush` / `flush_async` / `signal` | `handle.cuh:122-173` | `gin.wait` / `gin.flush` / `gin.flushAsync` / `gin.signal` |

这些方法覆盖数据面（put/get）、控制面（put_value）与同步面（wait/flush/signal），映射关系说明 `NCCLGin` 本身不实现网络协议，只负责参数换算与路径选择。

其中两处写法需要展开。`ptx::st_relaxed_sys`（`ptx.cuh:314-324`）是 system 作用域的 relaxed 存储（PTX `st.relaxed.sys.global.u32/u64`），只保证写入的原子性与对系统内其他设备的可见性，不提供 acquire/release 排序，适合发布单个计数值。`put` 中的 `gin.put(TEAM_WORLD_RAIL(), dst_rank_idx, nccl_window, reinterpret_cast<int64_t>(recv_sym_ptr) - lsa_base_ptr, ...)`（`:183-188`）说明 NCCL 设备 API 接收的是「窗口句柄 + 窗口内偏移」而非裸虚拟地址，所以 `lsa_base_ptr` 必须是每个 rank 自己的 LSA 基址。`red_add_rel`（`handle.cuh:96-120`）体现了「对称指针优先、RDMA 回退」这一原则：目标可达时用 `red_add_rel_gpu` 或 `red_add_rel_sys` 做原子加（`:103-107`），不可达时改用 `gin.signal` 配 `ncclGin_VASignalAdd` 发一个带值的信号（`:112-114`）。控制信息与数据信息都遵循同一套分流。

> `ncclGin_VASignalAdd` 在 NCCL 中已标注弃用（`src/include/nccl_device/gin.h:51-56` 的注释，`docs/userguide/source/api/device_gin.rst:168-170` 标注 `deprecated:: 2.30.5`），建议改用 `ncclGin_StrongVASignalAdd` / `ncclGin_WeakVASignalAdd`。DeepEP v2.1.0 的 `handle.cuh:113` 仍使用旧名，这是当前源码的实际状态，不是推荐写法。

QP 的分配由 `comm::get_qp_mode`（`deep_ep/include/deep_ep/common/comm.cuh:56-86`）决定，它按 SM 数、QP 数、warp 角色返回 `(qp_idx, resource_sharing_mode)`。warp 与 QP **不是一一对应**的。完整分支是：只有 1 条 QP 时全部共享 QP 0（`:63-64`）；notify warp 固定用 QP 0 且 CTA 级共享（`:67-68`）；数据通道先把 QP 0 让给 notify warp，`kQPStartIdx = kWithNotifyWarps`、`kNumAvailableQPs = kNumQPs - kQPStartIdx`（`:71-72`），当 `kNumSMs > kNumAvailableQPs` 时所有 SM 共享全部可用 QP，QP 下标为 `kQPStartIdx + (global_channel_idx % kNumAvailableQPs)`（`:81-85`），并采用 `kSharingGrid`（GPU 级共享，`:59-60`）；只有 `kNumSMs <= kNumAvailableQPs` 时单个 SM 才能独占若干 QP（`:73-80`）。共享分支的条件与取模对象都是「可用 QP 数」，而不是 `kNumQPs` 本身。

内核的跨 rank 同步也不再依赖 CPU：`comm::gpu_barrier`（`comm.cuh:214-270`）按 scaleup/scaleout 域分别做 barrier，其中 GIN 路径（`comm.cuh:143-187`）先 `flush` 刷完所有 QP（`:143-147`）、World Team 下补一次 `ptx::fence_acq_rel_sys()`（`:149-152`），再由 SM 0 用 `gin.signal` 递增各 rank 的信号（`:158-164`，`ncclGin_SignalInc`），最后以 `ld_acquire_sys` 轮询信号值直到到达目标（`:167-185`）。等待期间的超时检查由 `comm::timeout_while` 完成，其实现与参数来源在 3.4 节展开。`gpu_barrier` 只使用下标 `0..kNumRanks-1` 的 `num_ranks` 个信号（`comm.cuh:163-168`），这与 2.2 节留下的问题相关：

> `nccl.cu:96-97` 的 `ginSignalCount = num_ranks + 2 * 2` 中，额外的 4 个信号并非给 `gpu_barrier` 使用。`comm.cuh:163-168` 显示 barrier 只占用前 `num_ranks` 个；索引 `num_ranks..num_ranks+3` 由 PP（pipeline parallelism）的 send/recv 内核使用，见 `deep_ep/include/deep_ep/impls/pp_send_recv.cuh:145`、`:162`、`:196`、`:208`，其中 `:145` 与 `:208` 用 `kNumRanks + 2`。源码注释 `// Customized RDMA barrier needs extra signals`（`nccl.cu:96`）与 `comm.cuh` 中 barrier 实际只占用前 `num_ranks` 个信号这一事实不一致；按代码可核对的用途，多出的 4 个由 PP 使用，不能按注释字面理解成 barrier 需要多留 4 个。

至此 `NCCLGin` 的选路、QP 分配与同步都解释完毕；下一节看这些布局信息如何跨 dispatch 与 combine 两次调用传递。

### 2.6 combine 与 `EPHandle`：布局信息如何跨两次调用传递

上一节闭合了内核的选路问题，本节回答「dispatch 算出的布局怎样被 combine 复用」。这个问题从 2.4 节的产物引出：前缀和、slot 索引、源元数据都是内核算出来的，若 combine 再算一遍既浪费又可能与前次不一致。读完本小节应能回答：`EPHandle` 保存哪些字段、各字段在 combine 中起什么作用、缓存 handle 如何跳过重复计算。

2.3 与 2.4 节以 dispatch 为主线，它把 token 送到目标 rank；本节补齐 combine，它要把专家算完的结果按原路由送回并归约。两者之间靠 `EPHandle` 传递布局信息，这是 V2 接口设计里值得单独看的一点。

`EPHandle`（`deep_ep/buffers/elastic.py:25-192`，其中 `:25-57` 是类 docstring、`:59-98` 是 `__init__`、`:100-192` 是确定性排序用的 `deterministic_sort`）由 `dispatch` 构造（`:1001-1014`）并在 `:1033` 返回。下表列出它保存的主要字段及其在 combine 中的用途，字段语义来自类 docstring（`:38-55`），读表时关注「用途」一列：它们共同构成反向路由所需的全部信息。

| 字段 | 含义 | combine 中的用途 |
|------|------|-----------------|
| `topk_idx` | dispatch 时的 top-k 专家索引副本 | 确定每个 token 要送回哪些源 rank |
| `recv_src_metadata` | 源 token 全局编号与缓冲区槽位编号（每 token 占 `2 + kNumTopk` 个 int） | 定位数据应写回的位置 |
| `psum_num_recv_tokens_per_scaleup_rank` | 各 scaleup rank 接收量的前缀和 | 确定接收区有效长度 |
| `dst_buffer_slot_idx` | dispatch 分配的目标槽位号，值为「源 rank 段 × 段长 + 段内槽位」 | 复用布局，跳过原子分配与重新计数 |
| `num_sms` | dispatch 使用的 SM 数 | combine 默认复用（`elastic.py:1086`） |
| `token_metadata_at_forward` / `channel_linked_list` | hybrid 模式的转发元数据 | 跨机路径的通道组织 |

这些字段全部是布局与路由信息，不含通信资源句柄；通信资源（`dev_comm`、`window`）由 2.2 节初始化并按 buffer 复用，因此 handle 可以跨调用传递而不涉及资源所有权。

`ElasticBuffer.combine`（`elastic.py:1046-1107`）从 handle 取出这些字段传给 C++ runtime（`:1091-1106`），并把 `num_sms` 默认设为 `handle.num_sms`（`:1086` 的运行时回退取值，函数签名默认值其实是 `:1051` 的 `num_sms: int = 0`）。`EPHandle` 还能作为**缓存 handle** 传回下一次 `dispatch`：类 docstring（`:28-29`）说明可复用，`dispatch` 的参数是 `:868` 的 `handle`，README 的 decode 示例（`README.md:271,284-301`）也演示了这种用法。传入后 `:937-956` 从 handle 读取 `topk_idx` 等参数、把 `do_cpu_sync` 强制设为 False，`launch_dispatch` 再把 `cached_mode` 转成 `reuse_slot_indices`（`dispatch.hpp:176`、`:202`），内核走 `dispatch.cuh:338-342` 分支跳过重复的布局计算。这就是 3.4 节所说的「通信 handle 复用」在 V2 里的具体实现。

这里需要说明「缓存」的来源：`EPHandle` 自己不计算布局，它的字段全部来自第一次 dispatch 的产物。第一次调用时 `handle is None`，`_unpack_handle`（`elastic.py:530-556`）返回的十个 `cached_*` 都是 `None`，内核走非缓存分支，现算计数、前缀和、槽位与源元数据；`runtime.dispatch` 把这些张量返回给 Python（`:964-976`），再由 `:1001-1014` 的 `EPHandle(...)` 保存下来。第二次传入同一个 handle 时，`:937-956` 只是把这份保存好的布局取回、原样转交给 runtime，内核才走 `kReuseSlotIndices` 跳过重算。因此「缓存布局」不是另外维护一份副本，而是 handle 本身就是第一次调用的布局快照；传入缓存 handle 省掉的是重算与 CPU 同步，不是省掉布局本身。

combine 内核 `combine_impl`（`deep_ep/include/deep_ep/impls/combine.cuh:15-35`）与 dispatch 结构对称：同样的模板特化、同样的 `NCCLGin` 与 `get_qp_mode`（`:71-74`）、前后各一次 `gpu_barrier`（`:76-80`、`:239-242`）。数据搬运同样按 NVLink 可达性分流——`:192-207` 在展开发送模式下可达时 `tma_store_1d` 直写对端、不可达时先落本地 send buffer 再 `gin.put`（`:206-207`），非展开模式在 `:230-236` 用 `gin.put` 发 RDMA。差别在于 combine 读的是专家输出、写回原 rank 并做归约，因此它依赖 `EPHandle` 里的源索引与布局信息来反向寻址；接收 token 总数则由 `:45-46` 从 `psum_num_recv_tokens_per_scaleup_rank + kNumRanks - 1` 读出。

至此 dispatch 与 combine 的调用链闭合；下一节回到 2.2 节第 3 步留下的伏笔，展开 `symmetric::alloc` 的三种实现。

### 2.7 对称内存的三种实现

2.2 节第 3 步提到 `symmetric::alloc` 会按条件选实现，本节回答「为什么需要三种内存形态、各自解决什么约束」。它从 2.2 节的结论引出：内存必须同时满足「可供 NCCL 注册为窗口」「2 MB 对齐」「能容纳可能超出显存容量的数据」。读完本小节应能回答：三种实现的选择条件、内存构成、以及 DeepEP 通过哪些手段影响 NCCL 对这段内存的处理。

之所以分成三种，是因为容量与拓扑产生了矛盾：默认路径只需显存，而启用 CPU 弹性内存段后需要把 GPU 与 CPU 物理内存拼成一段连续 VA；hybrid 模式下每个 rank 还要能访问同节点其他 rank 的 CPU 段，映射关系更复杂。`csrc/kernels/backend/symmetric.hpp:291-317` 的选择逻辑是：无 CPU 段用 `GPUSymmetricMemory`；有 CPU 段且 `allow_hybrid_mode` 用 `HybridElasticSymmetricMemory`，否则用 `ElasticSymmetricMemory`（`:299-310`）。三者的内存构成与适用场景如下，读表时关注「内存构成」一列。

CPU 段的定位需要单独说明：它为扩容而存在，不是通信路径的一部分。GPU 发起通信只要求目标内存已注册，host 的 NUMA 内存同样可以被网卡 DMA，所以把 CPU 段放进窗口并不改变「谁发起、在哪执行」；但这类内存的带宽与延迟远低于 HBM，不适合承载热路径上的 token，主要用于显存放不下时的缓冲区扩容、Engram 存储，以及显存不均衡的 EP。也正因为窗口注册覆盖整段（`nccl.cu:141` 的 `num_bytes` 含 CPU 段），hybrid 下才需要把同节点各 rank 的 CPU 段逐段映射进本地 VA。

| 实现类 | 定义位置 | 内存构成 | 适用场景 |
|--------|---------|---------|---------|
| `GPUSymmetricMemory` | `symmetric.hpp:124-140` | 纯 GPU 显存（`ncclMemAlloc`） | 默认路径，数据全在显存 |
| `ElasticSymmetricMemory` | `symmetric.hpp:145-186` | GPU 段（前）+ NUMA 本地 CPU 段（后） | 用 CPU 内存扩充容量 |
| `HybridElasticSymmetricMemory` | `symmetric.hpp:191-289` | GPU 段 + 各 scaleup rank 各一段 CPU 内存 | hybrid 模式，各 rank 的 CPU 段都映射进 VA |

三者都构造出一段**连续且 2 MB 对齐**的虚拟地址空间（`symmetric.hpp:16` 的 `kNumAlignmentBytes = 2097152`，`:129`、`:175`、`:251` 各有对齐断言），因而都能传给 `ncclCommWindowRegister`（`nccl.cu:140`）。后两者通过 CUDA Driver API 逐段映射：`lazy_cuMemAddressReserve`（`:164`、`:215`）、`cumem_create_with_fallback`（`:167`、`:171`，内部调用 `lazy_cuMemCreate`，`:73-87`）、`lazy_cuMemMap`（`:168`、`:172`）与 `set_access`（`:169`、`:173`，内部调用 `lazy_cuMemSetAccess`，`:90-111`）；GPU 段在 `:52-61` 设置 `gpuDirectRDMACapable = 1`，使网卡可以直接读写这段显存。

有一处表述需要按源码订正：初稿写「所有 rank 映射到相同地址」，这并非 DeepEP 代码给出的保证。`lazy_cuMemAddressReserve(&addr, this->num_bytes, kNumAlignmentBytes, 0, 0)`（`:164`、`:215`）的第 4 个参数是 `0`，表示不指定固定基址，各 rank 各自 reserve；`nccl.cu:145-147` 为每个 peer 单独调用 `ncclGetLsaDevicePointer`，也说明基址不必相同。统一对称 VA 视图是 NCCL 在窗口注册阶段建立的（`NCCL_Gin_and_Symmetric_Memory.md:306-309`），内核通过 `nvl_window_ptrs[i]` 与 `ncclGetLsaPointer` 逐 peer 换算地址；纯 GPU 路径的 `ncclMemAlloc`（`symmetric.hpp:128`）则由 NCCL 分配器隐含对称语义。因此准确说法是「交给 NCCL 注册后形成统一的逻辑视图」，而不是「各 rank 的 reserve 地址相等」。

Hybrid 实现还多一层进程间协作：每个 rank 用 `create_cpu_handle`（`symmetric.hpp:271-288`）导出自己 CPU 段的 POSIX 文件描述符，Python 侧 `elastic.py:337-342` 用 `dist.all_gather_object` 汇集 `(pid, fd)`，构造时再按 `cpu_comm` 逐段 `lazy_cuMemImportFromShareableHandle` + `lazy_cuMemMap` 映射进来（`symmetric.hpp:224-249`）。这也回扣了 2.1 节留下的伏笔：一旦启用 CPU 段，`elastic.py:301` 就强制 `force_new_comm=True`。源码没有说明这一强制的原因；可以核对的是 `get_nccl_comm_handle` 对该参数的定义——既不使用缓存、也不复用 PyTorch 的 communicator，始终新建一个由 DeepEP 管理的 communicator（`deep_ep/utils/comm.py:49-50`）。

当选中 `ElasticSymmetricMemory` 时，`alloc` 还会设置环境变量启用 NCCL 的弹性缓冲注册（`symmetric.hpp:312-315` 的 `NCCL_ELASTIC_BUFFER_REGISTER=1`，注意只对 Elastic 分支生效）。这是 DeepEP 影响 NCCL 行为的一个例子：它不只调用 NCCL 的分配器，还会通过环境与窗口注册参数改变 NCCL 对这段内存的处理方式。`elastic.py:284-298` 在 `num_cpu_bytes > 0` 且估算的注册字节数超过设备总显存时（`:291-293`）设置 `NCCL_WIN_STRIDE`（`:298`），也是同一类做法。

至此第二章的初始化与调用两条线都已补齐；下一节回到 1.4 节留下的 V1 路径，说明它的跨节点实现，以便理解 V2 切换后端具体改了什么。

### 2.8 两代后端：从 NVSHMEM 到 NCCL Gin

前面各节都沿 V2 路径，本节补齐 V1 的跨节点实现，回扣 1.4 节「V1 完全没有 `ncclComm_t`」、后端切换与 2.1 节「V2 何时自建 communicator」三处伏笔。读完本小节应能回答：V1 初始化交换了哪些资源、IBGDA 的作用、V2 切换后端后在两个通信域里各改用哪条路径、以及这次切换损失了什么能力。

V1 的初始化分两条线，都不经过 NCCL：机内用 CUDA IPC 共享内存，跨节点用 NVSHMEM。Python 侧 `Buffer.__init__`（`deep_ep/buffers/legacy.py:33-136`，其中 `:92-136` 是构造 runtime 与资源交换的部分）先构造 C++ runtime（`:92-93`），再交换设备 ID（`:95-97`）、IPC handles（`:99-101`）与 NVSHMEM unique ID（`:103-132`），最后调用 `runtime.sync`（`:135`）。其中启用 **IBGDA**（InfiniBand GPU Direct Async，GPU 直接访问网卡）的环境变量设置在 `legacy.py:108-110`，下面这段代码重点看三个变量分别控制什么。

```python
# 中文注释为笔记所加（以「笔记：」开头）；以下为 deep_ep/buffers/legacy.py:108-110 原文，未省略
            # 笔记：是否在低延迟模式允许 NVLink P2P；关闭时 NVSHMEM 不经 NVLink
            os.environ['NVSHMEM_DISABLE_P2P'] = '0' if allow_nvlink_for_low_latency_mode else '1'
            # 笔记：开启 IBGDA，使 GPU 内核线程可直接驱动网卡发起 RDMA
            os.environ['NVSHMEM_IB_ENABLE_IBGDA'] = '1'
            # 笔记：每个 PE（NVSHMEM 中的处理单元，对应一个 rank）的 RC QP 数量
            os.environ['NVSHMEM_IBGDA_NUM_RC_PER_PE'] = f'{num_qps_per_rank}'
```

这三行决定了 V1 跨节点通信由 GPU 侧直接发起 RDMA；`:113-126` 还设置了 `NVSHMEM_QP_DEPTH`、`NVSHMEM_MAX_TEAMS`、`NVSHMEM_CUMEM_GRANULARITY` 等变量，用于保证在途请求数、限制 team 数量与分配粒度。

C++ 侧 `csrc/legacy/buffer.hpp:232-280` 完成 IPC handle 的导入映射（`:232-253`，其中 `:242` 调用 `open_mem_handle`），并在需要时调 `nvshmem::init` 与 `nvshmem::alloc`（`:255-285`，调用点在 `:264-268`）。`nvshmem::init` 的实现在 `csrc/kernels/backend/nvshmem.cu:49-76`：用 unique ID 初始化 NVSHMEM（`:53-57`），再按 `team_split_stride` 切子 team（`:60-71` 的 `nvshmem_team_split_strided`，条件是 `team_split_stride > 0` 且 `num_ranks > team_split_stride`；调用方在普通模式传 0、低延迟模式传 `LEGACY_NUM_MAX_NVL_PEERS`，见 `csrc/legacy/buffer.hpp:264-265`），最后做一次全体 barrier（`:74`）。机内部分则由 `shared_memory::MemHandle` 走 CUDA IPC（`csrc/legacy/buffer.hpp:49`、`:132-136`），默认 `cudaIpcGetMemHandle` / `cudaIpcOpenMemHandle`（`csrc/utils/shared_memory.hpp:96`、`:111`）；`allow_mnnvl` 为真时还有 `CUmemFabricHandle` 变体（同文件 `:91-94`、`:101-108`）。

V2 去掉了这条依赖：`deep_ep/buffers/elastic.py` 中不再有任何 NVSHMEM 初始化，跨节点数据统一经 `gin.put` / `gin.get` 走 NCCL Gin。下表按通信域对比两代，注意机内路径也一并改变了；读表时关注「机内」一行，它说明后端切换不只是换了一个跨节点 API。

| 通信域 | V1 | V2 |
|--------|----|----|
| 机内（NVLink 域） | CUDA IPC 共享内存 | NCCL 对称内存窗口 + LSA 指针 / TMA store |
| 跨机（RDMA） | NVSHMEM + IBGDA | NCCL Gin（`gin.put` / `gin.get`） |
| GPU 侧发起网络 | NVSHMEM 的 put/get | 统一走 NCCL GIN 设备 API |
| 进程间控制面 | IPC handles + NVSHMEM unique ID 交换 | 复用或自建 NCCL communicator |

V1 的两条路径由两套独立的内存与同步机制支撑，V2 把它们收敛到同一套 NCCL 对称内存窗口与设备侧 GIN API 之下。README 对这次切换的表述是 "V2 has switched from the NVSHMEM backend to the more lightweight NCCL Gin backend"（`README.md:9`）。V2 的能力边界不同：`README.md:30` 明确写了 "0 SM RDMA low-latency EP is no longer supported"，即 V1 那种零 SM 占用的 RDMA 低延迟 EP 在 V2 不再提供。

至此第二章的链条闭合：初始化期由 Host 准备好 communicator、设备上下文、窗口与地址表；每次调用期由 Python 整理参数、C++ 启动器做 JIT 实例化、GPU 内核按路由动态计数并分流搬运，全程不调用 NCCL 的集合通信 API。第三章不再逐行跟随这条链路，改为归纳决定性能特征的设计选择。

---

## 三、设计要点与源码阅读路径

第二章沿调用链读完了代码，本章不再逐行跟随实现细节，回答「这些实现解决了什么工程问题、自己继续读源码该按什么顺序」。它建立在第二章的结论之上：既然 DeepEP 不调用集合通信 API、而是把通信写进内核，性能特征就由内核设计决定。3.0 先给出一张性能来源的总账；3.1 至 3.3 分别讨论「内核怎么适配不规则通信」「通信与计算怎么重叠」「低延迟场景做了什么取舍」；3.4、3.5 是工程细节与阅读路径。

### 3.0 性能来源总账：DeepEP 在 MoE 通信里省掉了什么

在展开各项设计之前，先回答一个问题：DeepEP 作为一个被广泛参考的库，性能优势来自哪些架构与流程设计？答案不是某一项单点优化，而是一连串「少做一次」的选择——少一次 Host 同步、少一次全局中转、少一次跨机重复流量。下面先把这些选择列成一张总账，3.1 至 3.4 再逐项展开。

| 机制 | 省掉或避免的开销 | 源码位置 |
|------|------------------|----------|
| 布局在内核里现算 | 在 Host 侧统计每个目标 rank 的收发量、以及由此产生的 CPU 同步 | `dispatch.cuh:79-115`、`:232-257` |
| 发送前就定好目标地址 | 等全局布局算完才能发；向内核下发地址表 | `dispatch.cuh:336-351`、`layout.cuh:289-311` |
| 按拓扑分流 | 机内流量绕到网卡；跨机流量与机内流量争同一条路径 | `dispatch.cuh:371-393` |
| 接收区紧凑、按前缀和整理 | 按容量而非实际接收量处理整块缓冲区 | `dispatch_copy_epilogue.cuh:68-81` |
| 主内核完成计数与搬运、收尾内核用 PDL 提前启动 | 多次 Host 往返与两个内核的串行等待 | `dispatch.cuh:397-403` |
| hybrid 模式下 combine 先机内归约再跨机 | 同一份数据在跨机链路上重复传输 | `hybrid_combine.cuh:115-216` |
| handle 缓存复用 | 每轮重算布局、每轮 CPU 同步 | `elastic.py:937-956` |

**token 解析在其中的位置。** token 解析确实是最能体现 GPU 资源利用的一环，但价值不在「解析得快」，而在「解析结果直接变成地址，中间不落地」。dispatch 内核把每个 block 的前 4 个 warp 指定为 notify warp（`dispatch.cuh:79`，数量见 `csrc/kernels/elastic/dispatch.hpp:130`），每个 warp 的 32 个 lane 各处理该 token 的一个 top-k 选择（`:98-99`），用共享内存原子加统计每个 expert 与每个 rank 的接收量；rank 维度先用 `ptx::deduplicate` 去掉同一 token 落在同一 rank 的重复目标（`:105-106`），再由 warp 前缀和变成段偏移（`:251-256`）。与此同时，dispatch warp 自己读 `topk_idx`（`:318-320`）、用原子计数取槽位（`:344-345`）、算出目标地址（`:373-374`），并不等待 notify 的统计结果。也就是说，「解析 → 计数 → 前缀和 → 槽位 → 地址」这条链在同一个内核里完成，没有一张表需要写回 Host 再读回来。

**为什么单靠解析快不够。** 如果解析在 GPU 完成，但发送目标要等 Host 汇总，或者数据必须先写进一个全量发送缓冲再统一交换，那么解析省下的时间会被同步与中转吃掉。DeepEP 的做法是让每个 token 在发送前就拿到最终地址（目标 rank 段 + 槽位），于是解析的产物可以直接用于发起 TMA store 或 `gin.put`，不需要额外的中间表。这也是 2.4 节那个时序问题的答案：搬运可以先于全局前缀和完成，因为地址不依赖它。

**其余几项同理。** 机内走 TMA 直写对端窗口、跨机才走网卡（3.1、2.5），省掉的是统一走网络时的封装与带宽争用；hybrid 模式下 combine 先在 scaleup 域内归约再跨机，省掉的是跨机链路上的重复副本（2.6）；handle 复用把布局计算与 CPU 同步从每轮调用里拿掉，推理 decode 因此可以把固定开销压得很低（3.3）。这些机制各自只省一部分，叠加起来才是 README 中那些吞吐数字的来源。

因此更准确的说法是：DeepEP 的性能来自「把布局计算、地址分配、数据搬运放进同一条 GPU 执行流」，token 解析只是这条流的起点。3.1 从「为什么不复用集合通信」开始逐项展开。

### 3.1 面向不规则 all-to-all 的定制内核

3.0 的总账里，布局现算排在第一条，本节回答它背后的根本问题：为什么 DeepEP 不复用现成的集合操作。这个问题从 1.1 节「`ncclAlltoAll` 无法表达不等量布局」的结论引出，第二章 2.4 已给出内核里的具体做法，这里按设计意图归纳。读完本小节应能回答：不规则布局在内核里如何现算、并行度来自哪里、布局信息为什么能与数据分离。

最根本的一点是：DeepEP 没有把 MoE 的 dispatch/combine 直接用 `ncclAlltoAll` 的等量模型表达，而是自己写了针对动态布局的内核。第二章 2.4 已经看到具体做法，这里按设计意图归纳三条：

1. **布局在内核里现算**：notify warps 用共享内存原子加统计逐 token 的 rank/expert 计数，全 SM 归约后由 warp 前缀和算出各段起始偏移（`dispatch.cuh:92-115`、`:232-257`）。V2 的产物是 `psum_num_recv_tokens_per_scaleup_rank` 与 `psum_num_recv_tokens_per_expert`；V1 里对应的概念叫 `rank_prefix_matrix` / `channel_prefix_matrix`（`legacy.py:391`），两者名字不同但目的一致。
2. **warp 即 channel**：每个 dispatch warp 独立处理一批 token，配一个 `NCCLGin` 实例，并按需分配 QP 与共享模式（`dispatch.cuh:67-71`、`comm.cuh:56-86`）。这是细粒度并行的来源，但 QP 与 warp 不是一一对应，多 SM 会共享 QP 池（2.5 节）。
3. **数据与布局分离**：token 的 hidden/SF 用 TMA 搬入共享内存，目标 slot 由原子计数分配，源信息记入 `recv_src_metadata` 供 combine 反向寻址。布局信息因此能在 `EPHandle` 中缓存复用（2.6 节）。

这三条共同说明：不规则的「量」与「位置」都被转化为内核内的局部计算，而不是 Host 侧预先排好的静态表。下一节接着看这种内核级通信给通信-计算重叠带来了什么变化。

### 3.2 内核级通信带来的重叠

上一节说明通信动作被写进了内核，本节回答「边界细化之后重叠粒度有什么不同」。它从 3.1 节的第三条引出来：既然数据搬运与布局计算都在 GPU 线程里完成，就不必再以「整个内核」为单位与计算划界。读完本小节应能回答：省去了哪一段 Host 参与、warp 级重叠如何实现、以及到达保证由谁给出。

常规集合通信里，通信通常作为独立的内核或流任务出现，计算与通信的边界比较粗。DeepEP 借 GIN 让 GPU 内核里的线程在搬运过程中直接发起 RDMA（`dispatch.cuh:389-390`、`handle.cuh:183-196`），边界细化到 warp 与 token 级。

收益有两层：一是省去「内核结束 → Host 代理线程提交 → 网卡执行」的 Host 参与，二是 warp 可以一边为下一个 token 做 TMA 搬运，一边让已发出的 `gin.put` 在后台完成。第二章 2.5 提到的 `gpu_barrier`（`comm.cuh:214-270`）则负责在这条细粒度流水线末端给出全体 rank 的到达保证——它用 GIN signal 实现，同样不需要 CPU 同步点。用户侧把重叠表达出来的接口是 `ElasticBuffer.dispatch` 的 `async_with_compute_stream`（`elastic.py:866`）与返回的 `EventOverlap`（`elastic.py:1017`），README 的示例（`README.md:255-267`）用 `event.current_stream_wait()` 在真正使用接收数据前等待通信流。

粒度变细之后，推理 decode 的小批量场景还需要进一步压缩延迟，下一节看 V1 为此做了哪些取舍、V2 是否等价承接。

### 3.3 面向推理的低延迟设计

1.3 节把低延迟列为第三类场景，本节回答「这一场景的具体取舍是什么、两代接口如何变化」。它从 3.2 节的「重叠粒度」引出来：decode 阶段 batch 小，等待与同步的固定开销比带宽更关键。读完本小节应能回答：V1 低延迟内核的四项取舍、V2 用哪些参数表达同类诉求、以及哪项能力并未迁移。1.4 节说 API 合并的代价是零 SM 占用的低延迟方案不再保留，本节给出这个判断的依据。

V1 提供了独立的 `low_latency_dispatch` / `low_latency_combine` 接口（`deep_ep/buffers/legacy.py:553`、`:624`），专为推理 decode 的小批量、延迟敏感场景设计。几个可核对的取舍：

- **纯 RDMA 路径**：所有 rank 经 RDMA 互访，不经过 NVLink 转发，把跨机延迟压到最低（`docs/legacy.md:28-30`；`legacy.py:561-563` 还要求 IBGDA 必须启用）。
- **固定缓冲 + 不做 CPU 同步**：接收缓冲按 `num_max_dispatch_tokens_per_rank` 预先固定分配，且 docstring 明确说明「不同步 CPU 侧接收计数，否则与 CUDA Graph 不兼容」（`legacy.py:599-600`、`legacy.py:602`）。
- **接收 hook**：`return_recv_hook=True` 时内核只发起 RDMA 请求、不等待数据到达，由调用方在真正需要数据时执行 hook（`legacy.py:584-585`）。`docs/legacy.md:11` 指出这种方式不占用 SM，可把网络流量与计算重叠。
- **FP8 与统计**：`use_fp8` 在通信过程中做量化以减少传输量（`legacy.py:557`、`:580`）；`dispatch_wait_recv_cost_stats` / `combine_wait_recv_cost_stats` 统计等待接收的耗时，用于定位慢节点（`legacy.py:556,577-578`、`:627,653-654`）。

V2 把高吞吐与低延迟 API 统一进 `ElasticBuffer`（`README.md:18`），通过 `async_with_compute_stream`、`do_cpu_sync` 等参数表达重叠诉求（`elastic.py:866,870`），没有独立的 `low_latency_*` 方法。但要注意 `README.md:30` 的说明：**零 SM 占用的 RDMA 低延迟 EP 在 V2 不再支持**，因此 V1 的这一能力并非被等价迁移。

这些取舍之外还有一批不依赖具体场景的工程性设计，下一节归纳，并闭合 2.5、2.6 两节留下的两处伏笔。

### 3.4 工程细节

2.6 节把 `EPHandle` 的缓存复用称为「通信 handle 复用」，2.5 节则把超时检查留到本节展开。本节回答「哪些机制是两代共有、只是接口名不同」，读完本小节应能回答：布局缓存、专家对齐、rank 屏蔽、超时诊断各自的实现位置与动机。

以下几项是 V1/V2 共有的工程性设计，只是接口名不同（V1 用元组 handle，V2 用 `EPHandle`）：

- **布局缓存**：`EPHandle` 的 docstring（`elastic.py:28-29`）说明可复用，`dispatch` 的 `handle` 参数在 `:868`、复用逻辑在 `:937-956`，内核侧对应 `dispatch.cuh:338-342`。
- **专家对齐**：`expert_alignment`（`elastic.py:862` 的签名参数，`:896` 的 docstring 说明）把每个专家收到的 token 数对齐到指定倍数，便于后续 GEMM 访存对齐；内核侧是 `dispatch.cuh:215` 的 `math::align`。
- **rank 动态屏蔽**：`low_latency_update_mask_buffer`（`legacy.py:672`）支持在通信中屏蔽指定 rank，用于在线服务的故障隔离。
- **超时与可观测性**：内核用 `kNumTimeoutCycles` 与 `comm::timeout_while` 做等待超时检查并打印诊断（`dispatch.cuh:123-146`），避免分布式场景下静默挂死。

最后一项的写法值得展开。`comm::timeout_while`（`comm.cuh:30-49`）以 `clock64()` 计时：循环内用 `clock64() - start_clock >= kNumTimeoutCycles` 判断超时（`:38`），超时那一轮先把 `timeout=true` 传给回调做最后一次带现场信息的检查（`:39-40`，`dispatch.cuh:139-144` 打印 `status/expected`），若仍不满足则空转 `kNumOneSecCycles = 2000000000`（`comm.cuh:13`）让所有线程打印完诊断，再执行 `ptx::trap()` 终止内核（`:42-47`）。`kNumTimeoutCycles` 不是全局常量而是模板参数（`dispatch.cuh:26`），其来源链是：`elastic.py:245` 的 `num_gpu_timeout_secs=100` → `buffer.hpp:121-123` 乘以 GPU 时钟率得到周期数 → `dispatch.hpp:210` 填入 `Args.num_timeout_cycles` → `dispatch.hpp:65` 拼成模板实参。这正是 2.3 节「运行期参数变成编译期常量」在超时机制上的体现。

至此各项设计选择已归纳完毕；最后一节给出自己继续读源码时的顺序建议。

### 3.5 建议的源码阅读路径

前面四节归纳了设计选择，本节回答「脱离笔记后按什么顺序自己读」。它从第二章的调用链引出来：按由浅入深的层次走完 V2 主路径，再回头看 V1 作对比。读完本小节应能回答：每一步打开哪个文件、关注什么、以及为什么把这个文件放在这一步。

读完本笔记后若想自己深入，建议按第二章的调用链顺序由浅入深，先走完 V2 主路径再回头看 V1 作对比；下表按顺序列出文件与关注点，读表时注意第 2、4、5 行分别对应初始化期、Host 启动期与设备侧封装，与 2.1 至 2.5 节一一对应。

| 顺序 | 文件 | 关注点 |
|------|------|--------|
| 1 | `deep_ep/buffers/elastic.py` | `ElasticBuffer.__init__` / `dispatch` / `combine` 的参数整理与 `EPHandle` |
| 2 | `deep_ep/utils/comm.py`、`csrc/kernels/backend/nccl.cu` | communicator 三条分支；`NCCLSymmetricMemoryContext` 四步 |
| 3 | `csrc/kernels/backend/symmetric.hpp` | `symmetric::alloc` 与三种对称内存实现 |
| 4 | `csrc/elastic/buffer.hpp`、`csrc/kernels/elastic/dispatch.hpp`、`csrc/jit/compiler.hpp`、`csrc/jit/launch_runtime.hpp` | Host 侧启动器、`DispatchRuntime::Args`、JIT 的 generate / build / launch 三步 |
| 5 | `deep_ep/include/deep_ep/common/handle.cuh`、`comm.cuh`、`ptx.cuh` | `NCCLGin` 封装、Team 判定、`get_qp_mode`、`gpu_barrier`、PTX 封装与去重/超时写法 |
| 6 | `deep_ep/include/deep_ep/impls/dispatch.cuh` / `combine.cuh` | 内核三阶段、NVLink 直写与 GIN put 分流、combine 反向路由 |
| 7 | `deep_ep/buffers/legacy.py`、`csrc/legacy/buffer.hpp`、`csrc/kernels/backend/nvshmem.cu` | V1 的 IPC + NVSHMEM 初始化与低延迟接口 |

前六行构成 V2 的完整链路，第 7 行只用于对比；若时间有限，优先读第 2、5、6 行，它们分别对应 NCCL 能力入口、设备侧选路与内核主体。

---

## 参考资料

- DeepEP 官方源码仓库：[github.com/deepseek-ai/DeepEP](https://github.com/deepseek-ai/DeepEP)（本笔记基于 v2.1.0）
- DeepEP V1 legacy 文档：官方仓库 `docs/legacy.md`（NVSHMEM 时代的接口、性能数据与示例）
- NCCL 官方源码仓库：[github.com/NVIDIA/nccl](https://github.com/NVIDIA/nccl)（本笔记对照 master 分支；device API 声明见 `src/nccl.h.in`、`src/include/nccl_device/core.h`、`src/include/nccl_device/gin.h`）
- NCCL 设备 API 用户文档：`docs/userguide/source/usage/deviceapi.rst`（GIN、LSA、Team 定义）、`docs/userguide/source/api/device_setup.rst`（`ncclDevCommRequirements_t` 各字段）、`docs/userguide/source/api/device_gin.rst`（GIN 设备 API 与弃用标记）
- NCCL 对称内存与 GIN 设计文档：`docs/contrib/GIN/NCCL_Gin_and_Symmetric_Memory/NCCL_Gin_and_Symmetric_Memory.md`（LSA 定义、窗口注册与统一 VA 视图）
- [《NCCL 源码学习笔记》](/notes/nccl-source-study/)： communicator 初始化、设备侧 context、GIN 后端与 QP 参数传递

---

*声明：本文是作者学习 DeepEP 源码过程中的阶段性笔记，内容基于 DeepEP v2.1.0 与 NCCL master 分支源码整理。由于这是一份仍在持续完善的初稿，文中可能存在表述不准确或理解不完整之处，欢迎通过邮件联系指正。*
